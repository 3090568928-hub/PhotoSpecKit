"""Texture-preserving multi-color SKU garment recoloring in floating-point CIE Lab space.

Pure NumPy + Pillow implementation:
  - Monotonic power-law L* curve preserves fabric weave, folds, and shading
  - Vectorized binary-search chroma gamut mapping prevents sRGB clipping
  - Background pixels (alpha <= bg_alpha_threshold) hard-locked (max_abs_diff == 0)
  - Optional low-saturation protection preserves white prints, tags, and buttons
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from . import ConfigError, FidelityError, assert_output_dir_safe
from ._math import (
    erode_binary_3x3,
    gaussian_blur_2d,
    lab_to_linear_srgb,
    lab_to_srgb_f32,
    linear_to_srgb,
    load_external_mask,
    normalize_alpha,
    srgb_f32_to_lab,
    srgb_u8_to_lab,
)

_HEX_COLOR_RE = re.compile(r"^#?([0-9A-Fa-f]{6})$")
_HF_CORR_GATE = 0.95


def parse_hex_color(hex_str: str) -> tuple[str, tuple[int, int, int]]:
    """Validate and normalize a 6-digit hex color string to ('#RRGGBB', (R, G, B))."""
    if not isinstance(hex_str, str):
        raise ConfigError(f"Invalid hex color type: {type(hex_str).__name__}")
    m = _HEX_COLOR_RE.match(hex_str.strip())
    if not m:
        raise ConfigError(f"Invalid hex color format: {hex_str!r} (expected #RRGGBB)")
    digits = m.group(1).upper()
    rgb = (int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16))
    return f"#{digits}", rgb


def parse_hex_color_list(
    color: str | None = None,
    colors: str | Sequence[str] | None = None,
) -> list[tuple[str, tuple[int, int, int]]]:
    """Parse, validate, and deduplicate hex colors while preserving order."""
    raw_items: list[str] = []
    if color is not None and str(color).strip():
        raw_items.append(str(color).strip())
    if colors is not None:
        if isinstance(colors, str):
            raw_items.extend([part.strip() for part in colors.split(",") if part.strip()])
        elif isinstance(colors, Sequence):
            for item in colors:
                s = str(item).strip()
                if s:
                    raw_items.append(s)
        else:
            raise ConfigError(f"Invalid colors list type: {type(colors).__name__}")

    if not raw_items:
        raise ConfigError("At least one target hex color is required")

    seen: set[str] = set()
    parsed: list[tuple[str, tuple[int, int, int]]] = []
    for item in raw_items:
        norm_hex, rgb = parse_hex_color(item)
        if norm_hex not in seen:
            seen.add(norm_hex)
            parsed.append((norm_hex, rgb))
    return parsed


def hex_to_lab_f32(hex_str: str) -> np.ndarray:
    """Convert a hex color string to float32 CIE Lab [L*, a*, b*] (L* in [0, 100])."""
    _, rgb = parse_hex_color(hex_str)
    rgb_arr = np.array([[list(rgb)]], dtype=np.float32) / np.float32(255.0)
    return srgb_f32_to_lab(rgb_arr).reshape(3).astype(np.float32)


def _clamp_lab_chroma_to_srgb_gamut(
    L: np.ndarray, a: np.ndarray, b: np.ndarray
) -> np.ndarray:
    """Scale chroma toward neutral axis only for out-of-gamut pixels, preserving L* and hue."""
    L_f = np.clip(np.asarray(L, dtype=np.float32), 0.0, 100.0)
    a_f = np.asarray(a, dtype=np.float32)
    b_f = np.asarray(b, dtype=np.float32)

    r_lin, g_lin, b_lin = lab_to_linear_srgb(L_f, a_f, b_f)
    eps = np.float32(1e-5)
    oog = (
        (r_lin < -eps)
        | (r_lin > np.float32(1.0) + eps)
        | (g_lin < -eps)
        | (g_lin > np.float32(1.0) + eps)
        | (b_lin < -eps)
        | (b_lin > np.float32(1.0) + eps)
    )

    if np.any(oog):
        L_sub = L_f[oog]
        a_sub = a_f[oog]
        b_sub = b_f[oog]
        lo = np.zeros_like(L_sub, dtype=np.float32)
        hi = np.ones_like(L_sub, dtype=np.float32)
        for _ in range(7):
            mid = (lo + hi) * np.float32(0.5)
            rt, gt, bt = lab_to_linear_srgb(L_sub, a_sub * mid, b_sub * mid)
            ok = (
                (rt >= 0.0)
                & (rt <= 1.0)
                & (gt >= 0.0)
                & (gt <= 1.0)
                & (bt >= 0.0)
                & (bt <= 1.0)
            )
            lo = np.where(ok, mid, lo)
            hi = np.where(ok, hi, mid)

        r_ok, g_ok, b_ok = lab_to_linear_srgb(L_sub, a_sub * lo, b_sub * lo)
        r_lin = r_lin.copy()
        g_lin = g_lin.copy()
        b_lin = b_lin.copy()
        r_lin[oog] = r_ok
        g_lin[oog] = g_ok
        b_lin[oog] = b_ok

    rgb_out = np.stack(
        [
            linear_to_srgb(r_lin),
            linear_to_srgb(g_lin),
            linear_to_srgb(b_lin),
        ],
        axis=-1,
    )
    return np.clip(rgb_out, 0.0, 1.0).astype(np.float32)


def _compute_low_sat_protection(
    rgb_u8: np.ndarray,
    lab_f32: np.ndarray,
    core_mask: np.ndarray,
    threshold: float | None,
) -> np.ndarray:
    """Compute smooth protection weight in [0, 1] for low-saturation prints, labels, or buttons."""
    if threshold is None:
        return np.zeros(rgb_u8.shape[:2], dtype=np.float32)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ConfigError(f"Invalid protect_low_sat_threshold: {threshold!r}")
    thr = float(threshold)
    if not math.isfinite(thr) or not (0.0 <= thr <= 1.0):
        raise ConfigError(f"protect_low_sat_threshold must be in [0.0, 1.0], got {threshold!r}")
    if thr == 0.0:
        return np.zeros(rgb_u8.shape[:2], dtype=np.float32)

    rgb_f = rgb_u8.astype(np.float32) / np.float32(255.0)
    c_max = np.max(rgb_f, axis=-1)
    c_min = np.min(rgb_f, axis=-1)
    sat = (c_max - c_min) / np.maximum(c_max, np.float32(1e-6))

    s_med = float(np.median(sat[core_mask])) if core_mask.any() else 0.0
    if s_med > thr * 1.3:
        raw_w = np.clip((thr * 1.25 - sat) / max(thr * 0.5, 1e-4), 0.0, 1.0)
    else:
        L = lab_f32[..., 0]
        is_low_sat = sat < thr
        white_w = np.clip((L - 85.0) / 8.0, 0.0, 1.0)
        black_w = np.clip((14.0 - L) / 6.0, 0.0, 1.0)
        raw_w = np.where(is_low_sat, np.maximum(white_w, black_w), 0.0)

    raw_w = raw_w.astype(np.float32)
    if float(raw_w.max()) > 0.0:
        raw_w = np.clip(gaussian_blur_2d(raw_w, sigma=0.8), 0.0, 1.0)
    return raw_w.astype(np.float32)


def _compute_hf_corr_qc(
    orig_u8: np.ndarray,
    out_u8: np.ndarray,
    core_mask: np.ndarray,
) -> float:
    """Compute high-frequency luminance correlation inside the eroded foreground core."""
    core_eroded = erode_binary_3x3(core_mask, iterations=4)
    eval_mask = core_eroded if int(core_eroded.sum()) >= 16 else core_mask
    if not eval_mask.any():
        return 1.0

    Lo = srgb_u8_to_lab(orig_u8)[..., 0]
    Lf = srgb_u8_to_lab(out_u8)[..., 0]

    hfo = Lo - gaussian_blur_2d(Lo, sigma=2.0)
    hff = Lf - gaussian_blur_2d(Lf, sigma=2.0)
    vo = hfo[eval_mask]
    vf = hff[eval_mask]
    so = float(np.std(vo))
    sf = float(np.std(vf))
    if so < 1e-6 or sf < 1e-6:
        return 1.0 if abs(so - sf) < 1e-6 else 0.0
    corr = float(np.corrcoef(vo, vf)[0, 1])
    if not math.isfinite(corr):
        return 0.0
    return round(corr, 6)


def recolor_garment(
    rgb_u8: np.ndarray,
    alpha: np.ndarray,
    target_hex: str,
    *,
    strength: float = 1.0,
    preserve_luminance: bool = True,
    protect_low_sat_threshold: float | None = None,
    bg_alpha_threshold: float = 0.02,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Recolor a garment in CIE Lab space while hard-locking background pixels and HF texture."""
    img = np.asarray(rgb_u8)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ConfigError(f"Expected HxWx3 RGB image, got shape {img.shape}")
    if img.dtype != np.uint8:
        img = np.clip(np.rint(img), 0, 255).astype(np.uint8)

    if isinstance(strength, bool) or not isinstance(strength, (int, float)):
        raise ConfigError(f"Invalid strength: {strength!r} (expected float in [0.0, 1.0])")
    strength_f = float(strength)
    if not math.isfinite(strength_f) or not (0.0 <= strength_f <= 1.0):
        raise ConfigError(f"strength must be in [0.0, 1.0], got {strength!r}")
    if not isinstance(preserve_luminance, bool):
        raise ConfigError(f"Invalid preserve_luminance: {preserve_luminance!r} (expected bool)")
    if isinstance(bg_alpha_threshold, bool) or not isinstance(bg_alpha_threshold, (int, float)):
        raise ConfigError(f"Invalid bg_alpha_threshold: {bg_alpha_threshold!r}")
    bg_thr = float(bg_alpha_threshold)
    if not math.isfinite(bg_thr) or not (0.0 <= bg_thr < 1.0):
        raise ConfigError(f"bg_alpha_threshold must be in [0.0, 1.0), got {bg_alpha_threshold!r}")

    norm_hex, target_rgb = parse_hex_color(target_hex)
    alpha_f = normalize_alpha(alpha, img.shape[:2])

    bg_mask = alpha_f <= bg_thr
    fg_mask = ~bg_mask

    core_mask = alpha_f >= 0.90
    if int(core_mask.sum()) < 16:
        core_mask = alpha_f > 0.50
    if int(core_mask.sum()) < 16:
        core_mask = fg_mask

    lab_orig = srgb_u8_to_lab(img)
    protect_w = _compute_low_sat_protection(img, lab_orig, core_mask, protect_low_sat_threshold)
    target_lab = hex_to_lab_f32(norm_hex)

    ref_mask = core_mask & (protect_w < 0.5)
    if int(ref_mask.sum()) < 16:
        ref_mask = core_mask

    if ref_mask.any():
        src_med_lab = np.median(lab_orig[ref_mask], axis=0).astype(np.float32)
    else:
        src_med_lab = target_lab.copy()

    de_before = float(np.linalg.norm(src_med_lab - target_lab))

    t0 = time.perf_counter()
    if strength_f == 0.0 or not fg_mask.any():
        out_u8 = img.copy()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return out_u8, {
            "target_hex": norm_hex,
            "target_rgb": list(target_rgb),
            "target_lab": [round(float(v), 4) for v in target_lab],
            "strength": strength_f,
            "preserve_luminance": preserve_luminance,
            "protect_low_sat_threshold": protect_low_sat_threshold,
            "bg_alpha_threshold": bg_thr,
            "bg_pixels": int(bg_mask.sum()),
            "fg_pixels": int(fg_mask.sum()),
            "core_pixels": int(core_mask.sum()),
            "ref_pixels": int(ref_mask.sum()),
            "protected_pixels": int((fg_mask & (protect_w >= 0.5)).sum()),
            "bg_max_abs_diff": 0,
            "hf_corr": 1.0,
            "src_median_lab": [round(float(v), 4) for v in src_med_lab],
            "dst_median_lab": [round(float(v), 4) for v in src_med_lab],
            "delta_e_before": round(de_before, 4),
            "delta_e_after": round(de_before, 4),
            "delta_e_reduction_ratio": 0.0,
            "elapsed_ms": round(elapsed_ms, 2),
            "passed": True,
        }

    L_src, a_src, b_src = float(src_med_lab[0]), float(src_med_lab[1]), float(src_med_lab[2])
    L_tgt, a_tgt, b_tgt = float(target_lab[0]), float(target_lab[1]), float(target_lab[2])

    L_orig_fg = lab_orig[fg_mask, 0]
    a_orig_fg = lab_orig[fg_mask, 1]
    b_orig_fg = lab_orig[fg_mask, 2]
    eff_w = (strength_f * (1.0 - protect_w[fg_mask])).astype(np.float32)

    if preserve_luminance:
        l_src_c = float(np.clip(L_src, 5.0, 95.0))
        l_tgt_c = float(np.clip(L_tgt, 3.0, 97.0))
        gamma = float(np.clip(math.log(l_tgt_c / 100.0) / math.log(l_src_c / 100.0), 0.20, 4.5))
        L_target_fg = (100.0 * np.power(np.clip(L_orig_fg / 100.0, 1e-5, 1.0), gamma)).astype(np.float32)
        a_target_fg = a_tgt + 0.20 * (a_orig_fg - a_src)
        b_target_fg = b_tgt + 0.20 * (b_orig_fg - b_src)

        L_new = L_orig_fg + eff_w * (L_target_fg - L_orig_fg)
        a_new = a_orig_fg + eff_w * (a_target_fg - a_orig_fg)
        b_new = b_orig_fg + eff_w * (b_target_fg - b_orig_fg)
        rgb_fg_f32 = _clamp_lab_chroma_to_srgb_gamut(L_new, a_new, b_new)
    else:
        L_target_fg = np.clip(L_orig_fg + (L_tgt - L_src), 0.0, 100.0)
        a_target_fg = np.full_like(a_orig_fg, a_tgt)
        b_target_fg = np.full_like(b_orig_fg, b_tgt)

        L_new = L_orig_fg + eff_w * (L_target_fg - L_orig_fg)
        a_new = a_orig_fg + eff_w * (a_target_fg - a_orig_fg)
        b_new = b_orig_fg + eff_w * (b_target_fg - b_orig_fg)
        lab_fg = np.stack([L_new, a_new, b_new], axis=-1).astype(np.float32)
        rgb_fg_f32 = lab_to_srgb_f32(lab_fg)

    alpha_w = np.clip((alpha_f[fg_mask] - bg_thr) / max(1.0 - bg_thr, 1e-6), 0.0, 1.0)[..., None]
    orig_fg_f32 = img[fg_mask].astype(np.float32) / np.float32(255.0)
    blended_fg_u8 = np.clip(
        np.rint((rgb_fg_f32 * alpha_w + orig_fg_f32 * (1.0 - alpha_w)) * 255.0), 0, 255
    ).astype(np.uint8)

    out_u8 = img.copy()
    out_u8[fg_mask] = blended_fg_u8
    out_u8[bg_mask] = img[bg_mask]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if bg_mask.any():
        bg_diff = np.abs(out_u8[bg_mask].astype(np.int16) - img[bg_mask].astype(np.int16))
        bg_max_abs_diff = int(bg_diff.max())
    else:
        bg_max_abs_diff = 0

    hf_corr = _compute_hf_corr_qc(img, out_u8, core_mask)

    lab_out_ref = srgb_u8_to_lab(out_u8[ref_mask])
    dst_med_lab = np.median(lab_out_ref, axis=0).astype(np.float32)
    de_after = float(np.linalg.norm(dst_med_lab - target_lab))
    reduction = 0.0 if de_before < 1e-6 else float((de_before - de_after) / de_before)

    passed = (bg_max_abs_diff == 0) and (hf_corr >= _HF_CORR_GATE)
    metrics: dict[str, Any] = {
        "target_hex": norm_hex,
        "target_rgb": list(target_rgb),
        "target_lab": [round(float(v), 4) for v in target_lab],
        "strength": strength_f,
        "preserve_luminance": preserve_luminance,
        "protect_low_sat_threshold": protect_low_sat_threshold,
        "bg_alpha_threshold": bg_thr,
        "bg_pixels": int(bg_mask.sum()),
        "fg_pixels": int(fg_mask.sum()),
        "core_pixels": int(core_mask.sum()),
        "ref_pixels": int(ref_mask.sum()),
        "protected_pixels": int((fg_mask & (protect_w >= 0.5)).sum()),
        "bg_max_abs_diff": bg_max_abs_diff,
        "hf_corr": hf_corr,
        "src_median_lab": [round(float(v), 4) for v in src_med_lab],
        "dst_median_lab": [round(float(v), 4) for v in dst_med_lab],
        "delta_e_before": round(de_before, 4),
        "delta_e_after": round(de_after, 4),
        "delta_e_reduction_ratio": round(reduction, 4),
        "elapsed_ms": round(elapsed_ms, 2),
        "passed": passed,
    }
    return out_u8, metrics


def _save_atomic_png(im: Image.Image, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    im.save(tmp, format="PNG")
    os.replace(tmp, dst)


def _save_atomic_json(payload: dict[str, Any], dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, dst)


def recolor_image_batch(
    image_path: Path | str,
    colors: str | Sequence[str],
    out_dir: Path | str,
    *,
    mask_path: Path | str | None = None,
    alpha_from_input: bool = False,
    strength: float = 1.0,
    preserve_luminance: bool = True,
    protect_low_sat_threshold: float | None = None,
    with_detail_sheet: bool = False,
    tile_size: int = 320,
    theme: str = "dark",
    resample: str = "nearest",
    bg_alpha_threshold: float = 0.02,
    raise_on_gate_fail: bool = False,
) -> dict[str, Any]:
    """Batch-recolor one garment image into multiple SKU PNGs with optional 200% compare sheet."""
    img_p = Path(image_path)
    out_p = Path(out_dir)
    if not img_p.is_file():
        raise ConfigError(f"Input image not found: {img_p}")
    assert_output_dir_safe(out_p, input_paths=[img_p])

    parsed_colors = parse_hex_color_list(colors=colors)

    with Image.open(img_p) as im:
        has_alpha = "A" in im.mode
        rgba_arr = np.array(im.convert("RGBA"), dtype=np.uint8) if has_alpha else None
        rgb_u8 = np.array(im.convert("RGB"), dtype=np.uint8)

    if mask_path:
        alpha = load_external_mask(mask_path, rgb_u8.shape[:2])
        mask_source = str(Path(mask_path))
    elif alpha_from_input or rgba_arr is not None:
        if rgba_arr is None:
            raise ConfigError(f"Input image has no alpha channel for --alpha-from-input: {img_p}")
        alpha = rgba_arr[..., 3].astype(np.float32) / 255.0
        mask_source = f"{img_p}#alpha"
    else:
        raise ConfigError("A garment mask is required (--mask PATH or RGBA input with --alpha-from-input)")

    out_p.mkdir(parents=True, exist_ok=True)
    stem = img_p.stem
    skus_out: list[dict[str, Any]] = []
    sku_sheets: list[dict[str, Any]] = [{"label": "Original", "rgb": rgb_u8, "hex": None, "metrics": None}]
    all_passed = True

    for norm_hex, _ in parsed_colors:
        hex_code = norm_hex.lstrip("#")
        out_u8, metrics = recolor_garment(
            rgb_u8,
            alpha,
            norm_hex,
            strength=strength,
            preserve_luminance=preserve_luminance,
            protect_low_sat_threshold=protect_low_sat_threshold,
            bg_alpha_threshold=bg_alpha_threshold,
        )
        dst = out_p / f"{stem}_{hex_code}.png"
        _save_atomic_png(Image.fromarray(out_u8, mode="RGB"), dst)
        if not metrics["passed"]:
            all_passed = False
        skus_out.append(
            {
                "hex": norm_hex,
                "label": norm_hex,
                "path": str(dst),
                "metrics": metrics,
            }
        )
        sku_sheets.append(
            {
                "label": norm_hex,
                "rgb": out_u8,
                "hex": norm_hex,
                "metrics": metrics,
            }
        )

    compare_sheet_path: str | None = None
    compare_meta: dict[str, Any] | None = None
    if with_detail_sheet:
        from .detail_sheet import render_sku_comparison_sheet, save_detail_sheet_file

        sheet_im, compare_meta = render_sku_comparison_sheet(
            sku_sheets,
            alpha,
            title=f"{stem} Multi-SKU 200% Detail Compare",
            tile_size=tile_size,
            theme=theme,
            resample=resample,
        )
        sheet_p = out_p / f"{stem}_sku_compare.png"
        save_detail_sheet_file(sheet_im, sheet_p, input_paths=[img_p])
        compare_sheet_path = str(sheet_p)

    report: dict[str, Any] = {
        "ok": all_passed,
        "input": str(img_p),
        "mask": mask_source,
        "out_dir": str(out_p),
        "size_wh": [int(rgb_u8.shape[1]), int(rgb_u8.shape[0])],
        "strength": float(strength),
        "preserve_luminance": bool(preserve_luminance),
        "protect_low_sat_threshold": protect_low_sat_threshold,
        "all_passed": all_passed,
        "skus": skus_out,
        "compare_sheet": compare_sheet_path,
        "compare_meta": compare_meta,
    }
    report_path = out_p / f"{stem}_recolor_report.json"
    _save_atomic_json(report, report_path)
    report["report_path"] = str(report_path)

    if raise_on_gate_fail and not all_passed:
        failed = [s["hex"] for s in skus_out if not s["metrics"]["passed"]]
        raise FidelityError(f"Recolor quality gate failed for: {', '.join(failed)}")
    return report
