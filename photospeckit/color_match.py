"""Batch color-temperature & exposure matching engine for studio & e-commerce photo shoots.

Pure NumPy + Pillow implementation (zero OpenCV, zero GPU):
  - series_wb : align only white-balance neutral shift (a*/b*) and monotonic
                power-law exposure (L*) with C1 highlight roll-off, preserving
                distinct garment hues across a multi-color shoot.
  - same_sku  : align exposure + white balance + gentle foreground L/a/b median
                matching across multiple angles of the same SKU/color.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw

from . import ConfigError, ProtectedPathError
from ._math import (
    delta_e_2000,
    lab_to_srgb_u8,
    load_font,
    resize_float_mask,
    srgb_u8_to_lab,
)

IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"})
VALID_MODES = ("series_wb", "same_sku")


def _trimmed_stats(vals: np.ndarray) -> tuple[float, float]:
    """Return (median, IQR) after trimming [p5, p95] extremes."""
    arr = vals.reshape(-1)
    if arr.size == 0:
        return 0.0, 0.0
    if arr.size >= 20:
        lo, hi = np.percentile(arr, [5.0, 95.0])
        trimmed = arr[(arr >= lo) & (arr <= hi)]
        if trimmed.size > 0:
            arr = trimmed
    q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return float(q50), float(q75 - q25)


def load_image_and_alpha(
    image_path: str | Path,
    mask_path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """Load RGB uint8 image + optional float32 alpha mask [0, 1]."""
    p = Path(image_path)
    if not p.is_file():
        raise ConfigError(f"Image not found: {p}")
    with Image.open(p) as im:
        had_alpha = "A" in im.mode
        rgba = np.array(im.convert("RGBA"), dtype=np.uint8)
        rgb = rgba[..., :3].copy()
        emb_alpha = (rgba[..., 3].astype(np.float32) / 255.0) if had_alpha else None

    if mask_path is not None:
        mp = Path(mask_path)
        if not mp.is_file():
            raise ConfigError(f"Mask not found: {mp}")
        with Image.open(mp) as mim:
            if "A" in mim.mode:
                m_rgba = np.array(mim.convert("RGBA"), dtype=np.uint8)
                a_ch = m_rgba[..., 3]
                if int(a_ch.min()) < 250:
                    m_arr = a_ch.astype(np.float32) / 255.0
                else:
                    m_arr = np.array(mim.convert("L"), dtype=np.float32) / 255.0
            else:
                m_arr = np.array(mim.convert("L"), dtype=np.float32) / 255.0
        if m_arr.shape[:2] != rgb.shape[:2]:
            m_arr = resize_float_mask(m_arr, rgb.shape[1], rgb.shape[0])
        return rgb, np.clip(m_arr, 0.0, 1.0).astype(np.float32), had_alpha

    return rgb, emb_alpha, had_alpha


def _find_matching_mask(img_path: Path, mask_dir: Path | None) -> Path | None:
    if mask_dir is None:
        return None
    if not mask_dir.is_dir():
        raise ConfigError(f"mask-dir not found: {mask_dir}")
    stem = img_path.stem
    for cand in (
        mask_dir / f"{stem}.png",
        mask_dir / f"{stem}_mask.png",
        mask_dir / f"{stem}.mask.png",
        mask_dir / f"{stem}.jpg",
        mask_dir / f"{stem}_mask.jpg",
    ):
        if cand.is_file():
            return cand
    return None


def _collect_inputs(
    in_dir: str | Path | None = None,
    inputs: Sequence[str | Path] | None = None,
) -> list[Path]:
    paths: list[Path] = []
    if in_dir is not None and inputs:
        raise ConfigError("Specify only one of --in-dir or --inputs")
    if in_dir is not None:
        d = Path(in_dir)
        if not d.is_dir():
            raise ConfigError(f"Input directory not found: {d}")
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                paths.append(p)
    elif inputs:
        for raw in inputs:
            p = Path(raw)
            if not p.is_file():
                raise ConfigError(f"Input file not found: {p}")
            if p.suffix.lower() not in IMAGE_EXTS:
                raise ConfigError(f"Unsupported image extension: {p}")
            paths.append(p)
    else:
        raise ConfigError("Provide --in-dir or --inputs")
    if not paths:
        raise ConfigError("No input images found")
    return paths


def extract_color_profile(
    rgb_u8: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    name: str = "",
) -> dict[str, Any]:
    """Extract robust trimmed CIE Lab exposure, neutral-WB, and foreground statistics."""
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ConfigError("rgb_u8 must be HxWx3")
    lab = srgb_u8_to_lab(rgb_u8)
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]
    chroma = np.hypot(a, b)

    h, w = L.shape
    total_px = h * w
    if mask is not None:
        m = np.asarray(mask, dtype=np.float32)
        if m.shape[:2] != (h, w):
            raise ConfigError(f"Mask shape {m.shape[:2]} does not match image {(h, w)}")
        fg_bool = m > 0.5
        if int(fg_bool.sum()) < 32:
            fg_bool = m > 0.02
        active_bool = fg_bool if int(fg_bool.sum()) >= 32 else np.ones((h, w), dtype=bool)
        has_mask = True
    else:
        active_bool = np.ones((h, w), dtype=bool)
        has_mask = False

    L_act = L[active_bool]
    L_p15, L_p50, L_p85 = [float(x) for x in np.percentile(L_act, [15.0, 50.0, 85.0])]

    neut_cond = (chroma < 18.0) & (L > 20.0) & (L < 92.0)
    neut_active = neut_cond & active_bool

    if int(neut_active.sum()) >= 32:
        neut_sel = neut_active
        neut_src = "active_neutral"
    elif int(neut_cond.sum()) >= 32:
        neut_sel = neut_cond
        neut_src = "global_neutral"
    else:
        neut_sel = None
        neut_src = "none"

    if neut_sel is not None:
        a_neut, _ = _trimmed_stats(a[neut_sel])
        b_neut, _ = _trimmed_stats(b[neut_sel])
        neut_count = int(neut_sel.sum())
    else:
        a_neut, b_neut, neut_count = 0.0, 0.0, 0

    fg_L_med, fg_L_iqr = _trimmed_stats(L[active_bool])
    fg_a_med, fg_a_iqr = _trimmed_stats(a[active_bool])
    fg_b_med, fg_b_iqr = _trimmed_stats(b[active_bool])

    hi_clip = float(np.mean(np.all(rgb_u8 >= 253, axis=-1)) * 100.0)
    lo_clip = float(np.mean(L < 3.0) * 100.0)

    return {
        "name": name,
        "size": [int(w), int(h)],
        "has_mask": has_mask,
        "fg_count": int(active_bool.sum()),
        "total_pixels": int(total_px),
        "L_p15": round(L_p15, 4),
        "L_p50": round(L_p50, 4),
        "L_p85": round(L_p85, 4),
        "a_neutral": round(a_neut, 4),
        "b_neutral": round(b_neut, 4),
        "neutral_count": neut_count,
        "neutral_source": neut_src,
        "L_med": round(fg_L_med, 4),
        "a_med": round(fg_a_med, 4),
        "b_med": round(fg_b_med, 4),
        "L_iqr": round(fg_L_iqr, 4),
        "a_iqr": round(fg_a_iqr, 4),
        "b_iqr": round(fg_b_iqr, 4),
        "highlight_clip_pct": round(hi_clip, 4),
        "shadow_clip_pct": round(lo_clip, 4),
    }


def _auto_ref_score(prof: dict[str, Any]) -> float:
    """Lower is better: centered brightness, neutral WB, minimal clipped highlights."""
    exp_pen = abs(float(prof["L_p50"]) - 55.0)
    wb_pen = math.hypot(float(prof["a_neutral"]), float(prof["b_neutral"])) * 2.0
    hi_pen = float(prof["highlight_clip_pct"]) * 5.0
    lo_pen = float(prof["shadow_clip_pct"]) * 2.0
    no_neut_pen = 15.0 if prof.get("neutral_source") == "none" else 0.0
    return exp_pen + wb_pen + hi_pen + lo_pen + no_neut_pen


def select_auto_reference(
    paths: Sequence[Path],
    masks: Sequence[Path | None] | None = None,
) -> tuple[int, Path, dict[str, Any]]:
    """Pick the most balanced, neutral, unclipped image from a sequence."""
    best_idx = 0
    best_score = float("inf")
    best_prof: dict[str, Any] = {}
    for idx, p in enumerate(paths):
        mp = masks[idx] if masks is not None else None
        rgb, alpha, _ = load_image_and_alpha(p, mp)
        prof = extract_color_profile(rgb, alpha, name=p.name)
        sc = _auto_ref_score(prof)
        if sc < best_score:
            best_score = sc
            best_idx = idx
            best_prof = prof
    best_prof["auto_score"] = round(best_score, 4)
    return best_idx, paths[best_idx], best_prof


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _apply_exposure_curve(
    L: np.ndarray,
    src_p50: float,
    target_p50: float,
    max_l_shift: float,
    strength: float,
) -> tuple[np.ndarray, float]:
    """Monotonic power-law L* shift with C1 smooth highlight roll-off."""
    raw_dl = target_p50 - src_p50
    clamped_dl = max(-max_l_shift, min(max_l_shift, raw_dl)) * strength
    if abs(clamped_dl) < 1e-4 or src_p50 <= 1.0 or src_p50 >= 99.0:
        return L.copy(), 0.0

    desired_p50 = max(2.0, min(98.0, src_p50 + clamped_dl))
    sn = max(0.02, min(0.98, src_p50 / 100.0))
    tn = max(0.02, min(0.98, desired_p50 / 100.0))
    gamma = max(0.55, min(1.85, math.log(tn) / math.log(sn)))

    L_norm = np.clip(L / 100.0, 0.0, 1.0)
    L_gamma = np.power(L_norm, np.float32(gamma)) * 100.0
    delta = L_gamma - L

    if clamped_dl > 0.0:
        hi_w = 1.0 - _smoothstep(80.0, 99.0, L)
        delta = delta * hi_w
    else:
        hi_w = 1.0 - 0.35 * _smoothstep(94.0, 99.8, L)
        delta = delta * hi_w

    delta = np.clip(delta, -max_l_shift, max_l_shift)
    L_out = np.clip(L + delta, 0.0, 99.8 if clamped_dl > 0.0 else 100.0)
    return L_out.astype(np.float32), float(clamped_dl)


def _profile_delta_e(prof: dict[str, Any], ref: dict[str, Any], mode: str) -> float:
    if mode == "series_wb":
        a_p = prof["a_neutral"] if prof["neutral_source"] != "none" else 0.0
        b_p = prof["b_neutral"] if prof["neutral_source"] != "none" else 0.0
        a_r = ref["a_neutral"] if ref["neutral_source"] != "none" else 0.0
        b_r = ref["b_neutral"] if ref["neutral_source"] != "none" else 0.0
        return delta_e_2000((prof["L_p50"], a_p, b_p), (ref["L_p50"], a_r, b_r))
    return delta_e_2000((prof["L_med"], prof["a_med"], prof["b_med"]), (ref["L_med"], ref["a_med"], ref["b_med"]))


def match_image_to_profile(
    rgb_u8: np.ndarray,
    ref_profile: dict[str, Any],
    *,
    mode: str = "series_wb",
    strength: float = 0.85,
    max_l_shift: float = 12.0,
    max_ab_shift: float = 10.0,
    mask: np.ndarray | None = None,
    lock_background: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Align a single RGB uint8 image to ref_profile gently in CIE Lab space."""
    if mode not in VALID_MODES:
        raise ConfigError(f"Invalid mode {mode!r}; expected one of {VALID_MODES}")
    if isinstance(strength, bool) or not isinstance(strength, (int, float)):
        raise ConfigError(f"strength must be a number in [0.0, 1.0], got {strength!r}")
    s = float(strength)
    if not math.isfinite(s) or not (0.0 <= s <= 1.0):
        raise ConfigError(f"strength must be in [0.0, 1.0], got {strength!r}")
    max_l = float(max_l_shift)
    max_ab = float(max_ab_shift)
    if max_l < 0.0 or max_ab < 0.0:
        raise ConfigError("max_l_shift and max_ab_shift must be >= 0")

    src_prof = extract_color_profile(rgb_u8, mask)

    if s == 0.0:
        out_u8 = rgb_u8.copy()
        de_before = _profile_delta_e(src_prof, ref_profile, mode)
        return out_u8, {
            "mode": mode,
            "strength": 0.0,
            "applied_dL": 0.0,
            "applied_da": 0.0,
            "applied_db": 0.0,
            "before_delta_e00": round(de_before, 4),
            "after_delta_e00": round(de_before, 4),
            "before_delta_l": round(float(src_prof["L_p50"] - ref_profile["L_p50"]), 4),
            "after_delta_l": round(float(src_prof["L_p50"] - ref_profile["L_p50"]), 4),
            "max_abs_diff_all": 0,
            "max_abs_diff_bg": 0,
            "src_profile": src_prof,
            "after_profile": src_prof,
        }

    lab = srgb_u8_to_lab(rgb_u8)
    L_in = lab[..., 0]
    a_in = lab[..., 1]
    b_in = lab[..., 2]

    if mode == "series_wb":
        src_l_anchor = float(src_prof["L_p50"])
        ref_l_anchor = float(ref_profile["L_p50"])
        if src_prof["neutral_source"] != "none" and ref_profile["neutral_source"] != "none":
            raw_da = float(ref_profile["a_neutral"]) - float(src_prof["a_neutral"])
            raw_db = float(ref_profile["b_neutral"]) - float(src_prof["b_neutral"])
        else:
            raw_da = 0.0
            raw_db = 0.0
    else:
        src_l_anchor = float(src_prof["L_med"])
        ref_l_anchor = float(ref_profile["L_med"])
        raw_da = float(ref_profile["a_med"]) - float(src_prof["a_med"])
        raw_db = float(ref_profile["b_med"]) - float(src_prof["b_med"])

    da = max(-max_ab, min(max_ab, raw_da)) * s
    db = max(-max_ab, min(max_ab, raw_db)) * s
    L_out, applied_dl = _apply_exposure_curve(L_in, src_l_anchor, ref_l_anchor, max_l, s)

    chroma_w = 1.0 - 0.5 * _smoothstep(94.0, 99.8, L_in)
    a_out = np.clip(a_in + np.float32(da) * chroma_w, -128.0, 127.0)
    b_out = np.clip(b_in + np.float32(db) * chroma_w, -128.0, 127.0)

    out_rgb = lab_to_srgb_u8(np.stack([L_out, a_out, b_out], axis=-1))

    max_bg_diff = 0
    if mask is not None and lock_background:
        m = np.asarray(mask, dtype=np.float32)
        bg = m <= 0.02
        out_rgb = np.where(
            m[..., None] <= 0.02,
            rgb_u8,
            np.clip(
                np.rint(
                    rgb_u8.astype(np.float32) * (1.0 - m[..., None])
                    + out_rgb.astype(np.float32) * m[..., None]
                ),
                0.0,
                255.0,
            ).astype(np.uint8),
        )
        if np.any(bg):
            max_bg_diff = int(np.max(np.abs(out_rgb[bg].astype(np.int16) - rgb_u8[bg].astype(np.int16))))

    after_prof = extract_color_profile(out_rgb, mask)
    de_before = _profile_delta_e(src_prof, ref_profile, mode)
    de_after = _profile_delta_e(after_prof, ref_profile, mode)
    max_all_diff = int(np.max(np.abs(out_rgb.astype(np.int16) - rgb_u8.astype(np.int16))))

    info = {
        "mode": mode,
        "strength": s,
        "applied_dL": round(applied_dl, 4),
        "applied_da": round(float(da), 4),
        "applied_db": round(float(db), 4),
        "before_delta_e00": round(de_before, 4),
        "after_delta_e00": round(de_after, 4),
        "before_delta_l": round(float(src_l_anchor - ref_l_anchor), 4),
        "after_delta_l": round(
            float((after_prof["L_p50"] if mode == "series_wb" else after_prof["L_med"]) - ref_l_anchor),
            4,
        ),
        "max_abs_diff_all": max_all_diff,
        "max_abs_diff_bg": max_bg_diff,
        "highlight_clip_before_pct": src_prof["highlight_clip_pct"],
        "highlight_clip_after_pct": after_prof["highlight_clip_pct"],
        "src_profile": src_prof,
        "after_profile": after_prof,
    }
    return out_rgb, info


def render_consistency_sheet(
    pairs: Sequence[dict[str, Any]],
    out_path: str | Path,
    *,
    mode: str = "series_wb",
    strength: float = 0.85,
    ref_name: str = "",
    summary: dict[str, Any] | None = None,
    tile_max_w: int = 360,
    tile_max_h: int = 400,
) -> Path:
    """Render a 2xN Before/After consistency comparison PNG on #111827 slate background."""
    if not pairs:
        raise ConfigError("No pairs to render")
    bg_rgb = (17, 24, 39)      # #111827
    card_rgb = (26, 35, 50)    # #1a2332
    text_rgb = (232, 238, 247)
    muted_rgb = (148, 163, 184)
    ok_rgb = (52, 211, 153)
    warn_rgb = (251, 191, 36)

    font_h = load_font(18, bold=True)
    font_s = load_font(13, bold=False)
    font_l = load_font(12, bold=False)

    n = len(pairs)
    pad = 16
    gap = 12
    header_h = 68
    cap_h = 46
    col_w = tile_max_w + 12
    row_h = tile_max_h + cap_h + 12

    sheet_w = pad * 2 + n * col_w + (n - 1) * gap
    sheet_h = pad * 2 + header_h + 2 * row_h + gap + 24

    canvas = Image.new("RGB", (sheet_w, sheet_h), bg_rgb)
    draw = ImageDraw.Draw(canvas)

    s = summary or {}
    title = f"Color Match Consistency Sheet  |  mode={mode}  strength={strength}  ref={ref_name}"
    stats = (
        f"Mean dE00: {s.get('mean_de00_before', 0):.2f} -> {s.get('mean_de00_after', 0):.2f}   |   "
        f"Max dE00: {s.get('max_de00_before', 0):.2f} -> {s.get('max_de00_after', 0):.2f}   |   "
        f"Variance Reduction: {s.get('variance_reduction_pct', 0):.1f}%"
    )
    draw.text((pad, pad), title, font=font_h, fill=text_rgb)
    draw.text(
        (pad, pad + 30),
        stats,
        font=font_s,
        fill=ok_rgb if (s.get("variance_reduction_pct", 0) >= 50) else warn_rgb,
    )

    y_row0 = pad + header_h
    draw.text((pad, y_row0 - 20), "ROW 1: BEFORE (Original)", font=font_l, fill=muted_rgb)
    y_row1 = y_row0 + row_h + gap + 20
    draw.text((pad, y_row1 - 20), "ROW 2: AFTER (Matched)", font=font_l, fill=ok_rgb)

    for idx, item in enumerate(pairs):
        cx = pad + idx * (col_w + gap)
        for row_idx, key in ((0, "before_rgb"), (1, "after_rgb")):
            ry = y_row0 if row_idx == 0 else y_row1
            draw.rounded_rectangle([cx, ry, cx + col_w, ry + row_h], radius=8, fill=card_rgb)
            im = Image.fromarray(item[key], mode="RGB")
            im.thumbnail((tile_max_w, tile_max_h), Image.Resampling.LANCZOS)
            ix = cx + (col_w - im.width) // 2
            iy = ry + 6 + (tile_max_h - im.height) // 2
            canvas.paste(im, (ix, iy))

            ty = ry + tile_max_h + 10
            nm = str(item.get("name") or f"img_{idx}")[:28]
            if row_idx == 0:
                line2 = f"dE00={item['before_delta_e00']:.2f}  dL={item['before_delta_l']:+.2f}"
                col_txt = warn_rgb if item["before_delta_e00"] >= 2.0 else muted_rgb
            else:
                line2 = f"dE00={item['after_delta_e00']:.2f}  dL={item['after_delta_l']:+.2f}"
                col_txt = ok_rgb
            draw.text((cx + 8, ty), nm, font=font_l, fill=text_rgb)
            draw.text((cx + 8, ty + 18), line2, font=font_l, fill=col_txt)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_p, format="PNG")
    return out_p


def _safe_save_image(
    rgb_u8: np.ndarray,
    out_path: Path,
    *,
    had_alpha: bool,
    alpha_arr: np.ndarray | None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if had_alpha and alpha_arr is not None and out_path.suffix.lower() == ".png":
        a_u8 = np.clip(np.rint(alpha_arr * 255.0), 0.0, 255.0).astype(np.uint8)
        rgba = np.dstack([rgb_u8, a_u8])
        Image.fromarray(rgba, mode="RGBA").save(out_path, format="PNG")
    elif out_path.suffix.lower() in (".jpg", ".jpeg"):
        Image.fromarray(rgb_u8, mode="RGB").save(out_path, format="JPEG", quality=95, subsampling=0)
    else:
        Image.fromarray(rgb_u8, mode="RGB").save(out_path, format="PNG")


def match_batch(
    *,
    in_dir: str | Path | None = None,
    inputs: Sequence[str | Path] | None = None,
    out_dir: str | Path,
    ref: str | Path = "auto",
    mode: str = "series_wb",
    strength: float = 0.85,
    max_l_shift: float = 12.0,
    max_ab_shift: float = 10.0,
    mask_dir: str | Path | None = None,
    lock_background: bool = False,
    sheet: bool = False,
) -> dict[str, Any]:
    """Run batch color-temperature & exposure matching and emit metrics report."""
    t0 = time.perf_counter()
    if mode not in VALID_MODES:
        raise ConfigError(f"Invalid mode {mode!r}; expected one of {VALID_MODES}")
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not (0.0 <= float(strength) <= 1.0):
        raise ConfigError(f"strength must be in [0.0, 1.0], got {strength!r}")

    in_paths = _collect_inputs(in_dir=in_dir, inputs=inputs)
    out_p = Path(out_dir).resolve()
    for ip in in_paths:
        if ip.resolve().parent == out_p:
            raise ProtectedPathError(f"out_dir must not equal input directory: {out_p}")

    m_dir = Path(mask_dir) if mask_dir else None
    mask_paths = [_find_matching_mask(p, m_dir) for p in in_paths]

    ref_str = str(ref or "auto").strip()
    if ref_str.lower() == "auto":
        ref_idx, ref_path, ref_prof = select_auto_reference(in_paths, mask_paths)
        ref_source = "auto"
    else:
        ref_path = Path(ref_str)
        if not ref_path.is_file():
            raise ConfigError(f"Reference image not found: {ref_path}")
        ref_mask = _find_matching_mask(ref_path, m_dir)
        ref_rgb, ref_alpha, _ = load_image_and_alpha(ref_path, ref_mask)
        ref_prof = extract_color_profile(ref_rgb, ref_alpha, name=ref_path.name)
        ref_idx = -1
        ref_source = "explicit"

    out_p.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    sheet_pairs: list[dict[str, Any]] = []

    de_before_list: list[float] = []
    de_after_list: list[float] = []
    dl_before_list: list[float] = []
    dl_after_list: list[float] = []
    da_before_list: list[float] = []
    da_after_list: list[float] = []
    db_before_list: list[float] = []
    db_after_list: list[float] = []

    for idx, ip in enumerate(in_paths):
        it0 = time.perf_counter()
        rgb, alpha, had_alpha = load_image_and_alpha(ip, mask_paths[idx])
        matched_rgb, info = match_image_to_profile(
            rgb,
            ref_prof,
            mode=mode,
            strength=strength,
            max_l_shift=max_l_shift,
            max_ab_shift=max_ab_shift,
            mask=alpha,
            lock_background=lock_background,
        )
        out_name = ip.name if ip.suffix.lower() in (".png", ".jpg", ".jpeg") else f"{ip.stem}.png"
        dest = out_p / out_name
        _safe_save_image(matched_rgb, dest, had_alpha=had_alpha, alpha_arr=alpha)

        sp = info["src_profile"]
        ap = info["after_profile"]
        de_before_list.append(float(info["before_delta_e00"]))
        de_after_list.append(float(info["after_delta_e00"]))
        dl_before_list.append(float(info["before_delta_l"]))
        dl_after_list.append(float(info["after_delta_l"]))
        if mode == "series_wb":
            da_b = sp["a_neutral"] - ref_prof["a_neutral"]
            da_a = ap["a_neutral"] - ref_prof["a_neutral"]
            db_b = sp["b_neutral"] - ref_prof["b_neutral"]
            db_a = ap["b_neutral"] - ref_prof["b_neutral"]
        else:
            da_b = sp["a_med"] - ref_prof["a_med"]
            da_a = ap["a_med"] - ref_prof["a_med"]
            db_b = sp["b_med"] - ref_prof["b_med"]
            db_a = ap["b_med"] - ref_prof["b_med"]
        da_before_list.append(float(da_b))
        da_after_list.append(float(da_a))
        db_before_list.append(float(db_b))
        db_after_list.append(float(db_a))

        items.append(
            {
                "input": str(ip),
                "output": str(dest),
                "name": ip.name,
                "is_ref": (idx == ref_idx) or (ip.resolve() == ref_path.resolve()),
                "applied_dL": info["applied_dL"],
                "applied_da": info["applied_da"],
                "applied_db": info["applied_db"],
                "before_delta_e00": info["before_delta_e00"],
                "after_delta_e00": info["after_delta_e00"],
                "before_delta_l": info["before_delta_l"],
                "after_delta_l": info["after_delta_l"],
                "highlight_clip_before_pct": info["highlight_clip_before_pct"],
                "highlight_clip_after_pct": info["highlight_clip_after_pct"],
                "max_abs_diff_all": info["max_abs_diff_all"],
                "max_abs_diff_bg": info["max_abs_diff_bg"],
                "elapsed_ms": round((time.perf_counter() - it0) * 1000.0, 1),
            }
        )
        if sheet:
            sheet_pairs.append(
                {
                    "name": ip.name,
                    "before_rgb": rgb,
                    "after_rgb": matched_rgb,
                    "before_delta_e00": info["before_delta_e00"],
                    "after_delta_e00": info["after_delta_e00"],
                    "before_delta_l": info["before_delta_l"],
                    "after_delta_l": info["after_delta_l"],
                }
            )

    mean_sq_b = float(np.mean(np.square(de_before_list))) if de_before_list else 0.0
    mean_sq_a = float(np.mean(np.square(de_after_list))) if de_after_list else 0.0
    var_red = ((mean_sq_b - mean_sq_a) / mean_sq_b * 100.0) if mean_sq_b > 1e-9 else 0.0

    summary = {
        "count": len(items),
        "mode": mode,
        "strength": float(strength),
        "ref_source": ref_source,
        "ref_path": str(ref_path),
        "ref_name": ref_path.name,
        "mean_de00_before": round(float(np.mean(de_before_list)), 4),
        "mean_de00_after": round(float(np.mean(de_after_list)), 4),
        "max_de00_before": round(float(np.max(de_before_list)), 4),
        "max_de00_after": round(float(np.max(de_after_list)), 4),
        "std_dl_before": round(float(np.std(dl_before_list)), 4),
        "std_dl_after": round(float(np.std(dl_after_list)), 4),
        "std_da_before": round(float(np.std(da_before_list)), 4),
        "std_da_after": round(float(np.std(da_after_list)), 4),
        "std_db_before": round(float(np.std(db_before_list)), 4),
        "std_db_after": round(float(np.std(db_after_list)), 4),
        "variance_reduction_pct": round(var_red, 2),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }

    sheet_path: str | None = None
    if sheet:
        sp_path = render_consistency_sheet(
            sheet_pairs,
            out_p / "consistency_sheet.png",
            mode=mode,
            strength=strength,
            ref_name=ref_path.name,
            summary=summary,
        )
        sheet_path = str(sp_path)

    report = {
        "ok": True,
        "schema": "photospeckit.color-match/v1",
        "out_dir": str(out_p),
        "ref_profile": ref_prof,
        "summary": summary,
        "sheet_path": sheet_path,
        "items": items,
    }
    report_path = out_p / "color_match_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report["report_path"] = str(report_path)
    return report
