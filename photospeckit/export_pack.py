"""Multi-platform e-commerce export, compliance QC, binary-search compression, and packager.

Pure Pillow / NumPy / Python standard library implementation (zero extra dependencies).
"""

from __future__ import annotations

import base64
import copy
import datetime as _dt
import hashlib
import html
import io
import json
import math
import os
import re
import zipfile
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFile, ImageFilter, PngImagePlugin
from PIL.ExifTags import Base as ExifBase

from . import ConfigError, __version__, assert_output_dir_safe
from ._math import load_external_mask, load_font

SUPPORTED_IMAGE_EXTS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
)
SUPPORTED_FORMATS: frozenset[str] = frozenset({"JPEG", "WEBP", "PNG"})
_FORMAT_DEFAULT_EXT: dict[str, str] = {
    "JPEG": ".jpg",
    "WEBP": ".webp",
    "PNG": ".png",
}
_PLATFORM_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")

BUILTIN_PLATFORM_SPECS: dict[str, dict[str, Any]] = {
    "main_1x1": {
        "label": "Square Main Image 1:1",
        "mode": "fixed",
        "width": 800,
        "height": 800,
        "format": "JPEG",
        "ext": ".jpg",
        "max_kb": 500,
        "safe_margin_pct": 5.0,
        "require_white_bg": False,
        "white_bg_min_rgb": 250.0,
    },
    "main_3x4": {
        "label": "Vertical Main Image 3:4",
        "mode": "fixed",
        "width": 1200,
        "height": 1600,
        "format": "JPEG",
        "ext": ".jpg",
        "max_kb": 1500,
        "safe_margin_pct": 5.0,
        "require_white_bg": False,
        "white_bg_min_rgb": 250.0,
    },
    "white_bg_1x1": {
        "label": "Pure White Background 1:1",
        "mode": "fixed",
        "width": 800,
        "height": 800,
        "format": "JPEG",
        "ext": ".jpg",
        "max_kb": 500,
        "safe_margin_pct": 6.0,
        "require_white_bg": True,
        "white_bg_min_rgb": 250.0,
    },
    "feed_3x4": {
        "label": "Social / Mobile Feed 3:4",
        "mode": "fixed",
        "width": 1080,
        "height": 1440,
        "format": "JPEG",
        "ext": ".jpg",
        "max_kb": 1500,
        "safe_margin_pct": 4.0,
        "require_white_bg": False,
        "white_bg_min_rgb": 250.0,
    },
    "detail_790": {
        "label": "Detail Slice Fixed Width 790",
        "mode": "fixed_width",
        "width": 790,
        "height": None,
        "format": "JPEG",
        "ext": ".jpg",
        "max_kb": 1000,
        "safe_margin_pct": 0.0,
        "require_white_bg": False,
        "white_bg_min_rgb": 250.0,
    },
}

DEFAULT_PLATFORMS: tuple[str, ...] = tuple(BUILTIN_PLATFORM_SPECS.keys())


def _is_real_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_bytes(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def _validate_platform_spec(name: str, spec: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(name, str) or not _PLATFORM_NAME_RE.match(name):
        raise ConfigError(
            f"Invalid platform name {name!r}: only [A-Za-z0-9_-] characters are allowed"
        )
    if not isinstance(spec, dict):
        raise ConfigError(f"Spec for platform {name!r} must be a JSON object")

    mode = str(spec.get("mode", "fixed"))
    if mode not in ("fixed", "fixed_width"):
        raise ConfigError(f"Platform {name!r}: invalid mode {mode!r} (expected 'fixed' or 'fixed_width')")

    width = spec.get("width")
    if not _is_real_int(width) or width <= 0:
        raise ConfigError(f"Platform {name!r}: width must be positive int, got {width!r}")

    height = spec.get("height")
    if mode == "fixed":
        if not _is_real_int(height) or height <= 0:
            raise ConfigError(f"Platform {name!r}: height must be positive int for mode='fixed', got {height!r}")
    else:
        if height is not None and (not _is_real_int(height) or height <= 0):
            raise ConfigError(f"Platform {name!r}: height must be null or positive int, got {height!r}")
        height = None

    fmt_raw = spec.get("format", "JPEG")
    if not isinstance(fmt_raw, str):
        raise ConfigError(f"Platform {name!r}: format must be string, got {fmt_raw!r}")
    fmt = fmt_raw.upper()
    if fmt == "JPG":
        fmt = "JPEG"
    if fmt not in SUPPORTED_FORMATS:
        raise ConfigError(
            f"Platform {name!r}: unsupported format {fmt_raw!r} (expected one of {sorted(SUPPORTED_FORMATS)})"
        )

    ext_raw = spec.get("ext")
    if ext_raw is None:
        ext = _FORMAT_DEFAULT_EXT[fmt]
    else:
        if not isinstance(ext_raw, str) or not ext_raw.strip():
            raise ConfigError(f"Platform {name!r}: ext must be non-empty string, got {ext_raw!r}")
        ext = ext_raw.strip().lower()
        if not ext.startswith("."):
            ext = "." + ext
        if not re.match(r"^\.[a-z0-9]{2,5}$", ext):
            raise ConfigError(f"Platform {name!r}: invalid ext {ext_raw!r}")

    max_kb = spec.get("max_kb")
    if not _is_real_number(max_kb) or float(max_kb) <= 0:
        raise ConfigError(f"Platform {name!r}: max_kb must be positive number, got {max_kb!r}")

    safe_margin_pct = spec.get("safe_margin_pct", 0.0)
    if not _is_real_number(safe_margin_pct) or not (0.0 <= float(safe_margin_pct) < 45.0):
        raise ConfigError(f"Platform {name!r}: safe_margin_pct must be in [0, 45), got {safe_margin_pct!r}")

    require_white_bg = spec.get("require_white_bg", False)
    if not isinstance(require_white_bg, bool):
        raise ConfigError(f"Platform {name!r}: require_white_bg must be boolean, got {require_white_bg!r}")

    white_bg_min_rgb = spec.get("white_bg_min_rgb", 250.0)
    if not _is_real_number(white_bg_min_rgb) or not (0.0 <= float(white_bg_min_rgb) <= 255.0):
        raise ConfigError(f"Platform {name!r}: white_bg_min_rgb must be in [0, 255], got {white_bg_min_rgb!r}")

    label = str(spec.get("label") or name)
    return {
        "name": name,
        "label": label,
        "mode": mode,
        "width": int(width),
        "height": int(height) if height is not None else None,
        "format": fmt,
        "ext": ext,
        "max_kb": float(max_kb),
        "safe_margin_pct": float(safe_margin_pct),
        "require_white_bg": require_white_bg,
        "white_bg_min_rgb": float(white_bg_min_rgb),
    }


def load_platform_specs(
    specs_file: Path | str | None = None,
    selected_platforms: Sequence[str] | str | None = None,
) -> dict[str, dict[str, Any]]:
    """Load built-in platform specs with optional JSON overrides and platform selection."""
    merged: dict[str, dict[str, Any]] = copy.deepcopy(BUILTIN_PLATFORM_SPECS)

    if specs_file is not None:
        sp = Path(specs_file)
        if not sp.is_file():
            raise ConfigError(f"Specs JSON file not found: {sp}")
        try:
            raw_obj = json.loads(sp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Failed to parse specs JSON {sp}: {exc}") from exc
        if not isinstance(raw_obj, dict):
            raise ConfigError(f"Specs JSON top level must be an object: {sp}")

        overrides = raw_obj.get("platforms") if "platforms" in raw_obj and len(raw_obj) == 1 else raw_obj
        if not isinstance(overrides, dict):
            raise ConfigError(f"'platforms' field in specs JSON must be an object: {sp}")

        for pname, pval in overrides.items():
            if not isinstance(pname, str) or not _PLATFORM_NAME_RE.match(pname):
                raise ConfigError(
                    f"Invalid platform name {pname!r}: only [A-Za-z0-9_-] characters are allowed"
                )
            if not isinstance(pval, dict):
                raise ConfigError(f"Override for platform {pname!r} must be a JSON object")
            if pname in merged:
                updated = copy.deepcopy(merged[pname])
                updated.update(pval)
                if "format" in pval and "ext" not in pval and isinstance(pval["format"], str):
                    fmt_norm = pval["format"].upper()
                    if fmt_norm == "JPG":
                        fmt_norm = "JPEG"
                    if fmt_norm in _FORMAT_DEFAULT_EXT:
                        updated["ext"] = _FORMAT_DEFAULT_EXT[fmt_norm]
                merged[pname] = updated
            else:
                merged[pname] = copy.deepcopy(pval)

    validated_all = {pname: _validate_platform_spec(pname, pcfg) for pname, pcfg in merged.items()}

    if selected_platforms is None:
        names = list(DEFAULT_PLATFORMS)
    elif isinstance(selected_platforms, str):
        names = [s.strip() for s in selected_platforms.split(",") if s.strip()]
    else:
        names = [str(s).strip() for s in selected_platforms if str(s).strip()]

    if not names:
        raise ConfigError("At least one platform must be selected")

    selected: dict[str, dict[str, Any]] = {}
    for pname in names:
        if pname not in validated_all:
            raise ConfigError(
                f"Unknown platform {pname!r}; available: {', '.join(validated_all.keys())}"
            )
        selected[pname] = validated_all[pname]
    return selected


def _smooth_rows_1d(arr: np.ndarray, radius: int = 4) -> np.ndarray:
    if radius <= 0 or arr.shape[0] <= 2:
        return arr
    pad = np.pad(arr, ((radius, radius), (0, 0)), mode="edge")
    csum = np.cumsum(pad, axis=0, dtype=np.float64)
    win = 2 * radius + 1
    out = np.empty_like(arr, dtype=np.float32)
    out[0] = (csum[win - 1] / win).astype(np.float32)
    out[1:] = ((csum[win:] - csum[:-win]) / win).astype(np.float32)
    return out


def _denoise_binary_3x3(mask: np.ndarray) -> np.ndarray:
    """Pure NumPy 3x3 majority filter (keep pixels with >= 5 active neighbors)."""
    padded = np.pad(mask.astype(np.uint8), 1, mode="constant", constant_values=0)
    H, W = mask.shape
    count = (
        padded[0:H, 0:W]
        + padded[0:H, 1 : W + 1]
        + padded[0:H, 2 : W + 2]
        + padded[1 : H + 1, 0:W]
        + padded[1 : H + 1, 1 : W + 1]
        + padded[1 : H + 1, 2 : W + 2]
        + padded[2 : H + 2, 0:W]
        + padded[2 : H + 2, 1 : W + 1]
        + padded[2 : H + 2, 2 : W + 2]
    )
    return count >= 5


def estimate_foreground_bbox(
    rgb_u8: np.ndarray,
    alpha: np.ndarray | None = None,
) -> tuple[tuple[int, int, int, int], str]:
    """Estimate foreground bounding box (x0, y0, x1, y1) using mask or border sampling."""
    arr = np.asarray(rgb_u8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ConfigError(f"Expected HxWx3 RGB array, got shape {arr.shape}")
    H, W = arr.shape[:2]

    if alpha is not None:
        a = np.asarray(alpha, dtype=np.float32)
        if a.shape != (H, W):
            raise ConfigError(f"Alpha shape {a.shape} does not match image shape {(H, W)}")
        fg = a >= 0.50
        if int(fg.sum()) < 16:
            fg = a > 0.05
        if fg.any():
            ys, xs = np.where(fg)
            return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1), "alpha_mask"
        return (0, 0, W, H), "fallback_full"

    rgb_f = arr.astype(np.float32)
    cs = min(max(8, min(48, min(H, W) // 25)), H, W)
    corners = np.concatenate(
        [
            rgb_f[:cs, :cs].reshape(-1, 3),
            rgb_f[:cs, W - cs :].reshape(-1, 3),
            rgb_f[H - cs :, :cs].reshape(-1, 3),
            rgb_f[H - cs :, W - cs :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_median = np.median(corners, axis=0)
    corner_p90 = float(np.percentile(np.linalg.norm(corners - bg_median, axis=1), 90))
    thr = float(np.clip(corner_p90 * 2.2 + 10.0, 14.0, 55.0))
    d_global = np.linalg.norm(rgb_f - bg_median, axis=2)

    strip = min(max(2, min(16, cs // 2)), W)
    left_med = np.median(rgb_f[:, :strip, :], axis=(0, 1))
    right_med = np.median(rgb_f[:, W - strip :, :], axis=(0, 1))
    if float(np.linalg.norm(left_med - right_med)) < 18.0:
        lr_strip = np.concatenate([rgb_f[:, :strip, :], rgb_f[:, W - strip :, :]], axis=1)
        row_bg = _smooth_rows_1d(np.median(lr_strip, axis=1), radius=max(2, min(6, H // 64)))
        d_row = np.linalg.norm(rgb_f - row_bg[:, None, :], axis=2)
        dist = np.minimum(d_global, d_row)
    else:
        dist = d_global

    fg = dist > thr
    if H >= 3 and W >= 3:
        fg = _denoise_binary_3x3(fg)

    fg_ratio = float(fg.mean())
    if 0.0 < fg_ratio < 0.96:
        ys, xs = np.where(fg)
        return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1), "auto_border"
    return (0, 0, W, H), "fallback_full"


def _sample_edge_profile(
    arr: np.ndarray,
    alpha_arr: np.ndarray | None,
    *,
    side: str,
    strip: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    H, W = arr.shape[:2]
    s = max(1, min(strip, W if side in ("left", "right") else H))
    if side == "left":
        patch, a_patch, axis_len, line_axis = arr[:, :s, :], (alpha_arr[:, :s] if alpha_arr is not None else None), H, 1
    elif side == "right":
        patch, a_patch, axis_len, line_axis = arr[:, W - s :, :], (alpha_arr[:, W - s :] if alpha_arr is not None else None), H, 1
    elif side == "top":
        patch, a_patch, axis_len, line_axis = arr[:s, :, :], (alpha_arr[:s, :] if alpha_arr is not None else None), W, 0
    else:
        patch, a_patch, axis_len, line_axis = arr[H - s :, :, :], (alpha_arr[H - s :, :] if alpha_arr is not None else None), W, 0

    flat = patch.reshape(-1, 3)
    if a_patch is not None:
        bg_flat = a_patch.reshape(-1) < 0.15
        valid_flat = flat[bg_flat] if int(bg_flat.sum()) >= max(8, flat.shape[0] // 10) else flat
    else:
        valid_flat = flat

    global_med = np.median(valid_flat, axis=0).astype(np.float32)
    global_std = float(np.std(valid_flat, axis=0).max())

    if a_patch is not None:
        profile = np.empty((axis_len, 3), dtype=np.float32)
        bg_mask = a_patch < 0.15
        for i in range(axis_len):
            sl = patch[i] if line_axis == 1 else patch[:, i]
            bm = bg_mask[i] if line_axis == 1 else bg_mask[:, i]
            profile[i] = np.median(sl[bm], axis=0) if bm.any() else global_med
    else:
        profile = np.median(patch, axis=line_axis).astype(np.float32)
    profile = _smooth_rows_1d(profile, radius=max(2, min(8, axis_len // 40)))
    return global_med, profile, global_std


def _extend_background_canvas(
    scaled_rgb: np.ndarray,
    scaled_alpha: np.ndarray | None,
    *,
    out_w: int,
    out_h: int,
    paste_x: int,
    paste_y: int,
) -> np.ndarray:
    sh, sw = scaled_rgb.shape[:2]
    dst_x0, dst_y0 = max(0, paste_x), max(0, paste_y)
    dst_x1, dst_y1 = min(out_w, paste_x + sw), min(out_h, paste_y + sh)
    src_x0, src_y0 = dst_x0 - paste_x, dst_y0 - paste_y
    src_x1, src_y1 = src_x0 + (dst_x1 - dst_x0), src_y0 + (dst_y1 - dst_y0)

    valid_rgb = scaled_rgb[src_y0:src_y1, src_x0:src_x1].astype(np.float32)
    valid_a = scaled_alpha[src_y0:src_y1, src_x0:src_x1] if scaled_alpha is not None else None
    vh, vw = valid_rgb.shape[:2]

    if dst_x0 == 0 and dst_y0 == 0 and dst_x1 == out_w and dst_y1 == out_h:
        return np.clip(np.rint(valid_rgb), 0, 255).astype(np.uint8)

    strip = max(4, min(24, min(vw, vh) // 25))
    ext_left, ext_right = dst_x0 > 0, dst_x1 < out_w
    ext_top, ext_bottom = dst_y0 > 0, dst_y1 < out_h

    edge_profiles: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    if ext_left:
        edge_profiles["left"] = _sample_edge_profile(valid_rgb, valid_a, side="left", strip=strip)
    if ext_right:
        edge_profiles["right"] = _sample_edge_profile(valid_rgb, valid_a, side="right", strip=strip)
    if ext_top:
        edge_profiles["top"] = _sample_edge_profile(valid_rgb, valid_a, side="top", strip=strip)
    if ext_bottom:
        edge_profiles["bottom"] = _sample_edge_profile(valid_rgb, valid_a, side="bottom", strip=strip)

    med_stack = np.stack([p[0] for p in edge_profiles.values()], axis=0)
    if all(p[2] < 6.0 for p in edge_profiles.values()):
        canvas = np.empty((out_h, out_w, 3), dtype=np.float32)
        canvas[:, :, :] = np.median(med_stack, axis=0)
        if len(edge_profiles) > 1 and float(np.std(med_stack, axis=0).max()) >= 1.0:
            if ext_left:
                canvas[dst_y0:dst_y1, :dst_x0] = edge_profiles["left"][0]
            if ext_right:
                canvas[dst_y0:dst_y1, dst_x1:] = edge_profiles["right"][0]
            if ext_top:
                canvas[:dst_y0, :] = edge_profiles["top"][0]
            if ext_bottom:
                canvas[dst_y1:, :] = edge_profiles["bottom"][0]
        canvas[dst_y0:dst_y1, dst_x0:dst_x1] = valid_rgb
        return np.clip(np.rint(canvas), 0, 255).astype(np.uint8)

    canvas = np.empty((out_h, out_w, 3), dtype=np.float32)
    canvas[:, :, :] = np.median(med_stack, axis=0)
    canvas[dst_y0:dst_y1, dst_x0:dst_x1] = valid_rgb
    if ext_left:
        canvas[dst_y0:dst_y1, :dst_x0] = edge_profiles["left"][1][:, None, :]
    if ext_right:
        canvas[dst_y0:dst_y1, dst_x1:] = edge_profiles["right"][1][:, None, :]
    if ext_top:
        col_prof = np.median(canvas[dst_y0 : min(dst_y1, dst_y0 + strip), :, :], axis=0).astype(np.float32)
        canvas[:dst_y0, :] = _smooth_rows_1d(col_prof, radius=max(2, min(8, out_w // 40)))[None, :, :]
    if ext_bottom:
        col_prof = np.median(canvas[max(dst_y0, dst_y1 - strip) : dst_y1, :, :], axis=0).astype(np.float32)
        canvas[dst_y1:, :] = _smooth_rows_1d(col_prof, radius=max(2, min(8, out_w // 40)))[None, :, :]

    bg_u8 = np.clip(np.rint(canvas), 0, 255).astype(np.uint8)
    bg_blur = np.array(Image.fromarray(bg_u8, mode="RGB").filter(ImageFilter.GaussianBlur(radius=6)), dtype=np.float32)

    feather_px = 6
    blend_mask = np.ones((vh, vw), dtype=np.float32)
    if ext_left:
        fl = min(feather_px, vw)
        blend_mask[:, :fl] = np.minimum(blend_mask[:, :fl], np.linspace(0.0, 1.0, fl, endpoint=False, dtype=np.float32)[None, :])
    if ext_right:
        fr = min(feather_px, vw)
        blend_mask[:, vw - fr :] = np.minimum(blend_mask[:, vw - fr :], np.linspace(1.0, 0.0, fr, endpoint=False, dtype=np.float32)[None, :])
    if ext_top:
        ft = min(feather_px, vh)
        blend_mask[:ft, :] = np.minimum(blend_mask[:ft, :], np.linspace(0.0, 1.0, ft, endpoint=False, dtype=np.float32)[:, None])
    if ext_bottom:
        fb = min(feather_px, vh)
        blend_mask[vh - fb :, :] = np.minimum(blend_mask[vh - fb :, :], np.linspace(1.0, 0.0, fb, endpoint=False, dtype=np.float32)[:, None])

    if valid_a is not None:
        blend_mask = np.maximum(blend_mask, np.clip((valid_a - 0.05) / 0.25, 0.0, 1.0))

    m3 = blend_mask[..., None]
    out = bg_blur
    out[dst_y0:dst_y1, dst_x0:dst_x1] = valid_rgb * m3 + bg_blur[dst_y0:dst_y1, dst_x0:dst_x1] * (1.0 - m3)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _composite_on_white(rgb_u8: np.ndarray, alpha: np.ndarray, *, tighten: bool = False) -> np.ndarray:
    a = np.clip(alpha.astype(np.float32), 0.0, 1.0)
    if tighten:
        a = np.clip((a - 0.08) / 0.88, 0.0, 1.0)
    a3 = a[..., None]
    return np.clip(np.rint(rgb_u8.astype(np.float32) * a3 + 255.0 * (1.0 - a3)), 0, 255).astype(np.uint8)


def _has_transparent_corners(alpha: np.ndarray) -> bool:
    H, W = alpha.shape[:2]
    cs = min(max(4, min(16, min(H, W) // 25)), H, W)
    corners = np.concatenate(
        [
            alpha[:cs, :cs].ravel(),
            alpha[:cs, W - cs :].ravel(),
            alpha[H - cs :, :cs].ravel(),
            alpha[H - cs :, W - cs :].ravel(),
        ]
    )
    return float(corners.mean()) < 0.98


def adapt_image_to_spec(
    src_image: Image.Image,
    spec: dict[str, Any],
    *,
    alpha: np.ndarray | None = None,
    layout_mode: str = "smart",
    white_bg_from_mask: bool = False,
) -> dict[str, Any]:
    """Adapt source image to target platform spec with zero stretching and subject protection."""
    if layout_mode not in ("smart", "direct"):
        raise ConfigError(f"Unsupported layout_mode: {layout_mode!r} (expected 'smart' or 'direct')")

    embedded_alpha: np.ndarray | None = None
    if "A" in src_image.mode:
        rgba = np.array(src_image.convert("RGBA"), dtype=np.uint8)
        rgb_u8 = rgba[..., :3]
        ea = rgba[..., 3].astype(np.float32) / 255.0
        if _has_transparent_corners(ea):
            embedded_alpha = ea
    else:
        rgb_u8 = np.array(src_image.convert("RGB"), dtype=np.uint8)

    eff_alpha = alpha.astype(np.float32) if alpha is not None else embedded_alpha
    if eff_alpha is not None and eff_alpha.shape != rgb_u8.shape[:2]:
        raise ConfigError(f"Alpha shape {eff_alpha.shape} does not match image shape {rgb_u8.shape[:2]}")

    src_h, src_w = rgb_u8.shape[:2]
    bbox_src, bbox_source = estimate_foreground_bbox(rgb_u8, eff_alpha)
    fx0, fy0, fx1, fy1 = bbox_src
    fw, fh = max(1, fx1 - fx0), max(1, fy1 - fy0)

    if white_bg_from_mask and spec.get("require_white_bg") and eff_alpha is not None:
        rgb_work = _composite_on_white(rgb_u8, eff_alpha, tighten=True)
    elif embedded_alpha is not None:
        rgb_work = _composite_on_white(rgb_u8, embedded_alpha, tighten=False)
    else:
        rgb_work = rgb_u8

    white_bg_used = bool(
        (white_bg_from_mask and spec.get("require_white_bg") and eff_alpha is not None)
        or embedded_alpha is not None
    )

    mode = spec["mode"]
    target_w = int(spec["width"])
    if mode == "fixed_width":
        scale = float(target_w) / float(src_w)
        target_h = max(1, int(round(src_h * scale)))
        out_im = Image.fromarray(rgb_work, mode="RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)
        sx, sy = float(target_w) / float(src_w), float(target_h) / float(src_h)
        subj_out = [int(round(fx0 * sx)), int(round(fy0 * sy)), int(round(fx1 * sx)), int(round(fy1 * sy))]
        return {
            "image": out_im,
            "src_wh": [src_w, src_h],
            "canvas_wh": [target_w, target_h],
            "subject_bbox_src": list(bbox_src),
            "subject_bbox_source": bbox_source,
            "subject_bbox_out": subj_out,
            "scale_x": round(sx, 6),
            "scale_y": round(sy, 6),
            "aspect_ratio_distortion": round(abs(sx / sy - 1.0), 6),
            "subject_clipped": False,
            "layout_mode": layout_mode,
            "white_bg_composited": white_bg_used,
        }

    out_w, out_h = target_w, int(spec["height"])
    if layout_mode == "direct":
        s = max(float(out_w) / float(src_w), float(out_h) / float(src_h))
        scaled_w, scaled_h = max(out_w, int(round(src_w * s))), max(out_h, int(round(src_h * s)))
        scaled_im = Image.fromarray(rgb_work, mode="RGB").resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)
        sx, sy = float(scaled_w) / float(src_w), float(scaled_h) / float(src_h)
        crop_x, crop_y = (scaled_w - out_w) // 2, (scaled_h - out_h) // 2
        out_im = scaled_im.crop((crop_x, crop_y, crop_x + out_w, crop_y + out_h))
        raw_x0, raw_y0 = int(round(fx0 * sx)) - crop_x, int(round(fy0 * sy)) - crop_y
        raw_x1, raw_y1 = int(round(fx1 * sx)) - crop_x, int(round(fy1 * sy)) - crop_y
        clipped = raw_x0 < 0 or raw_y0 < 0 or raw_x1 > out_w or raw_y1 > out_h
        return {
            "image": out_im,
            "src_wh": [src_w, src_h],
            "canvas_wh": [out_w, out_h],
            "subject_bbox_src": list(bbox_src),
            "subject_bbox_source": bbox_source,
            "subject_bbox_out": [raw_x0, raw_y0, raw_x1, raw_y1],
            "scale_x": round(sx, 6),
            "scale_y": round(sy, 6),
            "aspect_ratio_distortion": round(abs(sx / sy - 1.0), 6),
            "subject_clipped": bool(clipped),
            "layout_mode": layout_mode,
            "white_bg_composited": white_bg_used,
        }

    target_margin_pct = float(spec.get("safe_margin_pct", 0.0)) + 1.0
    m_x = int(math.ceil(out_w * target_margin_pct / 100.0))
    m_y = int(math.ceil(out_h * target_margin_pct / 100.0))
    safe_w, safe_h = max(1, out_w - 2 * m_x), max(1, out_h - 2 * m_y)

    s = min(float(safe_w) / float(fw), float(safe_h) / float(fh))
    scaled_w, scaled_h = max(1, int(round(src_w * s))), max(1, int(round(src_h * s)))
    sx, sy = float(scaled_w) / float(src_w), float(scaled_h) / float(src_h)

    scaled_rgb = np.array(
        Image.fromarray(rgb_work, mode="RGB").resize((scaled_w, scaled_h), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )
    scaled_alpha: np.ndarray | None = None
    if eff_alpha is not None:
        a_u8 = np.clip(np.rint(eff_alpha * 255.0), 0, 255).astype(np.uint8)
        scaled_alpha = np.array(Image.fromarray(a_u8, mode="L").resize((scaled_w, scaled_h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

    paste_x = int(round(out_w / 2.0 - ((fx0 + fx1) / 2.0) * sx))
    paste_y = int(round(out_h / 2.0 - ((fy0 + fy1) / 2.0) * sy))
    raw_x0, raw_y0 = int(round(fx0 * sx)) + paste_x, int(round(fy0 * sy)) + paste_y
    raw_x1, raw_y1 = int(round(fx1 * sx)) + paste_x, int(round(fy1 * sy)) + paste_y
    clipped = raw_x0 < 0 or raw_y0 < 0 or raw_x1 > out_w or raw_y1 > out_h

    canvas_u8 = _extend_background_canvas(
        scaled_rgb, scaled_alpha, out_w=out_w, out_h=out_h, paste_x=paste_x, paste_y=paste_y
    )
    return {
        "image": Image.fromarray(canvas_u8, mode="RGB"),
        "src_wh": [src_w, src_h],
        "canvas_wh": [out_w, out_h],
        "subject_bbox_src": list(bbox_src),
        "subject_bbox_source": bbox_source,
        "subject_bbox_out": [raw_x0, raw_y0, raw_x1, raw_y1],
        "scale_x": round(sx, 6),
        "scale_y": round(sy, 6),
        "aspect_ratio_distortion": round(abs(sx / sy - 1.0), 6),
        "subject_clipped": bool(clipped),
        "layout_mode": layout_mode,
        "white_bg_composited": white_bg_used,
    }


def apply_ai_compliance_badge(im: Image.Image, text: str = "AI-Assisted") -> Image.Image:
    """Draw a restrained translucent badge inset from corners (safe from 20x20 corner QC)."""
    base = im.convert("RGBA")
    W, H = base.size
    font_size = max(12, min(22, int(round(min(W, H) * 0.020))))
    font = load_font(font_size)

    tmp_draw = ImageDraw.Draw(base)
    tb = tmp_draw.textbbox((0, 0), text, font=font)
    tw, th = max(1, tb[2] - tb[0]), max(1, tb[3] - tb[1])

    pad_x, pad_y = max(7, font_size // 2), max(4, font_size // 3)
    pill_w, pill_h = tw + pad_x * 2, th + pad_y * 2
    inset = max(24, int(round(min(W, H) * 0.025)))
    x1, y1 = max(pill_w, W - inset), max(pill_h, H - inset)
    x0, y0 = max(0, x1 - pill_w), max(0, y1 - pill_h)

    region = np.array(base.convert("RGB").crop((x0, y0, x1, y1)), dtype=np.float32)
    lum = float((0.299 * region[..., 0] + 0.587 * region[..., 1] + 0.114 * region[..., 2]).mean())
    if lum >= 145.0:
        fill_rgba, border_rgba, text_rgba = (24, 30, 42, 138), (255, 255, 255, 95), (245, 248, 252, 232)
    else:
        fill_rgba, border_rgba, text_rgba = (242, 246, 252, 152), (15, 23, 42, 85), (15, 23, 42, 235)

    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rounded_rectangle((x0, y0, x1, y1), radius=max(4, min(8, pill_h // 3)), fill=fill_rgba, outline=border_rgba, width=1)
    draw.text((x0 + pad_x - tb[0], y0 + pad_y - tb[1]), text, font=font, fill=text_rgba)
    return Image.alpha_composite(base, overlay).convert("RGB")


def build_aigc_metadata(produce_id: str, propagate_id: str, badge_text: str = "AI-Assisted") -> dict[str, Any]:
    """Build structured implicit AIGC metadata payload."""
    ts = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    return {
        "AIGC": {
            "Label": "1",
            "ContentProducer": "PhotoSpecKit",
            "ProduceID": str(produce_id),
            "ReservedCode1": str(badge_text),
            "ContentPropagator": "PhotoSpecKit",
            "PropagateID": str(propagate_id),
            "ReservedCode2": "GB45438-2025",
            "Timestamp": ts,
        }
    }


def serialize_aigc_metadata(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=True, separators=(",", ":"))


def build_exif_bytes(im: Image.Image, aigc_json_str: str) -> bytes:
    exif = im.getexif()
    exif[int(ExifBase.ImageDescription)] = aigc_json_str
    exif[int(ExifBase.Software)] = f"PhotoSpecKit v{__version__}"
    return exif.tobytes()


def build_pnginfo(aigc_json_str: str) -> PngImagePlugin.PngInfo:
    info = PngImagePlugin.PngInfo()
    info.add_text("AIGC", aigc_json_str)
    return info


def read_ai_compliance_metadata(image_path: Path | str) -> dict[str, Any] | None:
    """Read and parse implicit AIGC metadata from JPEG, WebP, or PNG."""
    p = Path(image_path)
    if not p.is_file():
        return None
    raw_str: str | None = None
    with Image.open(p) as im:
        fmt = (im.format or "").upper()
        if fmt == "PNG":
            val = im.info.get("AIGC")
            if isinstance(val, str):
                raw_str = val
        else:
            exif = im.getexif()
            val = exif.get(int(ExifBase.ImageDescription))
            if isinstance(val, bytes):
                raw_str = val.decode("utf-8", errors="ignore")
            elif isinstance(val, str):
                raw_str = val
    if not raw_str:
        return None
    try:
        parsed = json.loads(raw_str)
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, dict) and isinstance(parsed.get("AIGC"), dict):
        return parsed
    return None


def _encode_image_once(
    im: Image.Image,
    fmt: str,
    *,
    quality: int | None = None,
    subsampling: int | None = None,
    exif_bytes: bytes | None = None,
    pnginfo: PngImagePlugin.PngInfo | None = None,
) -> bytes:
    buf = io.BytesIO()
    rgb_im = im.convert("RGB")
    if fmt == "PNG":
        save_kw: dict[str, Any] = {"format": "PNG", "optimize": True}
        if pnginfo is not None:
            save_kw["pnginfo"] = pnginfo
        rgb_im.save(buf, **save_kw)
    elif fmt == "JPEG":
        save_kw = {
            "format": "JPEG",
            "quality": int(quality if quality is not None else 95),
            "optimize": True,
            "subsampling": int(subsampling if subsampling is not None else 0),
        }
        if exif_bytes is not None:
            save_kw["exif"] = exif_bytes
        old_maxblock = ImageFile.MAXBLOCK
        ImageFile.MAXBLOCK = max(old_maxblock, rgb_im.width * rgb_im.height * 4)
        try:
            rgb_im.save(buf, **save_kw)
        finally:
            ImageFile.MAXBLOCK = old_maxblock
    elif fmt == "WEBP":
        save_kw = {"format": "WEBP", "quality": int(quality if quality is not None else 95), "method": 4}
        if exif_bytes is not None:
            save_kw["exif"] = exif_bytes
        rgb_im.save(buf, **save_kw)
    else:
        raise ConfigError(f"Unsupported output format: {fmt!r}")
    return buf.getvalue()


def encode_with_binary_search(
    im: Image.Image,
    fmt: str,
    max_kb: float,
    *,
    q_min: int = 60,
    q_max: int = 95,
    subsampling: int = 0,
    exif_bytes: bytes | None = None,
    pnginfo: PngImagePlugin.PngInfo | None = None,
) -> tuple[bytes, int | None, int | None, int, str | None]:
    """Binary-search highest quality in [q_min, q_max] fitting strictly within max_kb."""
    fmt_u = "JPEG" if fmt.upper() == "JPG" else fmt.upper()
    max_bytes = int(math.floor(float(max_kb) * 1024.0))

    if fmt_u == "PNG":
        data = _encode_image_once(im, "PNG", pnginfo=pnginfo)
        warn = f"PNG size {len(data) / 1024.0:.1f} KB exceeds limit {max_kb:.0f} KB" if len(data) > max_bytes else None
        return data, None, None, 1, warn

    eff_sub: int | None = int(subsampling) if fmt_u == "JPEG" else None
    steps = 0

    def _try(q: int, sub: int | None) -> bytes:
        nonlocal steps
        steps += 1
        return _encode_image_once(im, fmt_u, quality=q, subsampling=sub, exif_bytes=exif_bytes)

    best_data = _try(q_max, eff_sub)
    if len(best_data) <= max_bytes:
        return best_data, q_max, eff_sub, steps, None

    min_data = _try(q_min, eff_sub)
    if len(min_data) > max_bytes:
        if fmt_u == "JPEG" and eff_sub == 0:
            eff_sub = 2
            min_data_420 = _try(q_min, eff_sub)
            if len(min_data_420) > max_bytes:
                smallest = min_data_420 if len(min_data_420) <= len(min_data) else min_data
                smallest_sub = 2 if len(min_data_420) <= len(min_data) else 0
                warn = f"Even at q={q_min} (4:2:0), file size {len(smallest) / 1024.0:.1f} KB exceeds limit {max_kb:.0f} KB"
                return smallest, q_min, smallest_sub, steps, warn
            max_data_420 = _try(q_max, eff_sub)
            if len(max_data_420) <= max_bytes:
                return max_data_420, q_max, eff_sub, steps, None
            min_data = min_data_420
        else:
            warn = f"Even at q={q_min}, file size {len(min_data) / 1024.0:.1f} KB exceeds limit {max_kb:.0f} KB"
            return min_data, q_min, eff_sub, steps, warn

    best_q, best_data = q_min, min_data
    lo, hi = q_min + 1, q_max - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = _try(mid, eff_sub)
        if len(cand) <= max_bytes:
            best_q, best_data, lo = mid, cand, mid + 1
        else:
            hi = mid - 1
    return best_data, best_q, eff_sub, steps, None


def check_dimensions(
    actual_wh: tuple[int, int],
    spec: dict[str, Any],
    src_wh: tuple[int, int],
    aspect_ratio_distortion: float,
) -> dict[str, Any]:
    aw, ah = int(actual_wh[0]), int(actual_wh[1])
    if spec["mode"] == "fixed":
        exp_w, exp_h = int(spec["width"]), int(spec["height"])
    else:
        exp_w = int(spec["width"])
        exp_h = max(1, int(round(src_wh[1] * (float(exp_w) / float(src_wh[0])))))
    exact = aw == exp_w and ah == exp_h
    no_stretch = float(aspect_ratio_distortion) < 0.015
    reasons = []
    if not exact:
        reasons.append(f"Size mismatch: actual {aw}x{ah}, expected {exp_w}x{exp_h}")
    if not no_stretch:
        reasons.append(f"Aspect distortion: {aspect_ratio_distortion * 100:.2f}%")
    return {
        "passed": exact and no_stretch,
        "actual_wh": [aw, ah],
        "expected_wh": [exp_w, exp_h],
        "aspect_ratio_distortion": round(float(aspect_ratio_distortion), 6),
        "reason": "; ".join(reasons) if reasons else "Exact dimensions, zero stretch",
    }


def check_file_size(actual_bytes: int, max_kb: float) -> dict[str, Any]:
    max_bytes = int(math.floor(float(max_kb) * 1024.0))
    actual_kb = round(actual_bytes / 1024.0, 2)
    passed = actual_bytes <= max_bytes
    return {
        "passed": passed,
        "actual_bytes": int(actual_bytes),
        "actual_kb": actual_kb,
        "max_kb": float(max_kb),
        "usage_pct": round(min(999.0, actual_kb / float(max_kb) * 100.0), 1) if max_kb > 0 else 0.0,
        "reason": f"{actual_kb:.2f} KB / {max_kb:.0f} KB" if passed else f"Exceeds limit: {actual_kb:.2f} KB > {max_kb:.0f} KB",
    }


def check_safe_margin(
    subject_bbox: Sequence[int],
    canvas_wh: tuple[int, int],
    safe_margin_pct: float,
    *,
    subject_clipped: bool = False,
) -> dict[str, Any]:
    W, H = int(canvas_wh[0]), int(canvas_wh[1])
    x0, y0, x1, y1 = [int(v) for v in subject_bbox]
    margins = {
        "left": round(x0 / float(W) * 100.0, 2),
        "right": round((W - x1) / float(W) * 100.0, 2),
        "top": round(y0 / float(H) * 100.0, 2),
        "bottom": round((H - y1) / float(H) * 100.0, 2),
    }
    req = float(safe_margin_pct)
    violated = [side for side, pct in margins.items() if pct < req]
    passed = (not subject_clipped) and (len(violated) == 0)
    if passed:
        reason = f"Safe margin ok (min {min(margins.values()):.2f}% >= {req:.1f}%)"
    else:
        parts = []
        if subject_clipped:
            parts.append("Subject clipped")
        if violated:
            parts.append("Below margin: " + ", ".join(f"{s}={margins[s]:.2f}%" for s in violated))
        reason = "; ".join(parts)
    return {
        "passed": passed,
        "required_pct": req,
        "margins_pct": margins,
        "min_margin_pct": min(margins.values()),
        "subject_clipped": bool(subject_clipped),
        "violated_sides": violated,
        "reason": reason,
    }


def check_white_bg_corners(
    rgb_u8: np.ndarray,
    require_white_bg: bool,
    *,
    min_rgb: float = 250.0,
) -> dict[str, Any]:
    H, W = rgb_u8.shape[:2]
    cs = min(min(20, max(8, min(W, H) // 40)), W, H)
    patches = {
        "top_left": rgb_u8[:cs, :cs],
        "top_right": rgb_u8[:cs, W - cs :],
        "bottom_left": rgb_u8[H - cs :, :cs],
        "bottom_right": rgb_u8[H - cs :, W - cs :],
    }
    corner_means: dict[str, list[float]] = {}
    failing_corners: list[str] = []
    min_channel_mean = 255.0
    for cname, patch in patches.items():
        means = [round(float(patch[..., c].mean()), 2) for c in range(3)]
        corner_means[cname] = means
        cmin = min(means)
        if cmin < min_channel_mean:
            min_channel_mean = cmin
        if cmin < float(min_rgb):
            failing_corners.append(cname)

    if not require_white_bg:
        return {
            "passed": True,
            "skipped": True,
            "required": False,
            "min_rgb_threshold": float(min_rgb),
            "corner_patch_px": cs,
            "corner_means": corner_means,
            "min_channel_mean": round(min_channel_mean, 2),
            "failing_corners": failing_corners,
            "reason": "White background not required for this spec",
        }
    passed = len(failing_corners) == 0
    return {
        "passed": passed,
        "skipped": False,
        "required": True,
        "min_rgb_threshold": float(min_rgb),
        "corner_patch_px": cs,
        "corner_means": corner_means,
        "min_channel_mean": round(min_channel_mean, 2),
        "failing_corners": failing_corners,
        "reason": f"Pure white corners ok ({min_channel_mean:.2f} >= {min_rgb:.0f})"
        if passed
        else f"Impure white corners ({min_channel_mean:.2f} < {min_rgb:.0f}: {', '.join(failing_corners)})",
    }


def evaluate_compliance_qc(
    *,
    actual_rgb_u8: np.ndarray,
    actual_bytes: int,
    spec: dict[str, Any],
    src_wh: tuple[int, int],
    subject_bbox_out: Sequence[int],
    aspect_ratio_distortion: float,
    subject_clipped: bool = False,
) -> dict[str, Any]:
    H, W = actual_rgb_u8.shape[:2]
    dims = check_dimensions((W, H), spec, src_wh, aspect_ratio_distortion)
    fsize = check_file_size(actual_bytes, spec["max_kb"])
    margin = check_safe_margin(subject_bbox_out, (W, H), spec["safe_margin_pct"], subject_clipped=subject_clipped)
    white_bg = check_white_bg_corners(actual_rgb_u8, bool(spec["require_white_bg"]), min_rgb=float(spec.get("white_bg_min_rgb", 250.0)))
    return {
        "passed": dims["passed"] and fsize["passed"] and margin["passed"] and white_bg["passed"],
        "dimensions": dims,
        "file_size": fsize,
        "safe_margin": margin,
        "white_bg": white_bg,
    }


def _make_thumbnail_data_uri(im: Image.Image, max_side: int = 340) -> str:
    thumb = im.convert("RGB").copy()
    thumb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=82, optimize=True)
    return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def _render_delivery_report_html(manifest: dict[str, Any], thumbnails: dict[str, str]) -> str:
    """Render a zero-external-resource, self-contained slate-blue HTML acceptance report."""
    esc = html.escape
    summary = manifest["summary"]
    items: list[dict[str, Any]] = manifest["items"]
    platforms = manifest["platforms"]
    all_ok = bool(summary["all_passed"])
    status_pill = (
        '<span class="pill pill-ok">ALL PASS</span>'
        if all_ok
        else f'<span class="pill pill-err">ALERTS ({int(summary["failed_count"])})</span>'
    )
    ai_label = "Enabled (badge + metadata)" if manifest["ai_badge"] else "Disabled"
    platform_options = ['<option value="all">All Platforms</option>']
    for pname, pspec in platforms.items():
        platform_options.append(f'<option value="{esc(pname)}">{esc(pname)} - {esc(str(pspec.get("label", pname)))}</option>')

    cards_html: list[str] = []
    rows_html: list[str] = []
    for item in items:
        rel_path = str(item["rel_path"])
        pname = str(item["platform"])
        plabel = str(platforms.get(pname, {}).get("label", pname))
        qc = item["qc"]
        ok = bool(qc["passed"])
        data_state = "pass" if ok else "fail"
        w, h = item["actual_wh"]
        kb, max_kb = float(item["size_kb"]), float(item["max_kb"])
        usage = min(100.0, float(qc["file_size"]["usage_pct"]))
        q_txt = f"Q{item['quality']}" if item["quality"] is not None else "Lossless"
        sub_txt = "4:4:4" if item.get("subsampling") == 0 else ("4:2:0" if item.get("subsampling") == 2 else "-")
        sha_short = str(item["sha256"])[:16]

        def _badge(lbl: str, passed: bool, skipped: bool = False) -> str:
            if skipped:
                return f'<span class="qc-tag qc-skip">{esc(lbl)}: SKIP</span>'
            return f'<span class="qc-tag {"qc-ok" if passed else "qc-err"}">{"PASS" if passed else "FAIL"} {esc(lbl)}</span>'

        badges = "".join(
            [
                _badge("Size", qc["dimensions"]["passed"]),
                _badge("Weight", qc["file_size"]["passed"]),
                _badge("Margin", qc["safe_margin"]["passed"]),
                _badge("WhiteBG", qc["white_bg"]["passed"], bool(qc["white_bg"]["skipped"])),
            ]
        )
        warn_lines = ([str(item["compression_warning"])] if item.get("compression_warning") else []) + [
            str(qc[k]["reason"]) for k in ("dimensions", "file_size", "safe_margin", "white_bg") if not qc[k]["passed"]
        ]
        warn_html = f'<div class="warn-box">{esc(" | ".join(warn_lines))}</div>' if warn_lines else ""
        ai_txt = ("Verified" if item.get("ai_metadata_verified") else "Mismatch") if manifest["ai_badge"] else "Off"
        m = qc["safe_margin"]["margins_pct"]
        margin_txt = f"L {m['left']}% R {m['right']}% T {m['top']}% B {m['bottom']}%"

        cards_html.append(
            f"""
        <article class="card" data-platform="{esc(pname)}" data-status="{data_state}">
          <div class="card-head">
            <div><div class="platform-name">{esc(plabel)}</div><div class="file-sub">{esc(rel_path)}</div></div>
            <span class="pill {'pill-ok' if ok else 'pill-err'}">{'PASS' if ok else 'FAIL'}</span>
          </div>
          <div class="thumb-wrap"><img src="{thumbnails.get(rel_path, '')}" alt="{esc(rel_path)}" loading="lazy" /></div>
          <div class="meta-grid">
            <div><span class="k">Spec</span><span class="v">{w}x{h} {esc(item['format'])}</span></div>
            <div><span class="k">Quality</span><span class="v">{esc(q_txt)} / {esc(sub_txt)}</span></div>
            <div><span class="k">File Size</span><span class="v">{kb:.1f} / {max_kb:.0f} KB</span></div>
            <div><span class="k">AI Tag</span><span class="v">{esc(ai_txt)}</span></div>
          </div>
          <div class="bar-track"><div class="bar-fill {'bar-ok' if qc['file_size']['passed'] else 'bar-err'}" style="width:{usage:.1f}%"></div></div>
          <div class="badge-row">{badges}</div>
          <div class="detail-line">Margins: {esc(margin_txt)} | Min corner RGB: {qc['white_bg']['min_channel_mean']:.1f}</div>
          <div class="sha-line">SHA-256: <code>{esc(sha_short)}...</code> | bbox: {esc(str(item['bbox_source']))}</div>
          {warn_html}
        </article>"""
        )
        rows_html.append(
            f"""
          <tr data-platform="{esc(pname)}" data-status="{data_state}">
            <td>{esc(pname)}</td><td><code>{esc(rel_path)}</code></td><td>{w}x{h}</td>
            <td>{esc(item['format'])}</td><td>{kb:.1f} / {max_kb:.0f} KB</td><td>{esc(q_txt)}</td>
            <td>{'PASS' if qc['dimensions']['passed'] else 'FAIL'}</td>
            <td>{'PASS' if qc['file_size']['passed'] else 'FAIL'}</td>
            <td>{'PASS' if qc['safe_margin']['passed'] else 'FAIL'}</td>
            <td>{'SKIP' if qc['white_bg']['skipped'] else ('PASS' if qc['white_bg']['passed'] else 'FAIL')}</td>
            <td><span class="row-badge {'pill-ok' if ok else 'pill-err'}">{'PASS' if ok else 'FAIL'}</span></td>
          </tr>"""
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>PhotoSpecKit Delivery Acceptance Report</title>
<style>
  :root {{
    --bg: #0F172A; --bg2: #151923; --card: #1C2230; --border: #2F3A50;
    --text: #E8EEF7; --sub: #9BA7BE; --accent: #38BDF8;
    --ok: #34D399; --err: #F87171; --warn-bg: rgba(248, 113, 113, 0.14);
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 24px; background: linear-gradient(180deg, var(--bg) 0%, var(--bg2) 100%); color: var(--text); font-family: system-ui, -apple-system, "Segoe UI", sans-serif; line-height: 1.5; min-height: 100vh; }}
  .container {{ max-width: 1360px; margin: 0 auto; }}
  header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; padding-bottom: 18px; border-bottom: 1px solid var(--border); margin-bottom: 20px; }}
  h1 {{ margin: 0; font-size: 22px; }}
  .subtitle {{ color: var(--sub); font-size: 13px; margin-top: 4px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .kpi .label {{ font-size: 12px; color: var(--sub); }}
  .kpi .num {{ font-size: 24px; font-weight: 700; margin-top: 4px; }}
  .kpi .num.ok {{ color: var(--ok); }}
  .kpi .num.err {{ color: var(--err); }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 18px; padding: 10px 12px; background: var(--card); border: 1px solid var(--border); border-radius: 10px; }}
  .btn {{ background: transparent; color: var(--sub); border: 1px solid var(--border); border-radius: 6px; padding: 6px 12px; cursor: pointer; font-size: 13px; }}
  .btn.active, .btn:hover {{ color: var(--bg); background: var(--accent); border-color: var(--accent); font-weight: 600; }}
  select {{ margin-left: auto; background: var(--bg2); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; font-size: 13px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 16px; margin-bottom: 26px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px; display: flex; flex-direction: column; gap: 10px; }}
  .card[data-status="fail"] {{ border-color: rgba(248, 113, 113, 0.55); }}
  .card-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; }}
  .platform-name {{ font-weight: 700; font-size: 15px; }}
  .file-sub {{ font-size: 11px; color: var(--sub); word-break: break-all; }}
  .thumb-wrap {{ background: #0B1120; border: 1px solid var(--border); border-radius: 8px; height: 220px; display: flex; align-items: center; justify-content: center; overflow: hidden; padding: 8px; }}
  .thumb-wrap img {{ max-width: 100%; max-height: 100%; object-fit: contain; border-radius: 4px; }}
  .meta-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px 10px; font-size: 12px; }}
  .meta-grid .k {{ color: var(--sub); display: block; font-size: 11px; }}
  .meta-grid .v {{ color: var(--text); font-weight: 600; }}
  .bar-track {{ width: 100%; height: 6px; background: var(--bg2); border-radius: 999px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 999px; }}
  .bar-ok {{ background: var(--ok); }}
  .bar-err {{ background: var(--err); }}
  .badge-row {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .qc-tag {{ font-size: 11px; padding: 2px 7px; border-radius: 5px; border: 1px solid var(--border); }}
  .qc-ok {{ color: var(--ok); border-color: rgba(52, 211, 153, 0.4); background: rgba(52, 211, 153, 0.08); }}
  .qc-err {{ color: var(--err); border-color: rgba(248, 113, 113, 0.5); background: rgba(248, 113, 113, 0.12); }}
  .qc-skip {{ color: var(--sub); background: rgba(155, 167, 190, 0.08); }}
  .pill {{ font-size: 12px; font-weight: 700; padding: 4px 10px; border-radius: 999px; white-space: nowrap; }}
  .pill-ok {{ color: #052E1E; background: var(--ok); }}
  .pill-err {{ color: #3B0808; background: var(--err); }}
  .row-badge {{ font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 4px; }}
  .detail-line, .sha-line {{ font-size: 11px; color: var(--sub); word-break: break-all; }}
  code {{ font-family: ui-monospace, Menlo, Consolas, monospace; color: var(--accent); }}
  .warn-box {{ font-size: 11px; color: var(--err); background: var(--warn-bg); border: 1px solid rgba(248, 113, 113, 0.35); border-radius: 6px; padding: 6px 8px; }}
  .table-wrap {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
  th {{ color: var(--sub); font-weight: 600; background: rgba(15, 23, 42, 0.45); }}
  tr:last-child td {{ border-bottom: none; }}
  footer {{ margin-top: 18px; text-align: right; font-size: 11px; color: var(--sub); }}
  .hidden {{ display: none !important; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>PhotoSpecKit Delivery Acceptance Report</h1>
      <div class="subtitle">Generated: {esc(str(manifest['generated_at']))} | Version: {esc(__version__)} | AI Tag: {esc(ai_label)} | Offline self-contained</div>
    </div>
    {status_pill}
  </header>
  <section class="kpis">
    <div class="kpi"><div class="label">Sources</div><div class="num">{int(summary['source_count'])}</div></div>
    <div class="kpi"><div class="label">Platforms</div><div class="num">{int(summary['platform_count'])}</div></div>
    <div class="kpi"><div class="label">Exports</div><div class="num">{int(summary['total_items'])}</div></div>
    <div class="kpi"><div class="label">Passed</div><div class="num ok">{int(summary['passed_count'])}</div></div>
    <div class="kpi"><div class="label">Alerts</div><div class="num {'err' if summary['failed_count'] else ''}">{int(summary['failed_count'])}</div></div>
    <div class="kpi"><div class="label">Total Size</div><div class="num">{float(summary['total_kb']):.1f} KB</div></div>
  </section>
  <section class="controls">
    <button class="btn active" data-filter="all" type="button">All ({int(summary['total_items'])})</button>
    <button class="btn" data-filter="pass" type="button">Pass ({int(summary['passed_count'])})</button>
    <button class="btn" data-filter="fail" type="button">Fail ({int(summary['failed_count'])})</button>
    <select id="platformSelect" aria-label="Filter by platform">{"".join(platform_options)}</select>
  </section>
  <section class="grid" id="cardGrid">{"".join(cards_html)}</section>
  <section class="table-wrap">
    <table>
      <thead><tr><th>Platform</th><th>File</th><th>Size</th><th>Format</th><th>Weight</th><th>Quality</th><th>Dim QC</th><th>Size QC</th><th>Margin QC</th><th>WhiteBG</th><th>Result</th></tr></thead>
      <tbody id="summaryRows">{"".join(rows_html)}</tbody>
    </table>
  </section>
  <footer>Offline self-contained report rendered locally with Pillow / NumPy</footer>
</div>
<script>
(function() {{
  var sf = "all", pf = "all";
  var btns = document.querySelectorAll(".btn[data-filter]");
  var sel = document.getElementById("platformSelect");
  function apply() {{
    var els = document.querySelectorAll("#cardGrid .card, #summaryRows tr");
    for (var i = 0; i < els.length; i++) {{
      var el = els[i];
      var ok = (sf === "all" || el.getAttribute("data-status") === sf) && (pf === "all" || el.getAttribute("data-platform") === pf);
      if (ok) el.classList.remove("hidden"); else el.classList.add("hidden");
    }}
  }}
  for (var j = 0; j < btns.length; j++) {{
    btns[j].addEventListener("click", function() {{
      for (var k = 0; k < btns.length; k++) btns[k].classList.remove("active");
      this.classList.add("active");
      sf = this.getAttribute("data-filter");
      apply();
    }});
  }}
  sel.addEventListener("change", function() {{ pf = this.value; apply(); }});
}})();
</script>
</body>
</html>
"""


def _resolve_input_files(inputs: Sequence[Path | str]) -> list[Path]:
    if not inputs:
        raise ConfigError("At least one input image or directory is required")
    files: list[Path] = []
    seen: set[str] = set()
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            matched = sorted(c for c in p.iterdir() if c.is_file() and c.suffix.lower() in SUPPORTED_IMAGE_EXTS)
            if not matched:
                raise ConfigError(f"No supported raster images found in directory: {p}")
            for child in matched:
                key = os.path.normcase(os.path.realpath(str(child)))
                if key not in seen:
                    seen.add(key)
                    files.append(child)
        elif p.is_file():
            key = os.path.normcase(os.path.realpath(str(p)))
            if key not in seen:
                seen.add(key)
                files.append(p)
        else:
            raise ConfigError(f"Input path not found: {p}")
    return files


def _find_mask_for_stem(mask_dir: Path | str, stem: str) -> Path | None:
    d = Path(mask_dir)
    if not d.is_dir():
        raise ConfigError(f"Mask directory not found: {d}")
    for cand in (d / f"{stem}.mask.png", d / f"{stem}_mask.png", d / f"{stem}.png"):
        if cand.is_file():
            return cand
    matches = sorted(d.glob(f"{stem}*_rgba.png"))
    return matches[0] if matches else None


def _build_delivery_zip(out_root: Path, rel_paths: Iterable[str], zip_name: str = "delivery_pack.zip") -> tuple[Path, float, str]:
    zip_path = out_root / zip_name
    tmp_path = out_root / f".{zip_name}.tmp.{os.getpid()}"
    try:
        with zipfile.ZipFile(tmp_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for rel in rel_paths:
                zf.write(out_root / rel, arcname=rel.replace("\\", "/"))
        os.replace(tmp_path, zip_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    raw = zip_path.read_bytes()
    return zip_path, round(len(raw) / 1024.0, 2), _sha256_bytes(raw)


def export_delivery_pack(
    inputs: Sequence[Path | str],
    out_dir: Path | str,
    *,
    platforms: Sequence[str] | str | None = None,
    specs_file: Path | str | None = None,
    mask_file: Path | str | None = None,
    mask_dir: Path | str | None = None,
    white_bg_from_mask: bool = False,
    layout_mode: str = "smart",
    ai_badge: bool = False,
    ai_badge_text: str = "AI-Assisted",
    make_zip: bool = False,
) -> dict[str, Any]:
    """Batch-export images to platform-compliant deliverables, QC manifest, offline HTML, and ZIP."""
    resolved_inputs = _resolve_input_files(inputs)
    if mask_file is not None and len(resolved_inputs) != 1:
        raise ConfigError("--mask-file can only be used with a single input image; use --mask-dir for batches")

    out_root = assert_output_dir_safe(out_dir, input_paths=resolved_inputs)
    selected_specs = load_platform_specs(specs_file=specs_file, selected_platforms=platforms)
    out_root.mkdir(parents=True, exist_ok=True)
    generated_at = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")

    items: list[dict[str, Any]] = []
    thumbnails: dict[str, str] = {}
    zip_rel_paths: list[str] = []
    total_kb = 0.0
    passed_count = 0
    failed_count = 0

    for src_path in resolved_inputs:
        with Image.open(src_path) as im_open:
            src_im = im_open.copy()
        src_h, src_w = src_im.height, src_im.width
        src_sha16 = _sha256_bytes(src_path.read_bytes())[:16]

        alpha_arr: np.ndarray | None = None
        used_mask_path: str | None = None
        if mask_file is not None:
            alpha_arr = load_external_mask(mask_file, (src_h, src_w))
            used_mask_path = str(Path(mask_file))
        elif mask_dir is not None:
            found = _find_mask_for_stem(mask_dir, src_path.stem)
            if found is not None:
                alpha_arr = load_external_mask(found, (src_h, src_w))
                used_mask_path = str(found)

        for pname, spec in selected_specs.items():
            adapted = adapt_image_to_spec(
                src_im, spec, alpha=alpha_arr, layout_mode=layout_mode, white_bg_from_mask=white_bg_from_mask
            )
            work_im: Image.Image = adapted["image"]
            exif_bytes: bytes | None = None
            pnginfo: PngImagePlugin.PngInfo | None = None
            if ai_badge:
                work_im = apply_ai_compliance_badge(work_im, text=ai_badge_text)
                aigc_str = serialize_aigc_metadata(
                    build_aigc_metadata(f"{src_sha16}-{pname}", f"pack-{pname}", ai_badge_text)
                )
                if spec["format"] == "PNG":
                    pnginfo = build_pnginfo(aigc_str)
                else:
                    exif_bytes = build_exif_bytes(work_im, aigc_str)

            data, final_q, final_sub, search_steps, comp_warn = encode_with_binary_search(
                work_im, spec["format"], spec["max_kb"], exif_bytes=exif_bytes, pnginfo=pnginfo
            )
            rel_path = f"{pname}/{src_path.stem}_{pname}{spec['ext']}"
            dst_path = out_root / rel_path
            _atomic_write_bytes(dst_path, data)
            zip_rel_paths.append(rel_path)

            with Image.open(dst_path) as decoded_im:
                decoded_rgb_u8 = np.array(decoded_im.convert("RGB"), dtype=np.uint8)
                thumb_uri = _make_thumbnail_data_uri(decoded_im)

            qc = evaluate_compliance_qc(
                actual_rgb_u8=decoded_rgb_u8,
                actual_bytes=len(data),
                spec=spec,
                src_wh=(src_w, src_h),
                subject_bbox_out=adapted["subject_bbox_out"],
                aspect_ratio_distortion=adapted["aspect_ratio_distortion"],
                subject_clipped=adapted["subject_clipped"],
            )
            ai_readback = read_ai_compliance_metadata(dst_path) if ai_badge else None
            ai_verified = bool(
                ai_badge
                and ai_readback is not None
                and ai_readback.get("AIGC", {}).get("ReservedCode1") == ai_badge_text
            )
            if qc["passed"]:
                passed_count += 1
            else:
                failed_count += 1
            size_kb = round(len(data) / 1024.0, 2)
            total_kb += size_kb
            thumbnails[rel_path] = thumb_uri

            items.append(
                {
                    "source": str(src_path),
                    "source_sha16": src_sha16,
                    "mask_used": used_mask_path,
                    "platform": pname,
                    "rel_path": rel_path,
                    "path": str(dst_path),
                    "format": spec["format"],
                    "actual_wh": list(qc["dimensions"]["actual_wh"]),
                    "expected_wh": list(qc["dimensions"]["expected_wh"]),
                    "size_bytes": len(data),
                    "size_kb": size_kb,
                    "max_kb": float(spec["max_kb"]),
                    "quality": final_q,
                    "subsampling": final_sub,
                    "compression_steps": search_steps,
                    "compression_warning": comp_warn,
                    "sha256": _sha256_bytes(data),
                    "bbox_source": adapted["subject_bbox_source"],
                    "subject_bbox_src": adapted["subject_bbox_src"],
                    "subject_bbox_out": adapted["subject_bbox_out"],
                    "scale_x": adapted["scale_x"],
                    "scale_y": adapted["scale_y"],
                    "aspect_ratio_distortion": adapted["aspect_ratio_distortion"],
                    "white_bg_composited": adapted["white_bg_composited"],
                    "ai_badge": bool(ai_badge),
                    "ai_metadata_verified": ai_verified,
                    "ai_metadata": ai_readback,
                    "qc": qc,
                }
            )

    summary = {
        "source_count": len(resolved_inputs),
        "platform_count": len(selected_specs),
        "total_items": len(items),
        "passed_count": passed_count,
        "failed_count": failed_count,
        "all_passed": failed_count == 0,
        "total_kb": round(total_kb, 2),
    }
    manifest: dict[str, Any] = {
        "schema": 1,
        "generator": f"photospeckit export-pack v{__version__}",
        "generated_at": generated_at,
        "out_dir": str(out_root),
        "layout_mode": layout_mode,
        "white_bg_from_mask": bool(white_bg_from_mask),
        "ai_badge": bool(ai_badge),
        "ai_badge_text": ai_badge_text if ai_badge else None,
        "platforms": selected_specs,
        "summary": summary,
        "items": items,
    }
    html_path = out_root / "delivery_report.html"
    _atomic_write_bytes(html_path, _render_delivery_report_html(manifest, thumbnails).encode("utf-8"))
    manifest_path = out_root / "manifest.json"
    _atomic_write_bytes(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))

    zip_path: Path | None = None
    zip_size_kb: float | None = None
    zip_sha256: str | None = None
    if make_zip:
        zip_path, zip_size_kb, zip_sha256 = _build_delivery_zip(
            out_root, list(zip_rel_paths) + ["manifest.json", "delivery_report.html"]
        )

    result = copy.deepcopy(manifest)
    result["manifest_path"] = str(manifest_path)
    result["html_path"] = str(html_path)
    result["zip_path"] = str(zip_path) if zip_path is not None else None
    result["zip_size_kb"] = zip_size_kb
    result["zip_sha256"] = zip_sha256
    return result
