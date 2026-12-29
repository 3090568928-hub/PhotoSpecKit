"""200% apparel detail auto-sheet (2x2) and multi-color SKU aligned comparison builder.

Pure NumPy + Pillow implementation (zero OpenCV dependency).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw

from . import ConfigError, assert_output_dir_safe
from ._math import (
    binary_edge_energy,
    laplacian_var,
    load_font,
    normalize_alpha,
    rgb_to_gray_f32,
)

_THEMES: dict[str, dict[str, tuple[int, int, int]]] = {
    "dark": {
        "bg": (21, 25, 35),        # #151923
        "card": (28, 34, 48),      # #1C2230
        "border": (47, 58, 80),    # #2F3A50
        "text": (232, 238, 247),   # #E8EEF7
        "sub": (155, 167, 190),    # #9BA7BE
        "accent": (56, 189, 248),  # #38BDF8
        "ok": (52, 211, 153),      # #34D399
        "err": (248, 113, 113),    # #F87171
    },
    "light": {
        "bg": (255, 255, 255),     # #FFFFFF
        "card": (248, 250, 252),   # #F8FAFC
        "border": (203, 213, 225), # #CBD5E1
        "text": (15, 23, 42),      # #0F172A
        "sub": (71, 85, 105),      # #475569
        "accent": (2, 132, 199),   # #0284C7
        "ok": (5, 150, 105),       # #059669
        "err": (220, 38, 38),      # #DC2626
    },
}

_REGION_LABELS = {
    "collar": "Collar / Top",
    "chest_texture": "Chest / Texture",
    "waist_edge": "Waist / Edge",
    "hem_stitch": "Hem / Stitch",
}


def _clamp_box(x0: int, y0: int, w: int, h: int, W: int, H: int) -> tuple[int, int, int, int]:
    cw = max(1, min(int(w), W))
    ch = max(1, min(int(h), H))
    cx0 = max(0, min(int(x0), W - cw))
    cy0 = max(0, min(int(y0), H - ch))
    return cx0, cy0, cw, ch


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax0 + aw, bx0 + bw)
    iy1 = min(ay0 + ah, by0 + bh)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return float(inter) / float(union) if union > 0 else 0.0


def _validate_render_opts(theme: str, tile_size: int, resample: str, zoom: float) -> dict[str, tuple[int, int, int]]:
    if theme not in _THEMES:
        raise ConfigError(f"Unsupported theme: {theme!r} (expected 'dark' or 'light')")
    if isinstance(tile_size, bool) or not isinstance(tile_size, int) or not (128 <= tile_size <= 1200):
        raise ConfigError(f"tile_size must be int in [128, 1200], got {tile_size!r}")
    if resample not in ("nearest", "lanczos"):
        raise ConfigError(f"Unsupported resample: {resample!r} (expected 'nearest' or 'lanczos')")
    if isinstance(zoom, bool) or not isinstance(zoom, (int, float)) or not (1.0 <= float(zoom) <= 4.0):
        raise ConfigError(f"zoom must be number in [1.0, 4.0], got {zoom!r}")
    return _THEMES[theme]


def locate_detail_regions(
    rgb_u8: np.ndarray,
    alpha: np.ndarray,
    *,
    crop_size: int | None = None,
) -> list[dict[str, Any]]:
    """Auto-locate 4 representative garment detail boxes from image + alpha mask."""
    img = np.asarray(rgb_u8)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ConfigError(f"Expected HxWx3 RGB image, got shape {img.shape}")
    H, W = img.shape[:2]
    alpha_f = normalize_alpha(alpha, (H, W))

    fg = alpha_f > 0.50
    if int(fg.sum()) < 16:
        fg = alpha_f > 0.02
    if not fg.any():
        fg = np.ones((H, W), dtype=bool)

    ys, xs = np.where(fg)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)

    if crop_size is None:
        side = min(max(64, int(min(bw, bh) * 0.24)), max(32, min(W, H) // 2), 400)
    else:
        if isinstance(crop_size, bool) or not isinstance(crop_size, int) or crop_size < 16:
            raise ConfigError(f"crop_size must be int >= 16, got {crop_size!r}")
        side = min(crop_size, W, H)
    cw, ch = side, side

    gray = rgb_to_gray_f32(img)

    # 1. Collar / top-center (skip thin hanger hooks using horizontal span >= 20% bw)
    row_spans = fg[y0:y1, x0:x1].sum(axis=1)
    wide_rows = row_spans >= 0.20 * bw
    y_collar = y0 + (int(np.argmax(wide_rows)) if bool(np.any(wide_rows)) else 0)
    top_band_end = min(y1, y_collar + max(8, int(bh * 0.12)))
    _, top_xs = np.where(fg[y_collar:top_band_end, x0:x1])
    cx_top = x0 + (int(np.median(top_xs)) if top_xs.size > 0 else bw // 2)
    collar_box = _clamp_box(cx_top - cw // 2, max(y0, y_collar - ch // 8), cw, ch, W, H)

    # 2. Chest / print highest HF texture region
    ch_y0 = max(0, y0 + int(0.15 * bh))
    ch_y1 = min(H, max(ch_y0 + ch, y0 + int(0.58 * bh)))
    ch_x0 = max(0, x0 + int(0.12 * bw))
    ch_x1 = min(W, max(ch_x0 + cw, x0 + int(0.88 * bw)))
    step_c = max(8, min(cw, ch) // 4)
    core_fg = alpha_f >= 0.85

    best_chest: tuple[float, tuple[int, int, int, int]] | None = None
    fallback_chest: tuple[float, tuple[int, int, int, int]] | None = None
    for sy in range(ch_y0, max(ch_y0 + 1, ch_y1 - ch + 1), step_c):
        for sx in range(ch_x0, max(ch_x0 + 1, ch_x1 - cw + 1), step_c):
            box = _clamp_box(sx, sy, cw, ch, W, H)
            bx, by, bw_i, bh_i = box
            fg_ratio = float(core_fg[by : by + bh_i, bx : bx + bw_i].mean())
            if fg_ratio < 0.40:
                continue
            score_lap = laplacian_var(gray[by : by + bh_i, bx : bx + bw_i])
            if fallback_chest is None or score_lap > fallback_chest[0]:
                fallback_chest = (score_lap, box)
            if _box_iou(box, collar_box) < 0.35:
                if best_chest is None or score_lap > best_chest[0]:
                    best_chest = (score_lap, box)
    if best_chest is not None:
        chest_box = best_chest[1]
    elif fallback_chest is not None:
        chest_box = fallback_chest[1]
    else:
        chest_box = _clamp_box(x0 + int(0.32 * bw) - cw // 2, y0 + int(0.32 * bh) - ch // 2, cw, ch, W, H)

    # 3. Waist / side edge contour
    edge_soft = ((alpha_f > 0.05) & (alpha_f < 0.95)).astype(np.float32)
    edge_energy = binary_edge_energy(fg) if float(edge_soft.sum()) < 20.0 else edge_soft

    w_y0 = max(0, y0 + int(0.32 * bh))
    w_y1 = min(H, max(w_y0 + ch, y0 + int(0.74 * bh)))
    w_step = max(8, ch // 4)
    best_waist: tuple[float, tuple[int, int, int, int]] | None = None
    chosen_so_far = [collar_box, chest_box]

    for sy in range(w_y0, max(w_y0 + 1, w_y1 - ch + 1), w_step):
        row_band = fg[sy : min(H, sy + ch), x0:x1]
        if not row_band.any():
            continue
        _, band_xs = np.where(row_band)
        left_x = x0 + int(np.percentile(band_xs, 2))
        right_x = x0 + int(np.percentile(band_xs, 98))
        for cx in (left_x, right_x):
            box = _clamp_box(cx - cw // 2, sy, cw, ch, W, H)
            bx, by, bw_i, bh_i = box
            fg_ratio = float(fg[by : by + bh_i, bx : bx + bw_i].mean())
            if not (0.20 <= fg_ratio <= 0.80):
                continue
            score = float(edge_energy[by : by + bh_i, bx : bx + bw_i].sum())
            if any(_box_iou(box, prev) >= 0.45 for prev in chosen_so_far):
                score *= 0.25
            if best_waist is None or score > best_waist[0]:
                best_waist = (score, box)
    waist_box = (
        best_waist[1]
        if best_waist is not None
        else _clamp_box(x0 + int(0.08 * bw) - cw // 2, y0 + int(0.50 * bh) - ch // 2, cw, ch, W, H)
    )

    # 4. Hem stitching / bottom edge
    bot_band_start = max(0, y1 - max(8, int(bh * 0.15)))
    _, bot_xs = np.where(fg[bot_band_start:y1, x0:x1])
    cx_bot = x0 + (int(np.median(bot_xs)) if bot_xs.size > 0 else bw // 2)
    base_hy = y1 - int(0.72 * ch)
    hem_y_cands = [base_hy + dy for dy in (-ch // 6, -ch // 12, 0, ch // 12, ch // 6)]
    best_hem: tuple[float, tuple[int, int, int, int]] | None = None
    for hy in hem_y_cands:
        box = _clamp_box(cx_bot - cw // 2, hy, cw, ch, W, H)
        bx, by, bw_i, bh_i = box
        fg_ratio = float(fg[by : by + bh_i, bx : bx + bw_i].mean())
        if fg_ratio < 0.15:
            continue
        e_score = float(edge_energy[by : by + bh_i, bx : bx + bw_i].mean())
        t_score = laplacian_var(gray[by : by + bh_i, bx : bx + bw_i])
        score = e_score * 1000.0 + t_score * 0.1
        if best_hem is None or score > best_hem[0]:
            best_hem = (score, box)
    hem_box = best_hem[1] if best_hem is not None else _clamp_box(cx_bot - cw // 2, base_hy, cw, ch, W, H)

    raw_regions = [
        {"id": "collar", "label": _REGION_LABELS["collar"], "box": collar_box},
        {"id": "chest_texture", "label": _REGION_LABELS["chest_texture"], "box": chest_box},
        {"id": "waist_edge", "label": _REGION_LABELS["waist_edge"], "box": waist_box},
        {"id": "hem_stitch", "label": _REGION_LABELS["hem_stitch"], "box": hem_box},
    ]

    mx, my = max(0, W - cw), max(0, H - ch)
    spare_coords = [
        (mx // 2, 0),
        (mx // 2, my // 2),
        (0, my // 2),
        (mx // 2, my),
        (mx, my // 2),
        (0, 0),
        (mx, 0),
        (0, my),
        (mx, my),
    ]
    used: list[tuple[int, int, int, int]] = []
    out: list[dict[str, Any]] = []
    for reg in raw_regions:
        box = reg["box"]
        if (box in used or any(_box_iou(box, prev) >= 0.85 for prev in used)) and (mx > 0 or my > 0):
            picked = next(
                (
                    _clamp_box(sx, sy, cw, ch, W, H)
                    for sx, sy in spare_coords
                    if _clamp_box(sx, sy, cw, ch, W, H) not in used
                    and all(_box_iou(_clamp_box(sx, sy, cw, ch, W, H), prev) < 0.6 for prev in used)
                ),
                None,
            )
            if picked is None:
                picked = next(
                    (
                        _clamp_box(sx, sy, cw, ch, W, H)
                        for sx, sy in spare_coords
                        if _clamp_box(sx, sy, cw, ch, W, H) not in used
                    ),
                    None,
                )
            if picked is not None:
                box = picked
        used.append(box)
        out.append(
            {
                "id": reg["id"],
                "label": reg["label"],
                "x": int(box[0]),
                "y": int(box[1]),
                "w": int(box[2]),
                "h": int(box[3]),
            }
        )
    return out


def _magnify_crop(
    rgb_u8: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    *,
    target_size: int,
    resample: str = "nearest",
) -> Image.Image:
    if resample not in ("nearest", "lanczos"):
        raise ConfigError(f"Unsupported resample: {resample!r} (expected 'nearest' or 'lanczos')")
    H, W = rgb_u8.shape[:2]
    cx, cy, cw, ch = _clamp_box(x, y, w, h, W, H)
    crop = Image.fromarray(rgb_u8[cy : cy + ch, cx : cx + cw], mode="RGB")
    pil_resample = Image.Resampling.NEAREST if resample == "nearest" else Image.Resampling.LANCZOS
    return crop.resize((int(target_size), int(target_size)), resample=pil_resample)


def _draw_rounded_rect(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    *,
    radius: int,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int] | None = None,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def _hex_to_rgb_safe(hex_str: str | None) -> tuple[int, int, int] | None:
    if not hex_str:
        return None
    s = hex_str.strip().lstrip("#")
    if len(s) != 6:
        return None
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        return None


def render_detail_sheet_2x2(
    rgb_u8: np.ndarray,
    alpha: np.ndarray,
    *,
    tile_size: int = 440,
    title: str = "200% Detail Inspection Sheet",
    theme: str = "dark",
    resample: str = "nearest",
    zoom: float = 2.0,
    regions: Sequence[dict[str, Any]] | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Render a 2x2 annotated 200% detail inspection sheet for a single garment image."""
    pal = _validate_render_opts(theme, tile_size, resample, zoom)
    img = np.asarray(rgb_u8, dtype=np.uint8)
    crop_side = max(32, int(round(tile_size / float(zoom))))

    if regions is None:
        reg_list = locate_detail_regions(img, alpha, crop_size=crop_side)
    else:
        reg_list = list(regions)[:4]
        if len(reg_list) < 4:
            auto = locate_detail_regions(img, alpha, crop_size=crop_side)
            reg_list.extend(auto[len(reg_list) : 4])

    pad = 24
    gap = 18
    header_h = 68
    card_pad = 12
    card_head_h = 34
    card_w = tile_size + card_pad * 2
    card_h = tile_size + card_pad * 2 + card_head_h
    canvas_w = pad * 2 + card_w * 2 + gap
    canvas_h = pad * 2 + header_h + card_h * 2 + gap

    canvas = Image.new("RGB", (canvas_w, canvas_h), pal["bg"])
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(22, bold=True)
    f_sub = load_font(13, bold=False)
    f_card = load_font(14, bold=True)
    f_meta = load_font(12, bold=False)

    zoom_pct = int(round(float(zoom) * 100))
    draw.text((pad, pad + 6), title, fill=pal["text"], font=f_title)
    subtitle = (
        f"Source {img.shape[1]}x{img.shape[0]} px  |  "
        f"Zoom {zoom_pct}% ({resample})  |  "
        f"Crop {crop_side}x{crop_side} -> {tile_size}x{tile_size}"
    )
    draw.text((pad, pad + 38), subtitle, fill=pal["sub"], font=f_sub)
    draw.line((pad, pad + header_h - 8, canvas_w - pad, pad + header_h - 8), fill=pal["border"], width=1)

    rendered_regions: list[dict[str, Any]] = []
    for idx, reg in enumerate(reg_list):
        row = idx // 2
        col = idx % 2
        cx = pad + col * (card_w + gap)
        cy = pad + header_h + row * (card_h + gap)
        _draw_rounded_rect(
            draw,
            (cx, cy, cx + card_w - 1, cy + card_h - 1),
            radius=10,
            fill=pal["card"],
            outline=pal["border"],
            width=1,
        )

        badge_txt = f"0{idx + 1}"
        _draw_rounded_rect(
            draw,
            (cx + card_pad, cy + 8, cx + card_pad + 30, cy + 30),
            radius=5,
            fill=pal["accent"],
        )
        draw.text(
            (cx + card_pad + 6, cy + 10),
            badge_txt,
            fill=(15, 23, 42) if theme == "dark" else (255, 255, 255),
            font=f_meta,
        )
        label = str(reg.get("label") or _REGION_LABELS.get(str(reg.get("id", "")), f"Region {idx + 1}"))
        draw.text((cx + card_pad + 38, cy + 9), label, fill=pal["text"], font=f_card)

        coord_txt = f"({reg['x']}, {reg['y']}) {reg['w']}x{reg['h']} - {zoom_pct}%"
        bbox = draw.textbbox((0, 0), coord_txt, font=f_meta)
        tw = bbox[2] - bbox[0]
        draw.text((cx + card_w - card_pad - tw, cy + 11), coord_txt, fill=pal["sub"], font=f_meta)

        tile = _magnify_crop(
            img,
            int(reg["x"]),
            int(reg["y"]),
            int(reg["w"]),
            int(reg["h"]),
            target_size=tile_size,
            resample=resample,
        )
        img_x = cx + card_pad
        img_y = cy + card_head_h + 2
        canvas.paste(tile, (img_x, img_y))
        draw.rectangle((img_x - 1, img_y - 1, img_x + tile_size, img_y + tile_size), outline=pal["border"], width=1)
        rendered_regions.append(dict(reg))

    meta: dict[str, Any] = {
        "mode": "grid_2x2",
        "title": title,
        "theme": theme,
        "resample": resample,
        "zoom": float(zoom),
        "tile_size": int(tile_size),
        "crop_size": int(crop_side),
        "canvas_wh": [canvas_w, canvas_h],
        "regions": rendered_regions,
    }
    return canvas, meta


def render_sku_comparison_sheet(
    skus: Sequence[dict[str, Any]],
    alpha: np.ndarray,
    *,
    title: str = "Multi-SKU Texture Fidelity Compare",
    tile_size: int = 320,
    theme: str = "dark",
    resample: str = "nearest",
    zoom: float = 2.0,
    focus_region_ids: Sequence[str] = ("collar", "chest_texture"),
) -> tuple[Image.Image, dict[str, Any]]:
    """Render horizontal SKU lineup plus aligned 200% local detail comparison strips."""
    if not skus:
        raise ConfigError("At least one SKU item is required for comparison sheet")
    pal = _validate_render_opts(theme, tile_size, resample, zoom)

    ref_rgb = np.asarray(skus[0]["rgb"], dtype=np.uint8)
    crop_side = max(32, int(round(tile_size / float(zoom))))
    all_regions = locate_detail_regions(ref_rgb, alpha, crop_size=crop_side)
    reg_by_id = {r["id"]: r for r in all_regions}
    focus_regs = [reg_by_id[rid] for rid in focus_region_ids if rid in reg_by_id]
    if not focus_regs:
        focus_regs = all_regions[:2]

    n_cols = len(skus)
    pad = 24
    gap = 14
    header_h = 64
    card_pad = 10
    card_w = tile_size + card_pad * 2

    src_h, src_w = ref_rgb.shape[:2]
    max_thumb_h = int(round(tile_size * 1.15))
    scale = min(tile_size / float(src_w), max_thumb_h / float(src_h))
    thumb_w = max(1, int(round(src_w * scale)))
    thumb_h = max(1, int(round(src_h * scale)))
    top_card_h = thumb_h + 62 + card_pad * 2

    strip_label_h = 28
    strip_row_h = tile_size + card_pad * 2 + 24

    canvas_w = pad * 2 + n_cols * card_w + (n_cols - 1) * gap
    canvas_h = (
        pad * 2
        + header_h
        + top_card_h
        + 18
        + len(focus_regs) * (strip_label_h + strip_row_h + 14)
    )

    canvas = Image.new("RGB", (canvas_w, canvas_h), pal["bg"])
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(22, bold=True)
    f_sub = load_font(13, bold=False)
    f_card = load_font(14, bold=True)
    f_meta = load_font(12, bold=False)
    zoom_pct = int(round(float(zoom) * 100))

    draw.text((pad, pad + 6), title, fill=pal["text"], font=f_title)
    draw.text(
        (pad, pad + 36),
        f"{n_cols} SKUs  |  Source {src_w}x{src_h} px  |  Aligned {zoom_pct}% ({resample})",
        fill=pal["sub"],
        font=f_sub,
    )
    draw.line((pad, pad + header_h - 8, canvas_w - pad, pad + header_h - 8), fill=pal["border"], width=1)

    top_y = pad + header_h
    for col, sku in enumerate(skus):
        cx = pad + col * (card_w + gap)
        _draw_rounded_rect(
            draw,
            (cx, top_y, cx + card_w - 1, top_y + top_card_h - 1),
            radius=10,
            fill=pal["card"],
            outline=pal["border"],
            width=1,
        )
        rgb_arr = np.asarray(sku["rgb"], dtype=np.uint8)
        thumb = Image.fromarray(rgb_arr, mode="RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        tx = cx + (card_w - thumb_w) // 2
        ty = top_y + card_pad
        canvas.paste(thumb, (tx, ty))
        draw.rectangle((tx - 1, ty - 1, tx + thumb_w, ty + thumb_h), outline=pal["border"], width=1)

        info_y = ty + thumb_h + 10
        swatch_rgb = _hex_to_rgb_safe(sku.get("hex"))
        label_x = cx + card_pad
        if swatch_rgb is not None:
            _draw_rounded_rect(
                draw,
                (label_x, info_y + 2, label_x + 18, info_y + 20),
                radius=4,
                fill=swatch_rgb,
                outline=pal["border"],
                width=1,
            )
            label_x += 26
        draw.text((label_x, info_y), str(sku.get("label") or f"SKU {col + 1}"), fill=pal["text"], font=f_card)

        m = sku.get("metrics") or {}
        if m:
            hf = m.get("hf_corr")
            de = m.get("delta_e_after")
            bgd = m.get("bg_max_abs_diff")
            ok = bool(m.get("passed", False))
            line1 = f"hf={hf:.4f}  dE={de:.2f}" if (hf is not None and de is not None) else "-"
            line2 = f"bg_diff={bgd}  {'PASS' if ok else 'FAIL'}"
            draw.text((cx + card_pad, info_y + 24), line1, fill=pal["sub"], font=f_meta)
            draw.text((cx + card_pad, info_y + 40), line2, fill=pal["ok"] if ok else pal["err"], font=f_meta)
        else:
            draw.text((cx + card_pad, info_y + 26), "Original reference", fill=pal["accent"], font=f_meta)

    cur_y = top_y + top_card_h + 18
    for reg in focus_regs:
        lbl = f"{zoom_pct}% Aligned Strip - {reg['label']}  ({reg['x']}, {reg['y']}) {reg['w']}x{reg['h']}"
        draw.text((pad, cur_y + 4), lbl, fill=pal["accent"], font=f_card)
        cur_y += strip_label_h
        for col, sku in enumerate(skus):
            cx = pad + col * (card_w + gap)
            _draw_rounded_rect(
                draw,
                (cx, cur_y, cx + card_w - 1, cur_y + strip_row_h - 1),
                radius=10,
                fill=pal["card"],
                outline=pal["border"],
                width=1,
            )
            rgb_arr = np.asarray(sku["rgb"], dtype=np.uint8)
            tile = _magnify_crop(
                rgb_arr,
                int(reg["x"]),
                int(reg["y"]),
                int(reg["w"]),
                int(reg["h"]),
                target_size=tile_size,
                resample=resample,
            )
            ix = cx + card_pad
            iy = cur_y + card_pad
            canvas.paste(tile, (ix, iy))
            draw.rectangle((ix - 1, iy - 1, ix + tile_size, iy + tile_size), outline=pal["border"], width=1)
            foot_txt = str(sku.get("label") or f"SKU {col + 1}")
            draw.text((ix, iy + tile_size + 5), foot_txt, fill=pal["sub"], font=f_meta)
        cur_y += strip_row_h + 14

    meta: dict[str, Any] = {
        "mode": "sku_compare",
        "title": title,
        "theme": theme,
        "resample": resample,
        "zoom": float(zoom),
        "tile_size": int(tile_size),
        "crop_size": int(crop_side),
        "sku_count": n_cols,
        "canvas_wh": [canvas_w, canvas_h],
        "focus_regions": [dict(r) for r in focus_regs],
        "all_regions": [dict(r) for r in all_regions],
    }
    return canvas, meta


def save_detail_sheet_file(
    im: Image.Image,
    out_path: Path | str,
    input_paths: Sequence[Path | str] | None = None,
) -> Path:
    """Safely and atomically write a rendered detail/comparison sheet."""
    dst = Path(out_path)
    assert_output_dir_safe(dst.parent, input_paths=input_paths)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    ext = dst.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        im.convert("RGB").save(tmp, format="JPEG", quality=96, subsampling=0)
    else:
        im.save(tmp, format="PNG")
    os.replace(tmp, dst)
    return dst
