"""Unified command-line interface for PhotoSpecKit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from . import ConfigError, FidelityError, ProtectedPathError, __version__
from ._math import load_external_mask
from .color_match import match_batch
from .detail_sheet import render_detail_sheet_2x2, save_detail_sheet_file
from .export_pack import BUILTIN_PLATFORM_SPECS, export_delivery_pack
from .recolor import recolor_image_batch


def _emit(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for k, v in payload.items():
            if isinstance(v, (dict, list)):
                print(f"{k}: {json.dumps(v, ensure_ascii=False)}")
            else:
                print(f"{k}: {v}")


def _cmd_presets(args: argparse.Namespace) -> int:
    payload = {
        "ok": True,
        "version": __version__,
        "platforms": BUILTIN_PLATFORM_SPECS,
    }
    _emit(payload, as_json=True)
    return 0


def _cmd_recolor(args: argparse.Namespace) -> int:
    report = recolor_image_batch(
        image_path=args.image,
        colors=args.colors,
        out_dir=args.out_dir,
        mask_path=args.mask,
        alpha_from_input=args.alpha_from_input,
        strength=args.strength,
        preserve_luminance=not args.no_preserve_luminance,
        protect_low_sat_threshold=args.protect_low_sat,
        with_detail_sheet=args.with_detail_sheet,
        tile_size=args.tile_size,
        theme=args.theme,
        resample=args.resample,
    )
    _emit(report, as_json=args.json)
    return 0 if report.get("all_passed") else 5


def _cmd_detail_sheet(args: argparse.Namespace) -> int:
    img_p = Path(args.image)
    if not img_p.is_file():
        raise ConfigError(f"Input image not found: {img_p}")
    with Image.open(img_p) as im:
        has_alpha = "A" in im.mode
        rgba = np.array(im.convert("RGBA"), dtype=np.uint8) if has_alpha else None
        rgb_u8 = np.array(im.convert("RGB"), dtype=np.uint8)

    if args.mask:
        alpha = load_external_mask(args.mask, rgb_u8.shape[:2])
    elif rgba is not None:
        alpha = rgba[..., 3].astype(np.float32) / 255.0
    else:
        alpha = np.ones(rgb_u8.shape[:2], dtype=np.float32)

    canvas, meta = render_detail_sheet_2x2(
        rgb_u8,
        alpha,
        tile_size=args.tile_size,
        title=args.title or f"{img_p.stem} - 200% Detail Inspection",
        theme=args.theme,
        resample=args.resample,
        zoom=args.zoom,
    )
    saved = save_detail_sheet_file(canvas, args.out, input_paths=[img_p])
    payload = {"ok": True, "out": str(saved), "meta": meta}
    _emit(payload, as_json=args.json)
    return 0


def _cmd_color_match(args: argparse.Namespace) -> int:
    inputs_list: list[str] | None = None
    if args.inputs:
        inputs_list = [s.strip() for s in args.inputs.split(",") if s.strip()]
    report = match_batch(
        in_dir=args.in_dir,
        inputs=inputs_list,
        out_dir=args.out_dir,
        ref=args.ref,
        mode=args.mode,
        strength=args.strength,
        max_l_shift=args.max_l_shift,
        max_ab_shift=args.max_ab_shift,
        mask_dir=args.mask_dir,
        lock_background=args.lock_background,
        sheet=args.sheet,
    )
    _emit(report, as_json=args.json)
    return 0


def _cmd_export_pack(args: argparse.Namespace) -> int:
    raw_inputs = list(args.inputs)
    if args.platforms:
        platforms: str | list[str] | None = [s.strip() for s in args.platforms.split(",") if s.strip()]
    else:
        platforms = None
    report = export_delivery_pack(
        inputs=raw_inputs,
        out_dir=args.out_dir,
        platforms=platforms,
        specs_file=args.specs,
        mask_file=args.mask_file,
        mask_dir=args.mask_dir,
        white_bg_from_mask=args.white_bg_from_mask,
        layout_mode=args.layout_mode,
        ai_badge=args.ai_badge,
        ai_badge_text=args.ai_badge_text,
        make_zip=args.zip,
    )
    _emit(report, as_json=args.json)
    if report["summary"]["all_passed"] or args.allow_qc_fail:
        return 0
    return 5


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photospeckit",
        description="Pure-math apparel & e-commerce photo specification toolkit (NumPy + Pillow).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_presets = sub.add_parser("presets", help="List built-in platform export specifications.")
    p_presets.set_defaults(func=_cmd_presets)

    p_rec = sub.add_parser("recolor", help="Texture-preserving multi-color SKU recoloring in CIE Lab.")
    p_rec.add_argument("image", help="Input image path (RGBA or RGB with --mask).")
    p_rec.add_argument("--colors", required=True, help="Comma-separated target hex colors, e.g. #2B4C7E,#8B3A3A.")
    p_rec.add_argument("--out-dir", required=True, help="Output directory (must differ from input dir).")
    p_rec.add_argument("--mask", default=None, help="Optional grayscale or RGBA mask image.")
    p_rec.add_argument("--alpha-from-input", action="store_true", help="Use embedded alpha channel from input.")
    p_rec.add_argument("--strength", type=float, default=1.0, help="Blend strength in [0.0, 1.0].")
    p_rec.add_argument("--no-preserve-luminance", action="store_true", help="Shift L* linearly instead of power-law.")
    p_rec.add_argument("--protect-low-sat", type=float, default=None, help="Optional low-saturation protection [0..1].")
    p_rec.add_argument("--with-detail-sheet", action="store_true", help="Render aligned 200%% multi-SKU compare sheet.")
    p_rec.add_argument("--tile-size", type=int, default=320, help="Tile size for compare sheet [128..1200].")
    p_rec.add_argument("--theme", choices=("dark", "light"), default="dark")
    p_rec.add_argument("--resample", choices=("nearest", "lanczos"), default="nearest")
    p_rec.add_argument("--json", action="store_true", help="Emit JSON report to stdout.")
    p_rec.set_defaults(func=_cmd_recolor)

    p_ds = sub.add_parser("detail-sheet", help="Render 2x2 auto-located 200%% detail inspection sheet.")
    p_ds.add_argument("image", help="Input image path.")
    p_ds.add_argument("--out", required=True, help="Output PNG/JPEG path.")
    p_ds.add_argument("--mask", default=None, help="Optional foreground mask image.")
    p_ds.add_argument("--title", default=None, help="Custom sheet header title.")
    p_ds.add_argument("--tile-size", type=int, default=440)
    p_ds.add_argument("--zoom", type=float, default=2.0)
    p_ds.add_argument("--theme", choices=("dark", "light"), default="dark")
    p_ds.add_argument("--resample", choices=("nearest", "lanczos"), default="nearest")
    p_ds.add_argument("--json", action="store_true")
    p_ds.set_defaults(func=_cmd_detail_sheet)

    p_cm = sub.add_parser("color-match", help="Batch color-temperature & exposure alignment.")
    p_cm.add_argument("--in-dir", default=None, help="Input directory of images.")
    p_cm.add_argument("--inputs", default=None, help="Comma-separated input image paths.")
    p_cm.add_argument("--out-dir", required=True, help="Output directory.")
    p_cm.add_argument("--ref", default="auto", help="Reference image path or 'auto'.")
    p_cm.add_argument("--mode", choices=("series_wb", "same_sku"), default="series_wb")
    p_cm.add_argument("--strength", type=float, default=0.85)
    p_cm.add_argument("--max-l-shift", type=float, default=12.0)
    p_cm.add_argument("--max-ab-shift", type=float, default=10.0)
    p_cm.add_argument("--mask-dir", default=None)
    p_cm.add_argument("--lock-background", action="store_true")
    p_cm.add_argument("--sheet", action="store_true", help="Emit 2xN before/after consistency sheet.")
    p_cm.add_argument("--json", action="store_true")
    p_cm.set_defaults(func=_cmd_color_match)

    p_ep = sub.add_parser("export-pack", help="Multi-platform e-commerce export, QC, HTML report & ZIP.")
    p_ep.add_argument("inputs", nargs="+", help="One or more image files or directories.")
    p_ep.add_argument("--out-dir", required=True, help="Output directory.")
    p_ep.add_argument("--platforms", default=None, help="Comma-separated platform names.")
    p_ep.add_argument("--specs", default=None, help="Optional JSON file overriding/adding platform specs.")
    p_ep.add_argument("--mask-file", default=None, help="Mask file (single input only).")
    p_ep.add_argument("--mask-dir", default=None, help="Directory with matching masks (batch mode).")
    p_ep.add_argument("--white-bg-from-mask", action="store_true")
    p_ep.add_argument("--layout-mode", choices=("smart", "direct"), default="smart")
    p_ep.add_argument("--ai-badge", action="store_true", help="Add visual badge and implicit AIGC metadata.")
    p_ep.add_argument("--ai-badge-text", default="AI-Assisted")
    p_ep.add_argument("--zip", action="store_true", help="Package outputs into delivery_pack.zip.")
    p_ep.add_argument("--allow-qc-fail", action="store_true", help="Return exit code 0 even when QC alerts occur.")
    p_ep.add_argument("--json", action="store_true")
    p_ep.set_defaults(func=_cmd_export_pack)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ProtectedPathError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 4
    except FidelityError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 5
    except ConfigError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
