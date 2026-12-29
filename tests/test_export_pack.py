"""Offline unit tests for photospeckit.export_pack."""

from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from photospeckit import ConfigError
from photospeckit.export_pack import (
    BUILTIN_PLATFORM_SPECS,
    adapt_image_to_spec,
    check_white_bg_corners,
    encode_with_binary_search,
    export_delivery_pack,
    load_platform_specs,
    read_ai_compliance_metadata,
)


def _make_product_rgba(w: int = 400, h: int = 500) -> tuple[Image.Image, Image.Image]:
    rgb = np.full((h, w, 3), 246, dtype=np.uint8)
    alpha = np.zeros((h, w), dtype=np.uint8)
    rgb[70:430, 100:300] = (65, 95, 130)
    alpha[70:430, 100:300] = 255
    rgba = np.dstack([rgb, alpha])
    return Image.fromarray(rgba, mode="RGBA"), Image.fromarray(alpha, mode="L")


class TestExportPack(unittest.TestCase):
    def test_builtin_five_presets_loaded(self) -> None:
        self.assertEqual(len(BUILTIN_PLATFORM_SPECS), 5)
        self.assertEqual(
            set(BUILTIN_PLATFORM_SPECS.keys()),
            {"main_1x1", "main_3x4", "white_bg_1x1", "feed_3x4", "detail_790"},
        )

    def test_custom_specs_override_and_add(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "specs.json"
            sp.write_text(
                json.dumps(
                    {
                        "main_1x1": {"max_kb": 300},
                        "custom_webp": {
                            "label": "Custom WebP",
                            "mode": "fixed",
                            "width": 640,
                            "height": 360,
                            "format": "WEBP",
                            "max_kb": 200,
                            "safe_margin_pct": 3.0,
                            "require_white_bg": False,
                        },
                    }
                ),
                encoding="utf-8",
            )
            specs = load_platform_specs(specs_file=sp, selected_platforms=["main_1x1", "custom_webp"])
            self.assertEqual(specs["main_1x1"]["max_kb"], 300.0)
            self.assertEqual(specs["custom_webp"]["format"], "WEBP")
            self.assertEqual(specs["custom_webp"]["ext"], ".webp")
            with self.assertRaises(ConfigError):
                load_platform_specs(selected_platforms=["nonexistent"])

    def test_smart_layout_preserves_aspect_ratio_and_margins(self) -> None:
        im, mask_im = _make_product_rgba()
        alpha = np.array(mask_im, dtype=np.float32) / 255.0
        spec = BUILTIN_PLATFORM_SPECS["white_bg_1x1"]
        res = adapt_image_to_spec(im, spec, alpha=alpha, layout_mode="smart", white_bg_from_mask=True)
        self.assertEqual(res["canvas_wh"], [800, 800])
        self.assertLess(res["aspect_ratio_distortion"], 0.015)
        self.assertFalse(res["subject_clipped"])
        self.assertTrue(res["white_bg_composited"])

    def test_binary_search_respects_max_kb(self) -> None:
        rng = np.random.default_rng(123)
        yy, xx = np.mgrid[0:800, 0:800]
        base = (
            120.0
            + 45.0 * np.sin(xx / 18.0)
            + 45.0 * np.cos(yy / 22.0)
            + rng.normal(0.0, 14.0, size=(800, 800))
        )
        img_arr = np.stack(
            [
                np.clip(base, 0, 255),
                np.clip(base * 0.92 + 12.0 * np.sin((xx + yy) / 15.0), 0, 255),
                np.clip(base * 0.85 + 18.0 * np.cos((xx - yy) / 17.0), 0, 255),
            ],
            axis=-1,
        ).astype(np.uint8)
        textured = Image.fromarray(img_arr, mode="RGB")
        # Ensure Q95 exceeds limit so binary search actually searches below 95
        data_max, _, _, _, _ = encode_with_binary_search(textured, "JPEG", max_kb=10000.0, q_max=95)
        self.assertGreater(len(data_max), 220 * 1024)
        data, q, sub, steps, warn = encode_with_binary_search(textured, "JPEG", max_kb=220.0)
        self.assertIsNone(warn)
        self.assertLessEqual(len(data), 220 * 1024)
        self.assertIsNotNone(q)
        self.assertLess(q, 95)
        self.assertIn(sub, (0, 2))
        self.assertGreaterEqual(steps, 3)

    def test_white_bg_corner_qc_detects_nonwhite(self) -> None:
        dark_corners = np.full((120, 120, 3), 210, dtype=np.uint8)
        fail = check_white_bg_corners(dark_corners, require_white_bg=True, min_rgb=250.0)
        self.assertFalse(fail["passed"])
        self.assertEqual(len(fail["failing_corners"]), 4)
        skip = check_white_bg_corners(dark_corners, require_white_bg=False)
        self.assertTrue(skip["passed"])
        self.assertTrue(skip["skipped"])

    def test_export_pack_ai_badge_offline_html_and_zip(self) -> None:
        im, mask_im = _make_product_rgba()
        with tempfile.TemporaryDirectory() as td:
            in_dir = Path(td) / "in"
            out_dir = Path(td) / "out"
            in_dir.mkdir()
            src_p = in_dir / "item.png"
            msk_p = in_dir / "item_mask.png"
            im.save(src_p, format="PNG")
            mask_im.save(msk_p, format="PNG")

            rep = export_delivery_pack(
                [src_p],
                out_dir,
                platforms=["main_1x1", "white_bg_1x1", "detail_790"],
                mask_file=msk_p,
                white_bg_from_mask=True,
                ai_badge=True,
                ai_badge_text="AI-Assisted",
                make_zip=True,
            )
            self.assertTrue(rep["summary"]["all_passed"])
            self.assertEqual(rep["summary"]["total_items"], 3)
            for item in rep["items"]:
                self.assertTrue(item["ai_metadata_verified"])
                meta = read_ai_compliance_metadata(item["path"])
                self.assertEqual(meta["AIGC"]["ContentProducer"], "PhotoSpecKit")

            html_txt = Path(rep["html_path"]).read_text(encoding="utf-8")
            self.assertNotIn("http://", html_txt)
            self.assertNotIn("https://", html_txt)
            self.assertIn("data:image/jpeg;base64,", html_txt)

            zip_p = Path(rep["zip_path"])
            self.assertTrue(zip_p.is_file())
            with zipfile.ZipFile(zip_p, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("manifest.json", names)
                self.assertIn("delivery_report.html", names)

    def test_export_pack_png_metadata_roundtrip(self) -> None:
        im, mask_im = _make_product_rgba(240, 240)
        with tempfile.TemporaryDirectory() as td:
            in_dir = Path(td) / "in"
            out_dir = Path(td) / "out"
            in_dir.mkdir()
            src_p = in_dir / "tee.png"
            msk_p = in_dir / "tee_mask.png"
            spec_p = in_dir / "png_spec.json"
            im.save(src_p)
            mask_im.save(msk_p)
            spec_p.write_text(
                json.dumps(
                    {
                        "png_preview": {
                            "label": "PNG Preview",
                            "mode": "fixed",
                            "width": 300,
                            "height": 300,
                            "format": "PNG",
                            "max_kb": 500,
                            "safe_margin_pct": 4.0,
                            "require_white_bg": False,
                        }
                    }
                ),
                encoding="utf-8",
            )
            rep = export_delivery_pack(
                [src_p],
                out_dir,
                platforms=["png_preview"],
                specs_file=spec_p,
                mask_file=msk_p,
                ai_badge=True,
                ai_badge_text="AI-Tag",
            )
            self.assertTrue(rep["summary"]["all_passed"])
            self.assertTrue(rep["items"][0]["ai_metadata_verified"])


if __name__ == "__main__":
    unittest.main()
