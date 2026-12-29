"""Offline unit tests for photospeckit.detail_sheet."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from photospeckit import ConfigError, ProtectedPathError
from photospeckit.detail_sheet import (
    locate_detail_regions,
    render_detail_sheet_2x2,
    render_sku_comparison_sheet,
    save_detail_sheet_file,
)


def _make_garment_sample(w: int = 240, h: int = 280) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    rgb = np.full((h, w, 3), 242, dtype=np.uint8)
    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[30:250, 50:190] = 1.0
    tex = rng.integers(85, 135, size=(220, 140), dtype=np.uint8)
    rgb[30:250, 50:190, 0] = tex
    rgb[30:250, 50:190, 1] = np.clip(tex + 15, 0, 255)
    rgb[30:250, 50:190, 2] = np.clip(tex + 30, 0, 255)
    # High-contrast chest pattern
    rgb[90:130, 80:160:4] = (230, 230, 230)
    rgb[90:130, 82:160:4] = (30, 30, 40)
    return rgb, alpha


class TestDetailSheet(unittest.TestCase):
    def test_locate_four_in_bounds_regions(self) -> None:
        rgb, alpha = _make_garment_sample()
        regs = locate_detail_regions(rgb, alpha, crop_size=64)
        self.assertEqual(len(regs), 4)
        ids = {r["id"] for r in regs}
        self.assertEqual(ids, {"collar", "chest_texture", "waist_edge", "hem_stitch"})
        for r in regs:
            self.assertGreaterEqual(r["x"], 0)
            self.assertGreaterEqual(r["y"], 0)
            self.assertLessEqual(r["x"] + r["w"], rgb.shape[1])
            self.assertLessEqual(r["y"] + r["h"], rgb.shape[0])

    def test_render_detail_sheet_dark_and_light(self) -> None:
        rgb, alpha = _make_garment_sample()
        for theme in ("dark", "light"):
            im, meta = render_detail_sheet_2x2(rgb, alpha, tile_size=160, theme=theme, zoom=2.0)
            self.assertEqual(im.mode, "RGB")
            self.assertEqual(meta["mode"], "grid_2x2")
            self.assertEqual(meta["theme"], theme)
            self.assertEqual(len(meta["regions"]), 4)
            self.assertEqual(list(im.size), meta["canvas_wh"])

    def test_render_sku_comparison_sheet(self) -> None:
        rgb, alpha = _make_garment_sample()
        skus = [
            {"label": "Original", "rgb": rgb, "hex": None, "metrics": None},
            {
                "label": "#2B4C7E",
                "rgb": np.clip(rgb.astype(np.int16) + np.array([-20, -5, 25]), 0, 255).astype(np.uint8),
                "hex": "#2B4C7E",
                "metrics": {"hf_corr": 0.9921, "delta_e_after": 1.15, "bg_max_abs_diff": 0, "passed": True},
            },
        ]
        im, meta = render_sku_comparison_sheet(skus, alpha, tile_size=160, resample="lanczos")
        self.assertEqual(meta["sku_count"], 2)
        self.assertEqual(meta["resample"], "lanczos")
        self.assertGreater(im.width, 320)

    def test_invalid_render_options_raise_config_error(self) -> None:
        rgb, alpha = _make_garment_sample()
        with self.assertRaises(ConfigError):
            render_detail_sheet_2x2(rgb, alpha, theme="sepia")
        with self.assertRaises(ConfigError):
            render_detail_sheet_2x2(rgb, alpha, tile_size=64)
        with self.assertRaises(ConfigError):
            render_detail_sheet_2x2(rgb, alpha, resample="cubic")

    def test_save_detail_sheet_refuses_input_dir(self) -> None:
        rgb, alpha = _make_garment_sample()
        im, _ = render_detail_sheet_2x2(rgb, alpha, tile_size=128)
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "src.png"
            Image.fromarray(rgb, mode="RGB").save(inp, format="PNG")
            with self.assertRaises(ProtectedPathError):
                save_detail_sheet_file(im, Path(td) / "out.png", input_paths=[inp])


if __name__ == "__main__":
    unittest.main()
