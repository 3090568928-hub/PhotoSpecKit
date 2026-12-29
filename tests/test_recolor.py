"""Offline unit tests for photospeckit.recolor."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from photospeckit import ConfigError, ProtectedPathError
from photospeckit._math import lab_to_srgb_u8, srgb_u8_to_lab
from photospeckit.recolor import (
    hex_to_lab_f32,
    parse_hex_color,
    parse_hex_color_list,
    recolor_garment,
    recolor_image_batch,
)


def _make_synthetic_garment(w: int = 160, h: int = 160) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:h, 0:w]
    bg = np.full((h, w, 3), 240, dtype=np.uint8)
    alpha = np.zeros((h, w), dtype=np.float32)

    fg_box = (yy >= 24) & (yy < h - 24) & (xx >= 32) & (xx < w - 32)
    alpha[fg_box] = 1.0

    # Textured gray-blue fabric with smooth fold shading + fine weave noise
    shade = 12.0 * np.sin(xx / 9.0) + 8.0 * np.cos(yy / 11.0)
    weave = rng.normal(0.0, 5.0, size=(h, w))
    r = np.clip(115 + shade + weave, 20, 235)
    g = np.clip(130 + shade + weave, 20, 235)
    b = np.clip(150 + shade + weave, 20, 235)
    rgb = bg.copy()
    rgb[fg_box, 0] = r[fg_box].astype(np.uint8)
    rgb[fg_box, 1] = g[fg_box].astype(np.uint8)
    rgb[fg_box, 2] = b[fg_box].astype(np.uint8)
    return rgb, alpha


class TestRecolor(unittest.TestCase):
    def test_parse_hex_color_and_dedupe(self) -> None:
        self.assertEqual(parse_hex_color("2b4c7e"), ("#2B4C7E", (43, 76, 126)))
        self.assertEqual(
            parse_hex_color_list(colors="#aa1122, #AA1122, 334455"),
            [("#AA1122", (170, 17, 34)), ("#334455", (51, 68, 85))],
        )
        with self.assertRaises(ConfigError):
            parse_hex_color("#12345")

    def test_lab_roundtrip_accuracy(self) -> None:
        colors = np.array([[[0, 0, 0], [255, 255, 255], [180, 70, 90], [40, 120, 200]]], dtype=np.uint8)
        rt = lab_to_srgb_u8(srgb_u8_to_lab(colors))
        self.assertLessEqual(int(np.max(np.abs(rt.astype(np.int16) - colors.astype(np.int16)))), 1)

    def test_strength_zero_is_exact_identity(self) -> None:
        rgb, alpha = _make_synthetic_garment()
        out, metrics = recolor_garment(rgb, alpha, "#8B3A3A", strength=0.0)
        self.assertEqual(int(np.max(np.abs(out.astype(np.int16) - rgb.astype(np.int16)))), 0)
        self.assertEqual(metrics["bg_max_abs_diff"], 0)
        self.assertTrue(metrics["passed"])

    def test_recolor_locks_background_and_preserves_texture(self) -> None:
        rgb, alpha = _make_synthetic_garment()
        out, metrics = recolor_garment(rgb, alpha, "#8B3A3A", strength=1.0)
        bg = alpha <= 0.02
        self.assertEqual(int(np.max(np.abs(out[bg].astype(np.int16) - rgb[bg].astype(np.int16)))), 0)
        self.assertEqual(metrics["bg_max_abs_diff"], 0)
        self.assertGreaterEqual(metrics["hf_corr"], 0.95)
        self.assertLess(metrics["delta_e_after"], metrics["delta_e_before"])
        self.assertTrue(metrics["passed"])

    def test_low_sat_white_print_is_protected(self) -> None:
        rgb, alpha = _make_synthetic_garment()
        # Paint saturated blue garment body with a bright white logo patch
        fg = alpha > 0.5
        rgb[fg] = np.clip(rgb[fg].astype(np.int16) + np.array([-60, -20, 50]), 0, 255).astype(np.uint8)
        rgb[65:95, 65:95] = (248, 248, 248)
        out, metrics = recolor_garment(rgb, alpha, "#B03030", protect_low_sat_threshold=0.18)
        logo_diff = np.mean(np.abs(out[72:88, 72:88].astype(np.float32) - rgb[72:88, 72:88].astype(np.float32)))
        self.assertLess(float(logo_diff), 10.0)
        self.assertGreater(metrics["protected_pixels"], 100)

    def test_out_of_gamut_saturated_target_stays_finite(self) -> None:
        rgb, alpha = _make_synthetic_garment()
        out, metrics = recolor_garment(rgb, alpha, "#00FFAA", strength=1.0, preserve_luminance=True)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(metrics["bg_max_abs_diff"], 0)
        tgt = hex_to_lab_f32("#00FFAA")
        self.assertTrue(np.all(np.isfinite(tgt)))

    def test_recolor_batch_with_compare_sheet(self) -> None:
        rgb, alpha = _make_synthetic_garment()
        rgba = np.dstack([rgb, np.clip(np.rint(alpha * 255), 0, 255).astype(np.uint8)])
        with tempfile.TemporaryDirectory() as td:
            in_dir = Path(td) / "in"
            out_dir = Path(td) / "out"
            in_dir.mkdir()
            inp = in_dir / "garment.png"
            Image.fromarray(rgba, mode="RGBA").save(inp, format="PNG")
            rep = recolor_image_batch(
                inp,
                "#2B4C7E,#7A3E48",
                out_dir,
                alpha_from_input=True,
                with_detail_sheet=True,
                tile_size=160,
            )
            self.assertTrue(rep["all_passed"])
            self.assertEqual(len(rep["skus"]), 2)
            self.assertTrue(Path(rep["compare_sheet"]).is_file())
            self.assertTrue(Path(rep["report_path"]).is_file())

    def test_recolor_batch_refuses_same_directory(self) -> None:
        rgb, alpha = _make_synthetic_garment(64, 64)
        rgba = np.dstack([rgb, np.clip(np.rint(alpha * 255), 0, 255).astype(np.uint8)])
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "g.png"
            Image.fromarray(rgba, mode="RGBA").save(inp, format="PNG")
            with self.assertRaises(ProtectedPathError):
                recolor_image_batch(inp, "#2B4C7E", Path(td), alpha_from_input=True)


if __name__ == "__main__":
    unittest.main()
