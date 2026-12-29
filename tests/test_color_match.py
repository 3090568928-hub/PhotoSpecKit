"""Offline unit tests for photospeckit.color_match."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from photospeckit import ConfigError, ProtectedPathError
from photospeckit._math import delta_e_2000, lab_to_srgb_u8, srgb_u8_to_lab
from photospeckit.color_match import (
    extract_color_profile,
    match_batch,
    match_image_to_profile,
    select_auto_reference,
)


def _make_studio_frame(
    dL: float = 0.0,
    da: float = 0.0,
    db: float = 0.0,
    garment_rgb: tuple[int, int, int] = (140, 145, 150),
    w: int = 128,
    h: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    rgb = np.full((h, w, 3), 210, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.float32)
    rgb[28:100, 32:96] = garment_rgb
    mask[28:100, 32:96] = 1.0
    if dL != 0.0 or da != 0.0 or db != 0.0:
        lab = srgb_u8_to_lab(rgb)
        lab[..., 0] = np.clip(lab[..., 0] + dL, 0.0, 100.0)
        lab[..., 1] = np.clip(lab[..., 1] + da, -128.0, 127.0)
        lab[..., 2] = np.clip(lab[..., 2] + db, -128.0, 127.0)
        rgb = lab_to_srgb_u8(lab)
    return rgb, mask


class TestColorMatch(unittest.TestCase):
    def test_ciede2000_sharma_reference(self) -> None:
        # Sharma et al. (2005) pair 1: expected ~2.0425
        val = delta_e_2000((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485))
        self.assertAlmostEqual(val, 2.0425, places=3)

    def test_strength_zero_exact_identity(self) -> None:
        ref_rgb, _ = _make_studio_frame()
        drifted, _ = _make_studio_frame(dL=-8.0, da=4.0, db=6.0)
        ref_prof = extract_color_profile(ref_rgb)
        out, info = match_image_to_profile(drifted, ref_prof, strength=0.0)
        self.assertEqual(info["max_abs_diff_all"], 0)
        self.assertEqual(int(np.max(np.abs(out.astype(np.int16) - drifted.astype(np.int16)))), 0)

    def test_auto_reference_prefers_balanced_neutral_frame(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            balanced, _ = _make_studio_frame(dL=-22.0, da=0.0, db=0.0)
            warm_over, _ = _make_studio_frame(dL=18.0, da=6.0, db=14.0)
            cool_dark, _ = _make_studio_frame(dL=-35.0, da=-3.0, db=-12.0)
            p_bal = d / "balanced.png"
            p_warm = d / "warm.png"
            p_cool = d / "cool.png"
            Image.fromarray(balanced).save(p_bal)
            Image.fromarray(warm_over).save(p_warm)
            Image.fromarray(cool_dark).save(p_cool)
            _, picked, _ = select_auto_reference([p_warm, p_bal, p_cool])
            self.assertEqual(picked.name, "balanced.png")

    def test_series_wb_reduces_drift_without_cross_coloring_hues(self) -> None:
        ref_rgb, _ = _make_studio_frame(garment_rgb=(135, 135, 135))
        red_drifted, _ = _make_studio_frame(dL=-5.0, da=2.5, db=6.0, garment_rgb=(185, 50, 55))
        ref_prof = extract_color_profile(ref_rgb)
        out, info = match_image_to_profile(red_drifted, ref_prof, mode="series_wb", strength=0.9)
        self.assertLess(info["after_delta_e00"], info["before_delta_e00"] * 0.3)
        # Red garment must remain strongly red (R >> G, B)
        center = out[64, 64].astype(np.int16)
        self.assertGreater(int(center[0] - center[1]), 60)
        self.assertGreater(int(center[0] - center[2]), 60)

    def test_same_sku_converges_and_highlight_rolloff_prevents_blowout(self) -> None:
        ref_rgb, _ = _make_studio_frame(garment_rgb=(120, 140, 165))
        dark_rgb, _ = _make_studio_frame(dL=-9.0, da=4.0, db=5.0, garment_rgb=(120, 140, 165))
        # Add bright studio highlights that should not slam into 255
        dark_rgb[0:16, 0:16] = (248, 248, 248)
        ref_prof = extract_color_profile(ref_rgb)
        out, info = match_image_to_profile(dark_rgb, ref_prof, mode="same_sku", strength=0.9)
        self.assertLess(info["after_delta_e00"], info["before_delta_e00"] * 0.35)
        self.assertEqual(info["highlight_clip_after_pct"], 0.0)
        self.assertLess(int(out[4, 4].max()), 255)

    def test_mask_background_hard_lock(self) -> None:
        ref_rgb, mask = _make_studio_frame()
        drifted, _ = _make_studio_frame(dL=-8.0, da=4.0, db=6.0)
        ref_prof = extract_color_profile(ref_rgb, mask=mask)
        out, info = match_image_to_profile(drifted, ref_prof, mode="same_sku", mask=mask, lock_background=True)
        bg = mask <= 0.02
        self.assertEqual(info["max_abs_diff_bg"], 0)
        self.assertEqual(int(np.max(np.abs(out[bg].astype(np.int16) - drifted[bg].astype(np.int16)))), 0)

    def test_match_batch_sheet_and_overwrite_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            in_dir = Path(td) / "in"
            out_dir = Path(td) / "out"
            in_dir.mkdir()
            for name, dL, da, db in (
                ("a_ref.png", 0.0, 0.0, 0.0),
                ("b_warm.png", -6.0, 3.0, 6.0),
                ("c_cool.png", 6.0, -2.5, -5.5),
            ):
                rgb, _ = _make_studio_frame(dL=dL, da=da, db=db)
                Image.fromarray(rgb).save(in_dir / name)

            with self.assertRaises(ProtectedPathError):
                match_batch(in_dir=in_dir, out_dir=in_dir)

            rep = match_batch(in_dir=in_dir, out_dir=out_dir, ref="auto", mode="same_sku", sheet=True)
            self.assertTrue(rep["ok"])
            self.assertGreater(rep["summary"]["variance_reduction_pct"], 75.0)
            self.assertTrue(Path(rep["sheet_path"]).is_file())
            with self.assertRaises(ConfigError):
                match_batch(in_dir=in_dir, out_dir=out_dir, mode="invalid")


if __name__ == "__main__":
    unittest.main()
