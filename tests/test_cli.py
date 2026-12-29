"""Offline CLI smoke & exit-code tests for photospeckit.cli."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
from PIL import Image

from photospeckit import __version__
from photospeckit.cli import main


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            rc = main(argv)
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 1
    return rc, out.getvalue(), err.getvalue()


def _write_rgba_sample(path: Path, color: tuple[int, int, int] = (110, 125, 145)) -> None:
    rgb = np.full((180, 160, 3), 240, dtype=np.uint8)
    alpha = np.zeros((180, 160), dtype=np.uint8)
    rgb[30:150, 30:130] = color
    alpha[30:150, 30:130] = 255
    Image.fromarray(np.dstack([rgb, alpha]), mode="RGBA").save(path, format="PNG")


class TestCLI(unittest.TestCase):
    def test_version_and_presets(self) -> None:
        rc, out, _ = _run_cli(["--version"])
        self.assertEqual(rc, 0)
        self.assertIn(__version__, out)

        rc, out, _ = _run_cli(["presets"])
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertTrue(data["ok"])
        self.assertEqual(len(data["platforms"]), 5)

    def test_recolor_cli_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            in_dir = Path(td) / "in"
            out_dir = Path(td) / "out"
            in_dir.mkdir()
            src = in_dir / "item.png"
            _write_rgba_sample(src)
            rc, out, _ = _run_cli(
                ["recolor", str(src), "--colors", "#2B4C7E,#7C3AED", "--alpha-from-input", "--out-dir", str(out_dir), "--json"]
            )
            self.assertEqual(rc, 0)
            rep = json.loads(out)
            self.assertTrue(rep["all_passed"])
            self.assertEqual(len(rep["skus"]), 2)

    def test_detail_sheet_cli_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            in_dir = Path(td) / "in"
            out_dir = Path(td) / "out"
            in_dir.mkdir()
            src = in_dir / "item.png"
            dst = out_dir / "sheet.png"
            _write_rgba_sample(src)
            rc, out, _ = _run_cli(["detail-sheet", str(src), "--out", str(dst), "--tile-size", "160", "--json"])
            self.assertEqual(rc, 0)
            self.assertTrue(dst.is_file())
            self.assertTrue(json.loads(out)["ok"])

    def test_color_match_and_export_pack_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            in_dir = Path(td) / "in"
            cm_out = Path(td) / "cm"
            ep_out = Path(td) / "ep"
            in_dir.mkdir()
            _write_rgba_sample(in_dir / "f1.png", (120, 125, 130))
            _write_rgba_sample(in_dir / "f2.png", (105, 108, 118))

            rc1, out1, _ = _run_cli(["color-match", "--in-dir", str(in_dir), "--out-dir", str(cm_out), "--sheet", "--json"])
            self.assertEqual(rc1, 0)
            self.assertTrue(json.loads(out1)["ok"])

            rc2, out2, _ = _run_cli(
                ["export-pack", str(in_dir / "f1.png"), "--platforms", "main_1x1,detail_790", "--out-dir", str(ep_out), "--zip", "--json"]
            )
            self.assertEqual(rc2, 0)
            rep2 = json.loads(out2)
            self.assertTrue(rep2["summary"]["all_passed"])
            self.assertTrue(Path(rep2["zip_path"]).is_file())

    def test_cli_error_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "item.png"
            _write_rgba_sample(src)
            # Protected path (out_dir == input dir) -> exit 4
            rc4, _, err4 = _run_cli(["recolor", str(src), "--colors", "#2B4C7E", "--alpha-from-input", "--out-dir", str(td)])
            self.assertEqual(rc4, 4)
            self.assertIn("error", err4)
            # Invalid color -> exit 2
            rc2, _, err2 = _run_cli(["recolor", str(src), "--colors", "not-a-color", "--alpha-from-input", "--out-dir", str(Path(td) / "o")])
            self.assertEqual(rc2, 2)
            self.assertIn("error", err2)


if __name__ == "__main__":
    unittest.main()
