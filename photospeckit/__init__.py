"""PhotoSpecKit: Pure-math apparel & e-commerce photo specification toolkit.

Zero GPU, zero diffusion model, zero OpenCV runtime — built solely on NumPy and Pillow:
  - recolor      : Texture-preserving multi-color SKU recoloring in CIE Lab space
  - detail_sheet : 200% auto-located detail inspection & SKU comparison sheets
  - color_match  : Batch color-temperature & exposure alignment with CIEDE2000 metrics
  - export_pack  : Multi-platform spec exporter with Q95->Q60 search, QC, HTML report & ZIP
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

__version__ = "1.0.0"
__all__ = [
    "__version__",
    "PhotoSpecError",
    "ConfigError",
    "FidelityError",
    "ProtectedPathError",
    "assert_output_dir_safe",
]


class PhotoSpecError(RuntimeError):
    """Base error for PhotoSpecKit operations."""


class ConfigError(PhotoSpecError):
    """Raised on invalid parameters, colors, masks, specs, or missing inputs."""


class FidelityError(PhotoSpecError):
    """Raised when a strict quality/fidelity gate fails."""


class ProtectedPathError(PhotoSpecError):
    """Raised when an operation would overwrite source inputs or unsafe paths."""


def assert_output_dir_safe(
    out_dir: str | Path,
    input_paths: Sequence[str | Path] | None = None,
) -> Path:
    """Resolve out_dir and refuse writing directly into any source input's parent folder."""
    resolved_out = Path(os.path.realpath(os.path.abspath(str(out_dir))))
    if input_paths:
        for raw_in in input_paths:
            inp = Path(os.path.realpath(os.path.abspath(str(raw_in))))
            if resolved_out == inp:
                raise ProtectedPathError(f"Output directory equals input file path: {resolved_out}")
            if inp.is_file() and resolved_out == inp.parent:
                raise ProtectedPathError(
                    f"Output directory must not match input directory: {resolved_out}"
                )
    return resolved_out
