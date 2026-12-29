"""Pure NumPy + Pillow color science, morphology, filtering, and cross-platform IO helpers."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageFont

from . import ConfigError

# IEC 61966-2-1 sRGB <-> CIE XYZ (D65) matrices
_M_RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float32,
)
_M_XYZ_TO_RGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ],
    dtype=np.float32,
)
_D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)
_LAB_DELTA = np.float32(6.0 / 29.0)
_LAB_DELTA2 = np.float32(_LAB_DELTA * _LAB_DELTA)
_LAB_DELTA3 = np.float32(_LAB_DELTA * _LAB_DELTA * _LAB_DELTA)
_LAB_INV_FACTOR = np.float32(1.0 / (3.0 * _LAB_DELTA2))
_LAB_OFFSET = np.float32(4.0 / 29.0)


# ---------------------------------------------------------------------------
# Color space conversions (floating-point CIE Lab D65)
# ---------------------------------------------------------------------------

def srgb_f32_to_lab(rgb_f32: np.ndarray) -> np.ndarray:
    """Convert float32 sRGB array in [0, 1] with last axis=3 to CIE Lab (D65)."""
    srgb = np.clip(np.asarray(rgb_f32, dtype=np.float32), 0.0, 1.0)
    lin = np.where(
        srgb <= np.float32(0.04045),
        srgb / np.float32(12.92),
        np.power((srgb + np.float32(0.055)) / np.float32(1.055), np.float32(2.4)),
    )
    xyz = np.matmul(lin, _M_RGB_TO_XYZ.T) / _D65_WHITE
    f = np.where(
        xyz > _LAB_DELTA3,
        np.cbrt(np.maximum(xyz, np.float32(0.0))),
        xyz * _LAB_INV_FACTOR + _LAB_OFFSET,
    )
    L = np.float32(116.0) * f[..., 1] - np.float32(16.0)
    a = np.float32(500.0) * (f[..., 0] - f[..., 1])
    b = np.float32(200.0) * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1).astype(np.float32)


def srgb_u8_to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB array (last axis=3) to float32 CIE Lab (D65)."""
    return srgb_f32_to_lab(np.asarray(rgb_u8, dtype=np.float32) / np.float32(255.0))


def lab_to_linear_srgb(
    L: np.ndarray, a: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized CIE Lab (D65) -> linear sRGB channels."""
    L_f = np.asarray(L, dtype=np.float32)
    a_f = np.asarray(a, dtype=np.float32)
    b_f = np.asarray(b, dtype=np.float32)
    fy = (L_f + np.float32(16.0)) / np.float32(116.0)
    fx = fy + a_f / np.float32(500.0)
    fz = fy - b_f / np.float32(200.0)

    def _f_inv(t: np.ndarray) -> np.ndarray:
        return np.where(t > _LAB_DELTA, t * t * t, np.float32(3.0) * _LAB_DELTA2 * (t - _LAB_OFFSET))

    x = np.float32(0.95047) * _f_inv(fx)
    y = np.float32(1.00000) * _f_inv(fy)
    z = np.float32(1.08883) * _f_inv(fz)

    r_lin = np.float32(3.2404542) * x - np.float32(1.5371385) * y - np.float32(0.4985314) * z
    g_lin = np.float32(-0.9692660) * x + np.float32(1.8760108) * y + np.float32(0.0415560) * z
    b_lin = np.float32(0.0556434) * x - np.float32(0.2040259) * y + np.float32(1.0572252) * z
    return r_lin, g_lin, b_lin


def linear_to_srgb(c_lin: np.ndarray) -> np.ndarray:
    c = np.clip(c_lin, np.float32(0.0), np.float32(1.0))
    return np.where(
        c <= np.float32(0.0031308),
        np.float32(12.92) * c,
        np.float32(1.055) * np.power(np.maximum(c, np.float32(0.0)), np.float32(1.0 / 2.4))
        - np.float32(0.055),
    )


def lab_to_srgb_f32(lab: np.ndarray) -> np.ndarray:
    """Convert CIE Lab (D65) array (last axis=3) to gamut-clamped float32 sRGB [0, 1]."""
    arr = np.asarray(lab, dtype=np.float32)
    r_lin, g_lin, b_lin = lab_to_linear_srgb(arr[..., 0], arr[..., 1], arr[..., 2])
    out = np.stack([linear_to_srgb(r_lin), linear_to_srgb(g_lin), linear_to_srgb(b_lin)], axis=-1)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def lab_to_srgb_u8(lab: np.ndarray) -> np.ndarray:
    """Convert CIE Lab (D65) array (last axis=3) to gamut-clamped uint8 sRGB."""
    return np.clip(np.rint(lab_to_srgb_f32(lab) * 255.0), 0.0, 255.0).astype(np.uint8)


def delta_e_2000(lab1: Sequence[float] | np.ndarray, lab2: Sequence[float] | np.ndarray) -> float:
    """Exact CIEDE2000 color difference between two Lab triples (Sharma et al. 2005)."""
    L1, a1, b1 = float(lab1[0]), float(lab1[1]), float(lab1[2])
    L2, a2, b2 = float(lab2[0]), float(lab2[1]), float(lab2[2])

    C1 = math.hypot(a1, b1)
    C2 = math.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - math.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = math.hypot(a1p, b1)
    C2p = math.hypot(a2p, b2)

    def _hp(ap: float, b: float) -> float:
        if ap == 0.0 and b == 0.0:
            return 0.0
        ang = math.degrees(math.atan2(b, ap))
        return ang + 360.0 if ang < 0.0 else ang

    h1p = _hp(a1p, b1)
    h2p = _hp(a2p, b2)

    dLp = L2 - L1
    dCp = C2p - C1p
    if C1p * C2p == 0.0:
        dhp = 0.0
    else:
        diff = h2p - h1p
        if abs(diff) <= 180.0:
            dhp = diff
        elif diff > 180.0:
            dhp = diff - 360.0
        else:
            dhp = diff + 360.0
    dHp = 2.0 * math.sqrt(C1p * C2p) * math.sin(math.radians(0.5 * dhp))

    Lp_bar = 0.5 * (L1 + L2)
    Cp_bar = 0.5 * (C1p + C2p)
    if C1p * C2p == 0.0:
        hp_bar = h1p + h2p
    else:
        s_diff = abs(h1p - h2p)
        if s_diff <= 180.0:
            hp_bar = 0.5 * (h1p + h2p)
        elif (h1p + h2p) < 360.0:
            hp_bar = 0.5 * (h1p + h2p + 360.0)
        else:
            hp_bar = 0.5 * (h1p + h2p - 360.0)

    T = (
        1.0
        - 0.17 * math.cos(math.radians(hp_bar - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * hp_bar))
        + 0.32 * math.cos(math.radians(3.0 * hp_bar + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * hp_bar - 63.0))
    )
    dTheta = 30.0 * math.exp(-(((hp_bar - 275.0) / 25.0) ** 2))
    Cp_bar7 = Cp_bar ** 7
    RC = 2.0 * math.sqrt(Cp_bar7 / (Cp_bar7 + 25.0 ** 7))
    SL = 1.0 + (0.015 * (Lp_bar - 50.0) ** 2) / math.sqrt(20.0 + (Lp_bar - 50.0) ** 2)
    SC = 1.0 + 0.045 * Cp_bar
    SH = 1.0 + 0.015 * Cp_bar * T
    RT = -math.sin(math.radians(2.0 * dTheta)) * RC

    return float(
        math.sqrt(
            (dLp / SL) ** 2
            + (dCp / SC) ** 2
            + (dHp / SH) ** 2
            + RT * (dCp / SC) * (dHp / SH)
        )
    )


# ---------------------------------------------------------------------------
# Pure NumPy image operators (zero OpenCV dependency)
# ---------------------------------------------------------------------------

def rgb_to_gray_f32(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert HxWx3 RGB array to BT.601 float32 grayscale luminance [0, 255]."""
    arr = np.asarray(rgb_u8, dtype=np.float32)
    return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]


def gaussian_blur_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Separable 2D Gaussian blur for float32 HxW arrays with edge-reflect padding."""
    src = np.asarray(arr, dtype=np.float32)
    if sigma <= 0.0 or src.ndim != 2 or min(src.shape) < 2:
        return src.copy()
    radius = max(1, int(math.ceil(3.0 * float(sigma))))
    xs = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(xs * xs) / np.float32(2.0 * sigma * sigma))
    kernel /= kernel.sum()

    def _convolve_1d(data: np.ndarray, axis: int) -> np.ndarray:
        pad_width = [(0, 0), (0, 0)]
        pad_width[axis] = (radius, radius)
        pad_mode = "reflect" if data.shape[axis] > radius else "edge"
        padded = np.pad(data, pad_width, mode=pad_mode)
        out = np.zeros_like(data, dtype=np.float32)
        n = data.shape[axis]
        for k_idx, w in enumerate(kernel):
            if axis == 0:
                out += w * padded[k_idx : k_idx + n, :]
            else:
                out += w * padded[:, k_idx : k_idx + n]
        return out

    tmp = _convolve_1d(src, axis=1)
    return _convolve_1d(tmp, axis=0)


def erode_binary_3x3(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """Pure NumPy 3x3 binary erosion."""
    out = np.asarray(mask, dtype=bool).copy()
    if out.ndim != 2 or iterations <= 0:
        return out
    H, W = out.shape
    for _ in range(iterations):
        if H < 3 or W < 3:
            out[:] = False
            break
        padded = np.pad(out, 1, mode="edge")
        eroded = (
            padded[0:H, 0:W]
            & padded[0:H, 1 : W + 1]
            & padded[0:H, 2 : W + 2]
            & padded[1 : H + 1, 0:W]
            & padded[1 : H + 1, 1 : W + 1]
            & padded[1 : H + 1, 2 : W + 2]
            & padded[2 : H + 2, 0:W]
            & padded[2 : H + 2, 1 : W + 1]
            & padded[2 : H + 2, 2 : W + 2]
        )
        out = eroded
    return out


def laplacian_var(gray: np.ndarray) -> float:
    """Compute variance of the 3x3 discrete Laplacian (pure NumPy float64)."""
    g = np.asarray(gray, dtype=np.float64)
    if g.ndim != 2 or g.shape[0] < 3 or g.shape[1] < 3:
        return 0.0
    lap = (
        g[:-2, 1:-1]
        + g[2:, 1:-1]
        + g[1:-1, :-2]
        + g[1:-1, 2:]
        - 4.0 * g[1:-1, 1:-1]
    )
    return float(np.var(lap))


def binary_edge_energy(fg_mask: np.ndarray) -> np.ndarray:
    """Compute 4-neighbor boundary energy map for a boolean foreground mask."""
    fg = np.asarray(fg_mask, dtype=bool)
    if fg.ndim != 2 or min(fg.shape) < 2:
        return np.zeros_like(fg, dtype=np.float32)
    padded = np.pad(fg, 1, mode="edge")
    edge = (
        (padded[1:-1, 1:-1] != padded[:-2, 1:-1])
        | (padded[1:-1, 1:-1] != padded[2:, 1:-1])
        | (padded[1:-1, 1:-1] != padded[1:-1, :-2])
        | (padded[1:-1, 1:-1] != padded[1:-1, 2:])
    )
    return edge.astype(np.float32)


def resize_float_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    """Bilinearly resize a float32 HxW mask in [0, 1] using Pillow float mode."""
    arr = np.asarray(mask, dtype=np.float32)
    pil_m = Image.fromarray(arr, mode="F")
    resized = pil_m.resize((int(width), int(height)), resample=Image.Resampling.BILINEAR)
    return np.clip(np.array(resized, dtype=np.float32), 0.0, 1.0)


def normalize_alpha(alpha: np.ndarray, expected_hw: tuple[int, int]) -> np.ndarray:
    """Normalize integer/float 2D or HxWx1 mask array into float32 [0, 1]."""
    arr = np.asarray(alpha)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2 or arr.shape != expected_hw:
        raise ConfigError(f"Mask shape {arr.shape} does not match image shape {expected_hw}")
    if np.issubdtype(arr.dtype, np.integer):
        out = arr.astype(np.float32) / 255.0
    else:
        out = arr.astype(np.float32)
    return np.clip(out, 0.0, 1.0)


def load_external_mask(mask_path: str | Path, expected_hw: tuple[int, int]) -> np.ndarray:
    """Load an external grayscale or RGBA alpha mask as float32 [0, 1]."""
    p = Path(mask_path)
    if not p.is_file():
        raise ConfigError(f"Mask file not found: {p}")
    try:
        with Image.open(p) as im:
            if "A" in im.mode:
                rgba = np.array(im.convert("RGBA"), dtype=np.uint8)
                a_ch = rgba[..., 3]
                if int(a_ch.min()) < 250:
                    arr = a_ch
                else:
                    arr = np.array(im.convert("L"), dtype=np.uint8)
            else:
                arr = np.array(im.convert("L"), dtype=np.uint8)
    except OSError as exc:
        raise ConfigError(f"Failed to read mask image {p}: {exc}") from exc

    if arr.shape != expected_hw:
        raise ConfigError(f"Mask shape {arr.shape} does not match image shape {expected_hw}: {p}")
    return arr.astype(np.float32) / 255.0


# ---------------------------------------------------------------------------
# Cross-platform font discovery
# ---------------------------------------------------------------------------

def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Discover a clean system font across Windows, Linux, and macOS with safe fallback."""
    candidates: list[str] = []
    windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
    if windir:
        fdir = os.path.join(windir, "Fonts")
        names = (
            ("msyhbd.ttc", "msyh.ttc", "simhei.ttf", "segoeuib.ttf", "arialbd.ttf")
            if bold
            else ("msyh.ttc", "simhei.ttf", "segoeui.ttf", "arial.ttf")
        )
        candidates.extend(os.path.join(fdir, n) for n in names)

    candidates.extend(
        [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    )

    px = max(10, int(size))
    for fp in candidates:
        if os.path.isfile(fp):
            try:
                return ImageFont.truetype(fp, size=px)
            except OSError:
                continue
    return ImageFont.load_default()
