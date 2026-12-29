# PhotoSpecKit

[![CI](https://github.com/3090568928-hub/PhotoSpecKit/actions/workflows/ci.yml/badge.svg)](https://github.com/3090568928-hub/PhotoSpecKit/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Dependencies](https://img.shields.io/badge/deps-NumPy%20%2B%20Pillow-34d399)
![License](https://img.shields.io/badge/license-MIT-slate)

**Repository:** <https://github.com/3090568928-hub/PhotoSpecKit>

纯数学、零 GPU、零扩散模型、零 OpenCV 的商拍修图与多平台电商交付套件。仅依赖 `NumPy` 与 `Pillow`，Windows / Linux / macOS 开箱即用。

A pure-math, zero-GPU, zero-model, zero-OpenCV apparel & e-commerce photo specification toolkit built solely on `NumPy` and `Pillow`.

---

## Architecture / 架构总览

```mermaid
flowchart LR
    A["Input Images / Masks"] --> B["photospeckit._math\nD65 sRGB <-> Lab / CIEDE2000\nBlur / Erosion / Laplacian"]
    B --> C["recolor\nPower-law L* + Gamut Bisection\nBG Hard-Lock (diff == 0)"]
    B --> D["detail_sheet\n4-Region Auto Locator\n200% 2x2 & SKU Compare"]
    B --> E["color_match\nseries_wb / same_sku\nC1 Roll-off + 2xN Sheet"]
    B --> F["export_pack\n5 Presets + JSON Override\nQ95->Q60 + 4 QC Checks"]
    F --> G["Offline delivery_report.html\nmanifest.json + delivery_pack.zip"]
```

---

## Four Core Engines / 四大纯数学引擎

| Engine | CLI Command | Key Capabilities |
| :--- | :--- | :--- |
| **SKU Recolor** | `photospeckit recolor` | Floating-point CIE Lab recoloring with monotonic power-law `L*` curve, 7-step sRGB chroma bisection, low-saturation print protection, and mathematical background hard-lock (`bg_max_abs_diff == 0`). |
| **Detail Sheet** | `photospeckit detail-sheet` | Pure-NumPy Laplacian & boundary energy locator for 4 garment zones (`collar`, `chest_texture`, `waist_edge`, `hem_stitch`), rendering 200% 2×2 inspection grids or aligned multi-SKU strips. |
| **Color Match** | `photospeckit color-match` | Two alignment modes: `series_wb` (neutral white balance + exposure without hue bleed across different garment colors) and `same_sku` (foreground Lab alignment across angles), with exact CIEDE2000 metrics and 2×N comparison sheets. |
| **Export Pack** | `photospeckit export-pack` | 5 built-in e-commerce presets (`main_1x1`, `main_3x4`, `white_bg_1x1`, `feed_3x4`, `detail_790`), JSON overrides, `Q95 -> Q60` binary-search compression, 4 automated QC checks, optional badge + implicit AIGC EXIF/PNG metadata, zero-CDN offline HTML report, and ZIP packaging. |

### Quantitative Design Guarantees / 量化指标保证

- **Zero background drift**: `max_abs_diff == 0` on transparent/locked background pixels (`alpha <= 0.02`) in both `recolor` and `color-match --lock-background`.
- **Texture fidelity gate**: high-frequency luminance correlation `hf_corr >= 0.95` verified automatically per recolored SKU.
- **Zero-regression identity path**: `strength=0.0` returns an exact pixel-identical copy (`max_abs_diff == 0`).
- **Offline HTML hygiene**: zero external URLs, CDNs, or remote fonts in `delivery_report.html`; thumbnails are Base64-embedded.
- **Lightweight install**: only `numpy` and `Pillow` (no `opencv-python`, no `torch`, no CUDA).

---

## Quick Start / 快速开始

```bash
pip install -r requirements.txt
pip install -e .
```

### 1. List built-in presets / 查看内置预设

```bash
photospeckit presets
```

### 2. Multi-color SKU recolor / 多色 SKU 纹理保真换色

```bash
photospeckit recolor input_garment.png \
  --colors "#2B4C7E,#8B3A3A,#2F5D50" \
  --alpha-from-input \
  --protect-low-sat 0.15 \
  --with-detail-sheet \
  --out-dir out/recolor \
  --json
```

### 3. 200% detail inspection sheet / 200% 细节自动拼版

```bash
photospeckit detail-sheet input_garment.png \
  --mask input_mask.png \
  --tile-size 440 \
  --zoom 2.0 \
  --theme dark \
  --resample nearest \
  --out out/detail_2x2.png \
  --json
```

### 4. Batch color-temperature & exposure match / 组图色温与曝光拉齐

```bash
photospeckit color-match \
  --in-dir shoot_raw_exports \
  --out-dir out/color_matched \
  --ref auto \
  --mode series_wb \
  --strength 0.85 \
  --sheet \
  --json
```

### 5. Multi-platform export & compliance pack / 多平台规格导出与合规打包

```bash
photospeckit export-pack input_garment.png \
  --mask-file input_mask.png \
  --white-bg-from-mask \
  --ai-badge \
  --zip \
  --out-dir out/delivery \
  --json
```

Custom specification JSON override example (`--specs custom.json`):

```json
{
  "store_banner": {
    "label": "Custom Banner 16:9",
    "mode": "fixed",
    "width": 1280,
    "height": 720,
    "format": "WEBP",
    "max_kb": 400,
    "safe_margin_pct": 4.0,
    "require_white_bg": false
  }
}
```

---

## Exit Codes / 退出码约定

| Code | Meaning |
| :---: | :--- |
| `0` | Success (all QC/fidelity gates passed, or `--allow-qc-fail` specified) |
| `2` | Invalid configuration, color format, mask shape, or missing input |
| `4` | Protected path refusal (output directory equals input directory) |
| `5` | Automated fidelity or compliance QC gate failed |

---

## Testing & Privacy Gate / 离线测试与隐私门禁

All unit tests synthesize images in memory inside temporary directories and require zero real sample photos or network access:

```bash
python -B -m unittest discover -s tests -v
```

`tests/test_privacy.py` scans the repository with generic structural patterns (Windows default hostnames, RFC1918 IPv4 literals, concrete user-profile paths, and non-example emails) and supports runtime extensions via `PHOTOSPECKIT_PRIVACY_DENYLIST` or a git-ignored `.privacy-denylist` file.

---

## License

[MIT](LICENSE)
