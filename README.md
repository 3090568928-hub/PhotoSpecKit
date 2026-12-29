# 商拍修图与多平台交付套件（PhotoSpecKit）

> 纯数学、零 GPU 的商业服装修图与多平台电商规格交付工具包。

[![CI](https://github.com/3090568928-hub/PhotoSpecKit/actions/workflows/ci.yml/badge.svg)](https://github.com/3090568928-hub/PhotoSpecKit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-475569)](LICENSE)

## 核心能力

- **多色 SKU 纹理保真换色（`recolor`）**：基于浮点 CIE Lab 单调幂律 `L*` 曲线与 7 步 sRGB 色域二分保护，支持低饱和印花保护与透明背景数学硬锁（`bg_max_abs_diff == 0`），自动核验高频纹理相关性 `hf_corr >= 0.95`。
- **200% 细节自动拼版（`detail-sheet`）**：纯 NumPy 拉普拉斯与边界能量定位四个核心部位（领口、胸前纹理、腰缘、下摆走线），生成 2×2 检视网格或多色 SKU 对照条。
- **组图色温与曝光拉齐（`color-match`）**：提供 `series_wb`（跨款零串色中性白平衡与曝光拉齐）与 `same_sku`（同款多角度前景 Lab 对齐）两种模式，输出精确 CIEDE2000 量化指标与 2×N 前后对照表。
- **多平台合规导出打包（`export-pack`）**：内置 5 套常用电商规格预设（`main_1x1`、`main_3x4`、`white_bg_1x1`、`feed_3x4`、`detail_790`），支持 JSON 覆盖、`Q95 -> Q60` 体积二分压缩、4 项自动化质检、可选 AIGC 标识与离线 `delivery_report.html` / ZIP 打包。

## 快速开始

仅依赖 `NumPy` 与 `Pillow`，无需 `opencv-python`、`torch` 或 CUDA：

```bash
pip install -r requirements.txt
pip install -e .

# 查看内置规格预设
photospeckit presets

# 多色 SKU 换色
photospeckit recolor input_garment.png \
  --colors "#2B4C7E,#8B3A3A,#2F5D50" \
  --alpha-from-input --protect-low-sat 0.15 \
  --with-detail-sheet --out-dir out/recolor --json

# 组图色温与曝光拉齐
photospeckit color-match --in-dir shoot_raw_exports --out-dir out/color_matched \
  --ref auto --mode series_wb --strength 0.85 --sheet --json

# 多平台规格导出与 ZIP 交付包
photospeckit export-pack input_garment.png --mask-file input_mask.png \
  --white-bg-from-mask --ai-badge --zip --out-dir out/delivery --json
```

## 设计原则与安全边界

- **零背景漂移与恒等路径**：透明/锁定背景像素在换色与锁底拉齐中保持 `max_abs_diff == 0`；`strength=0.0` 时输出逐像素恒等拷贝。
- **明确退出码**：`0` 全部通过，`2` 参数/配置错误，`4` 拒绝输出目录覆盖输入目录，`5` 自动化质检或保真门禁未通过。
- **完全离线报告**：`delivery_report.html` 采用 Base64 内嵌缩略图，零外网 CDN 或远程字体请求。
- **跨平台离线测试**：`python -B -m unittest discover -s tests -v` 全程在内存合成图像并运行隐私门禁校验。

---

<details>
<summary>English Documentation</summary>

# PhotoSpecKit

**Repository:** <https://github.com/3090568928-hub/PhotoSpecKit>

A pure-math, zero-GPU, zero-model, zero-OpenCV apparel & e-commerce photo specification toolkit built solely on `NumPy` and `Pillow`.

## Architecture

```mermaid
flowchart LR
    A["Input Images / Masks"] --> B["photospeckit._math\nD65 sRGB <-> Lab / CIEDE2000\nBlur / Erosion / Laplacian"]
    B --> C["recolor\nPower-law L* + Gamut Bisection\nBG Hard-Lock (diff == 0)"]
    B --> D["detail_sheet\n4-Region Auto Locator\n200% 2x2 & SKU Compare"]
    B --> E["color_match\nseries_wb / same_sku\nC1 Roll-off + 2xN Sheet"]
    B --> F["export_pack\n5 Presets + JSON Override\nQ95->Q60 + 4 QC Checks"]
    F --> G["Offline delivery_report.html\nmanifest.json + delivery_pack.zip"]
```

## Four Core Engines

| Engine | CLI Command | Key Capabilities |
| :--- | :--- | :--- |
| **SKU Recolor** | `photospeckit recolor` | Floating-point CIE Lab recoloring with monotonic power-law `L*` curve, 7-step sRGB chroma bisection, low-saturation print protection, and mathematical background hard-lock (`bg_max_abs_diff == 0`). |
| **Detail Sheet** | `photospeckit detail-sheet` | Pure-NumPy Laplacian & boundary energy locator for 4 garment zones (`collar`, `chest_texture`, `waist_edge`, `hem_stitch`), rendering 200% 2×2 inspection grids or aligned multi-SKU strips. |
| **Color Match** | `photospeckit color-match` | Two alignment modes: `series_wb` (neutral white balance + exposure without hue bleed across different garment colors) and `same_sku` (foreground Lab alignment across angles), with exact CIEDE2000 metrics and 2×N comparison sheets. |
| **Export Pack** | `photospeckit export-pack` | 5 built-in e-commerce presets (`main_1x1`, `main_3x4`, `white_bg_1x1`, `feed_3x4`, `detail_790`), JSON overrides, `Q95 -> Q60` binary-search compression, 4 automated QC checks, optional badge + implicit AIGC EXIF/PNG metadata, zero-CDN offline HTML report, and ZIP packaging. |

### Quantitative Design Guarantees

- **Zero background drift**: `max_abs_diff == 0` on transparent/locked background pixels (`alpha <= 0.02`) in both `recolor` and `color-match --lock-background`.
- **Texture fidelity gate**: high-frequency luminance correlation `hf_corr >= 0.95` verified automatically per recolored SKU.
- **Zero-regression identity path**: `strength=0.0` returns an exact pixel-identical copy (`max_abs_diff == 0`).
- **Offline HTML hygiene**: zero external URLs, CDNs, or remote fonts in `delivery_report.html`; thumbnails are Base64-embedded.
- **Lightweight install**: only `numpy` and `Pillow` (no `opencv-python`, no `torch`, no CUDA).

## Quick Start

```bash
pip install -r requirements.txt
pip install -e .
photospeckit presets
```

### Multi-color SKU recolor

```bash
photospeckit recolor input_garment.png \
  --colors "#2B4C7E,#8B3A3A,#2F5D50" \
  --alpha-from-input \
  --protect-low-sat 0.15 \
  --with-detail-sheet \
  --out-dir out/recolor \
  --json
```

### 200% detail inspection sheet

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

### Batch color-temperature & exposure match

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

### Multi-platform export & compliance pack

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

## Exit Codes

| Code | Meaning |
| :---: | :--- |
| `0` | Success (all QC/fidelity gates passed, or `--allow-qc-fail` specified) |
| `2` | Invalid configuration, color format, mask shape, or missing input |
| `4` | Protected path refusal (output directory equals input directory) |
| `5` | Automated fidelity or compliance QC gate failed |

## Testing & Privacy Gate

All unit tests synthesize images in memory inside temporary directories and require zero real sample photos or network access:

```bash
python -B -m unittest discover -s tests -v
```

`tests/test_privacy.py` scans the repository with generic structural patterns (Windows default hostnames, RFC1918 IPv4 literals, concrete user-profile paths, and non-example emails) and supports runtime extensions via `PHOTOSPECKIT_PRIVACY_DENYLIST` or a git-ignored `.privacy-denylist` file.

## License

[MIT](LICENSE)

</details>
