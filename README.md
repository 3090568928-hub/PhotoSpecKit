# 商拍修图与多平台交付套件（PhotoSpecKit）

> 纯数学、零 GPU、无 OpenCV 的商业服装修图与多平台电商规格交付工具包，仅依赖 `NumPy` 与 `Pillow`。

[![CI](https://github.com/3090568928-hub/PhotoSpecKit/actions/workflows/ci.yml/badge.svg)](https://github.com/3090568928-hub/PhotoSpecKit/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v1.0.0-2563eb)](CHANGELOG.md)
[![Runtime](https://img.shields.io/badge/python-3.10%2B%20%7C%20NumPy%20%2B%20Pillow-0f766e)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-475569)](LICENSE)

服装商品上架通常需要同时完成多色 SKU 换色、面料细节放大检视、整组拍摄色温与曝光拉齐，以及面向多个电商平台尺寸与体积红线的合规导出。PhotoSpecKit 将全部核心管线收敛为可复现、确定性的浮点数学运算（IEC 61966-2-1 D65 sRGB / CIE `L*a*b*` / CIEDE2000），零 GPU、零权重模型、零外网依赖，并自带自动化保真与质检门禁。

## 目录导航

- [系统架构](#系统架构)
- [四大核心引擎与规格预设](#四大核心引擎与规格预设)
- [安装与完整 CLI 速查](#安装与完整-cli-速查)
- [设计原则与安全边界](#设计原则与安全边界)
- [项目目录结构](#项目目录结构)
- [离线测试与验证](#离线测试与验证)
- [常见问题与排障](#常见问题与排障)
- [开源协议与英文摘要](#开源协议与英文摘要)

---

## 系统架构

```mermaid
flowchart LR
    A["输入图像与可选遮罩"] --> B["核心数学层 (photospeckit._math: D65 Lab / CIEDE2000 / Laplacian)"]
    B --> C["recolor (单调幂律 L* + 7步色域二分 + 背景硬锁)"]
    B --> D["detail_sheet (4区能量定位 + 200% 2x2 与多色对照)"]
    B --> E["color_match (series_wb / same_sku + 2xN 一致性拼图)"]
    B --> F["export_pack (5套预设 + Q95-Q60 二分 + 4项 QC + AIGC 标识)"]
    C --> G["量化保真指标与 SKU 产物"]
    D --> G
    E --> G
    F --> H["delivery_report.html + manifest.json + delivery_pack.zip"]
```

---

## 四大核心引擎与规格预设

| 引擎 | CLI 子命令 | 核心算法与特性 | 量化保证 |
| :--- | :--- | :--- | :--- |
| **多色 SKU 换色** | `photospeckit recolor` | 浮点 CIE `L*a*b*` 单调幂律 `L*` 曲线（或 `--no-preserve-luminance` 线性偏移）+ 7 步 sRGB 色域二分保护 + 低饱和印花保护 | 背景像素 `bg_max_abs_diff == 0`（`alpha <= 0.02`），高频纹理相关性 `hf_corr >= 0.95` |
| **200% 细节拼版** | `photospeckit detail-sheet` | 纯 NumPy 拉普拉斯方差与边界能量自动定位四个核心区域（领口、胸前纹理、腰缘、下摆走线），支持深/浅主题与最近邻/Lanczos 插值 | 生成 2×2 检视网格或对齐多色 SKU 对照条 |
| **组图色温曝光拉齐** | `photospeckit color-match` | `series_wb`（跨款零串色中性白平衡与曝光对齐）与 `same_sku`（同款多角度前景 Lab 对齐）双模式，支持 `--ref auto` 自动选参考 | 精确输出 CIEDE2000 指标；`strength=0.0` 逐像素恒等拷贝 |
| **多平台导出打包** | `photospeckit export-pack` | 5 套内置电商规格预设、JSON 覆盖、`Q95 -> Q60` 体积二分压缩、4 项自动化 QC、可选可见角标与隐式 AIGC EXIF/PNG 元数据 | 离线 Base64 `delivery_report.html` + `manifest.json` + 可选 `delivery_pack.zip` |

### 内置电商规格预设（`BUILTIN_PLATFORM_SPECS`）

| 预设名 | 用途说明 | 尺寸模式 | 分辨率 | 格式 / 体积上限 | 安全边距 | 纯白底考核 |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| `main_1x1` | 1:1 方形主图 | `fixed` | `800×800` | JPEG / `500 KB` | `5.0%` | 否 |
| `main_3x4` | 3:4 竖版主图 | `fixed` | `1200×1600` | JPEG / `1500 KB` | `5.0%` | 否 |
| `white_bg_1x1` | 1:1 纯白底主图 | `fixed` | `800×800` | JPEG / `500 KB` | `6.0%` | 是（`RGB>=250`） |
| `feed_3x4` | 3:4 信息流竖图 | `fixed` | `1080×1440` | JPEG / `1500 KB` | `4.0%` | 否 |
| `detail_790` | 详情页定宽切片 | `fixed_width` | 宽 `790` | JPEG / `1000 KB` | `0.0%` | 否 |

自动化质检包含四项检查：`check_dimensions`（分辨率）、`check_file_size`（字节上限）、`check_safe_margin`（安全边距）与 `check_white_bg_corners`（四角白底纯度）。

---

## 安装与完整 CLI 速查

### 安装

需要 Python `3.10+`，仅依赖 `numpy>=1.24` 与 `Pillow>=10.0`：

```bash
git clone https://github.com/3090568928-hub/PhotoSpecKit.git
cd PhotoSpecKit
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation --no-deps -e .
photospeckit --version
```

### 全部子命令与参数表

| 子命令 | 参数 | 默认值 / 选项 | 说明 |
| :--- | :--- | :--- | :--- |
| 全局 | `--version` / `--help` | — | 查看版本（`1.0.0`）或帮助 |
| `presets` | 无 | — | 列出内置 5 套平台导出规格 |
| `recolor` | `<image>` | 必填 | 输入图像（RGBA 或配合 `--mask` 的 RGB） |
| `recolor` | `--colors <hex,...>` | 必填 | 逗号分隔目标色号（如 `#2B4C7E,#8B3A3A`） |
| `recolor` | `--out-dir <dir>` | 必填 | 输出目录（不可与输入目录相同） |
| `recolor` | `--mask <path>` / `--alpha-from-input` | 可选 | 外部灰度/RGBA 遮罩或复用原图 Alpha 通道 |
| `recolor` | `--strength <float>` | `1.0` | 换色混合强度 `[0.0, 1.0]` |
| `recolor` | `--no-preserve-luminance` | 关闭 | 改用线性 `L*` 偏移而非单调幂律曲线 |
| `recolor` | `--protect-low-sat <float>` | `None` | 低饱和印花/标签/纽扣保护阈值 `[0..1]` |
| `recolor` | `--with-detail-sheet` | 关闭 | 同步输出对齐的 200% 多色 SKU 对照条 |
| `recolor` | `--tile-size` / `--theme` / `--resample` | `320` / `dark` / `nearest` | 对照条切片边长（`128–1200`）、主题与插值方式 |
| `recolor` | `--json` | 关闭 | 向 stdout 输出结构化 JSON 报告 |
| `detail-sheet` | `<image>` / `--out <path>` | 必填 | 输入图像与输出 PNG/JPEG 路径 |
| `detail-sheet` | `--mask` / `--title` | 可选 | 可选前景遮罩与自定义拼版标题 |
| `detail-sheet` | `--tile-size` / `--zoom` | `440` / `2.0` | 切片边长与放大倍率 |
| `detail-sheet` | `--theme` / `--resample` / `--json` | `dark` / `nearest` / 关 | `dark\|light` 主题、`nearest\|lanczos` 与 JSON 输出 |
| `color-match` | `--in-dir` / `--inputs` | 二选一 | 输入目录或逗号分隔文件列表 |
| `color-match` | `--out-dir <dir>` | 必填 | 输出目录 |
| `color-match` | `--ref` / `--mode` | `auto` / `series_wb` | 参考图路径或 `auto`；`series_wb\|same_sku` |
| `color-match` | `--strength` / `--max-l-shift` / `--max-ab-shift` | `0.85` / `12.0` / `10.0` | 对齐强度与 `L*` / `a*b*` 最大漂移限幅 |
| `color-match` | `--mask-dir` / `--lock-background` | 可选 | 遮罩目录与锁定背景像素零漂移 |
| `color-match` | `--sheet` / `--json` | 关闭 | 生成 2×N 前后一致性对照图与 JSON 输出 |
| `export-pack` | `<inputs...>` / `--out-dir <dir>` | 必填 | 一个或多个图像/目录与输出目录 |
| `export-pack` | `--platforms` / `--specs <json>` | 全部 5 套 / 无 | 指定预设名或通过 JSON 覆盖/新增规格 |
| `export-pack` | `--mask-file` / `--mask-dir` | 可选 | 单图或批量匹配遮罩 |
| `export-pack` | `--white-bg-from-mask` / `--layout-mode` | 关闭 / `smart` | 依据遮罩合成白底；`smart\|direct` 排版模式 |
| `export-pack` | `--ai-badge` / `--ai-badge-text` | 关闭 / `AI-Assisted` | 叠加可见角标并写入隐式 AIGC EXIF/PNG 元数据 |
| `export-pack` | `--zip` / `--allow-qc-fail` / `--json` | 关闭 | 打包 `delivery_pack.zip`、忽略 QC 非零退出、输出 JSON |

### 典型实战命令

```bash
# 查看内置预设
photospeckit presets

# 1. 多色 SKU 换色 + 印花保护 + 200% 对照条
photospeckit recolor input_garment.png \
  --colors "#2B4C7E,#8B3A3A,#2F5D50" \
  --alpha-from-input --protect-low-sat 0.15 \
  --with-detail-sheet --out-dir out/recolor --json

# 2. 200% 2x2 细节自动拼版
photospeckit detail-sheet input_garment.png \
  --mask input_mask.png --tile-size 440 --zoom 2.0 \
  --theme dark --resample nearest --out out/detail_2x2.png --json

# 3. 组图色温与曝光拉齐
photospeckit color-match --in-dir shoot_raw_exports --out-dir out/color_matched \
  --ref auto --mode series_wb --strength 0.85 --sheet --json

# 4. 多平台合规导出、AIGC 标识与 ZIP 打包
photospeckit export-pack input_garment.png --mask-file input_mask.png \
  --white-bg-from-mask --ai-badge --zip --out-dir out/delivery --json
```

自定义规格 JSON 示例（配合 `--specs custom.json`）：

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

### 退出码语义

| 退出码 | 含义 |
| :---: | :--- |
| `0` | 执行成功且全部质检/保真门禁通过（或指定 `--allow-qc-fail`） |
| `2` | `ConfigError`：参数、颜色格式、遮罩尺寸或输入路径非法 |
| `4` | `ProtectedPathError`：输出目录与输入目录重合，拒绝原地覆写 |
| `5` | `FidelityError` 或自动化合规质检门禁未通过 |

---

## 设计原则与安全边界

- **零背景漂移与恒等路径**：透明或锁定背景像素（`alpha <= 0.02`）在 `recolor` 与 `color-match --lock-background` 中保持 `max_abs_diff == 0`；`strength=0.0` 返回逐像素恒等拷贝。
- **保护目录隔离**：`assert_output_dir_safe` 阻断输出覆盖输入目录，防止不可逆损坏原始商拍成片。
- **离线报告卫生**：`delivery_report.html` 采用 Base64 内嵌缩略图，零外网 CDN、零远程字体请求。
- **跨平台可复现**：核心算法不依赖系统特定底层库，所有单测在内存合成图像并运行隐私门禁校验。

---

## 项目目录结构

```text
PhotoSpecKit/
├── .github/workflows/ci.yml      # ubuntu-latest + windows-latest Python 3.12 CI
├── .gitignore
├── CHANGELOG.md                  # v1.0.0 变更记录
├── LICENSE                       # MIT 许可证
├── README.md                     # 项目首页文档
├── pyproject.toml                # 包元数据与 photospeckit CLI 入口
├── requirements.txt              # 运行时依赖（numpy>=1.24, Pillow>=10.0）
├── photospeckit/
│   ├── __init__.py               # 版本号、异常体系与安全目录校验
│   ├── _math.py                  # D65 sRGB/Lab、CIEDE2000、模糊、腐蚀与拉普拉斯
│   ├── cli.py                    # 统一命令行入口与退出码映射
│   ├── recolor.py                # 纹理保真多色 SKU 换色引擎
│   ├── detail_sheet.py           # 4 区域自动定位 200% 细节与对比拼版
│   ├── color_match.py            # series_wb / same_sku 组图色温曝光拉齐
│   └── export_pack.py            # 5 预设导出、体积二分、4 项 QC、HTML 与 ZIP
└── tests/
    ├── __init__.py
    ├── test_cli.py               # 5 项 CLI 与退出码测试
    ├── test_color_match.py       # 7 项色温曝光拉齐与零漂移测试
    ├── test_detail_sheet.py      # 5 项 4 区定位与拼版测试
    ├── test_export_pack.py       # 7 项预设导出、QC 与 AIGC 元数据测试
    ├── test_privacy.py           # 4 项结构化隐私门禁
    └── test_recolor.py           # 8 项换色保真与色域二分测试
```

---

## 离线测试与验证

全套 **36** 项离线单测均在临时目录内存合成图像，无需真实商品样图或联网：

```bash
python -B -m compileall -q photospeckit tests
python -B -m unittest discover -s tests -v
```

`tests/test_privacy.py` 支持通过 `PHOTOSPECKIT_PRIVACY_DENYLIST` 环境变量或本地忽略的 `.privacy-denylist` 扩展字面量检查。

---

## 常见问题与排障

| 现象 | 排查与解决方法 |
| :--- | :--- |
| 返回退出码 `5` | 自动化质检或保真门禁未通过（如白底纯度不足、体积超限或 `hf_corr < 0.95`）；检查 JSON 报告中的明细项，或批量预览时加 `--allow-qc-fail`。 |
| 返回退出码 `4` | `--out-dir` 与输入目录相同；请指定独立的输出目录。 |
| 白色印花在换色时被染偏 | 使用 `--protect-low-sat 0.15`（可按实际印花纯度在 `0..1` 区间微调）保护低饱和区域。 |
| 多款不同颜色服装想拉齐曝光 | 使用 `--mode series_wb`（中性白平衡对齐），避免使用 `same_sku` 造成跨色串色。 |

---

## 开源协议与英文摘要

本项目采用 [MIT License](LICENSE) 开源发布。

<details>
<summary>English Documentation</summary>

# PhotoSpecKit v1.0.0

A pure-math, zero-GPU, zero-model, zero-OpenCV apparel & e-commerce photo specification toolkit built solely on `numpy>=1.24` and `Pillow>=10.0` (Python `>=3.10`).

Repository: [https://github.com/3090568928-hub/PhotoSpecKit](https://github.com/3090568928-hub/PhotoSpecKit)

## Four Engines

- **`recolor`**: D65 CIE Lab monotonic power-law `L*` curve, 7-step sRGB gamut bisection, `--protect-low-sat` print protection, background hard-lock (`max_abs_diff == 0`), and `hf_corr >= 0.95` fidelity gate.
- **`detail-sheet`**: Pure-NumPy Laplacian & edge energy 4-zone locator (`collar`, `chest_texture`, `waist_edge`, `hem_stitch`) emitting 200% 2×2 grids or multi-SKU compare strips.
- **`color-match`**: `series_wb` (neutral WB/exposure) and `same_sku` (foreground Lab alignment) modes with exact CIEDE2000 metrics, `strength=0.0` identity copy, and 2×N comparison sheets.
- **`export-pack`**: 5 built-in presets (`main_1x1`, `main_3x4`, `white_bg_1x1`, `feed_3x4`, `detail_790`), JSON overrides, `Q95 -> Q60` binary search, 4 automated QC checks, optional AIGC badge/metadata, offline Base64 `delivery_report.html`, `manifest.json`, and ZIP packaging.

## Quick Start & Testing

```bash
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .
photospeckit presets
photospeckit recolor input_garment.png --colors "#2B4C7E,#8B3A3A" --alpha-from-input --out-dir out/recolor --json
python -B -m unittest discover -s tests -v
```

Exit codes: `0` success, `2` `ConfigError`, `4` `ProtectedPathError`, `5` `FidelityError`/QC failure. Licensed under [MIT](LICENSE).

</details>
