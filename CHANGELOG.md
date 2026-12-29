# Changelog

## 1.0.0 - 2026-12-29

### Added
- **CIE Lab Texture-Preserving Multi-Color SKU Recolor (`recolor`)**:
  - Floating-point IEC 61966-2-1 D65 sRGB <-> CIE Lab conversion.
  - Monotonic power-law `L*` curve preserving fabric texture and shading.
  - Vectorized 7-step binary-search chroma gamut mapping to sRGB.
  - Strict background hard-lock (`max_abs_diff == 0` where `alpha <= 0.02`).
  - Optional low-saturation protection for white prints, labels, and buttons.
- **200% Auto-Located Detail & Multi-SKU Comparison Sheet (`detail-sheet`)**:
  - Automatic 4-region garment locator (`collar`, `chest_texture`, `waist_edge`, `hem_stitch`) using pure NumPy Laplacian variance and boundary energy.
  - Nearest-neighbor / Lanczos magnification with dark and light themes.
- **Batch Color-Temperature & Exposure Alignment (`color-match`)**:
  - `series_wb` mode aligns white-balance neutral shift and monotonic exposure without cross-coloring distinct garment hues.
  - `same_sku` mode aligns foreground `L*/a*/b*` medians across multiple camera angles.
  - Exact CIEDE2000 reporting and 2xN before/after slate-blue consistency sheet.
- **Multi-Platform E-Commerce Exporter & Compliance Packager (`export-pack`)**:
  - Five built-in presets (`main_1x1`, `main_3x4`, `white_bg_1x1`, `feed_3x4`, `detail_790`) plus JSON overrides via `--specs`.
  - Binary-search `Q95 -> Q60` JPEG/WebP compression (with automatic 4:4:4 -> 4:2:0 fallback) to meet size caps strictly.
  - Four automated QC checks (dimensions/stretch, file size, safe margins, pure-white corners).
  - Optional compliance badge and implicit AIGC metadata (`EXIF ImageDescription` / PNG `tEXt`), zero-external-resource offline `delivery_report.html`, and ZIP packager.
- **Unified CLI (`photospeckit`)**, cross-platform GitHub Actions CI (`windows-latest` + `ubuntu-latest`), offline synthetic unit tests, and structural privacy gate.
