# PNG2SVG — 高保真透明底 PNG 转 SVG 矢量化引擎与专题研究

本项目沉淀了从透明底 PNG（Logo、图标、带中文装饰性文本框）高质量转译为可无损缩放 SVG 的完整工程方案、核心算法源码、评测数据与交互式可视化 Demo。

---

## 核心能力与成果速览

### 1. Route A Pro v2（高保真保色 Logo 矢量化引擎 + 2K 甜点轻量档）
针对 2048×2048 复杂 AI 生成透明底 Logo，在 VTracer 1.0 基础上构建了色度无损的高保真矢量化流水线（`src/route_a_pro/vtracer_pro.py`）：
- **CIELAB 仅 L\* 亮度保边降噪（`lab_luma_denoise`）**：仅抑制纸纹/颗粒亮度噪声，保持 `a*/b*` 色度 100% 不偏移，彻底修复暗红砖块、金色点缀等小面积重点色褪色问题；
- **禁用破坏性面积加权量化 + 感知色差评测**：引入 CIELAB `ΔE`、`accent_dChroma` 参与候选择优；
- **2D 多层半透明径向渐变叠层**：突破 VTracer 仅支持纯色 `fill` 的限制，对柔光/渐变主体自动拟合 SVG 原生 `<radialGradient>`；
- **2K 甜点轻量档（`vectorize_compact` + `minify_svg_lossless`）**：20 张代表性 Logo 评测结果如下：

| 档位 | 平均 PSNR | 平均 SSIM | 边缘 PSNR | 色彩 ΔE | 平均体积 | 说明 |
|---|---:|---:|---:|---:|---:|---|
| 旧版基线 | `26.52 dB` | `0.9702` | `18.60 dB` | `6.06` | `332.4 KB` | 104-Logo 批处理基线 |
| **Route A Pro v2 (HQ)** | **`29.51 dB`** (`+2.99`) | **`0.9847`** | **`22.74 dB`** (`+4.14`) | **`4.98`** | `1937.5 KB` | 20/20 全量超越旧版 |
| **2K 甜点轻量档 (Compact)** | **`26.70 dB`** | **`0.9717`** | `18.13 dB` | `5.96` | **`350.6 KB`** (**-81.9%**) | 体积降 81.9%，清晰度仍高于旧版 |

---

### 2. 装饰性中文字框专题：图文分离 + 原厂真字形转曲 + 体积极致优化
针对小字号（20~27px）中文文本框直接描边产生笔画扭曲与灰边重影的问题，实现 **图文分离 + `fontTools` TrueType 真字形提取 + SVGO+ 整数相对路径极致压缩**（`src/custom_frames/`）：
- **图文分离**：先将正文像素从 RGBA 透明图中干净抹除，装饰边框独立矢量化；
- **真字形重建**：4× 超采样 NCC 匹配原厂字体与小数级字号，RANSAC 锁定汉字等宽网格 + ±1.5px 亚像素精修，直接提取 TrueType 原生贝塞尔曲线（零字体依赖，5× 放大依然印刷级锐利）；
- **极致体积优化（Ultra 档）**：`4×` 整数空间全相对指令（`m/l/h/v/q/t/z`）+ 平坦贝塞尔折叠（`c/q → h/v/l`）+ 重复汉字 `<defs><use>` 复用 + CIELAB 感知色合并：

| 样图 | 旧版描字 | 方案一 · 高保真 (HQ) | 方案一 · 轻量 (Lite) | **极致压缩版 (Ultra)** | Gzip (`.svgz`) | 体积降幅 (vs HQ) | 全图 PSNR / 文字 PSNR |
|---|---:|---:|---:|---:|---:|---:|---|
| **柳枝飞燕圆环边框** | `160.7 KB` | `138.7 KB` | `36.0 KB` | **`11.0 KB`** (`图5.3+字5.6`) | **`5.2 KB`** | **-92.1%** | `32.10 dB` / `25.75 dB` |
| **青绿山水描金矩形边框** | `499.0 KB` | `472.3 KB` | `97.4 KB` | **`27.9 KB`** (`图21.0+字6.9`) | **`12.5 KB`** | **-94.1%** | `29.43 dB` / `26.99 dB` |

![柳枝飞燕圆环边框对比](docs/assets/frames/ultra_proof_willow_swallow_ring.png)

![青绿山水描金矩形边框对比](docs/assets/frames/ultra_proof_landscape_gold_frame.png)

---

### 3. 小尺寸缩略图清晰度专项实验
针对 SVG 缩放到 `180×100` / `360×200` 列表缩略图时细字与细边框发虚的问题（`src/custom_frames/test_thumb_sharpness.py`），对比了自动裁白边 + 反伽马加权保暗下采样（`INTER_AREA`）+ 克制 USM 锐化与 SVG 端微调策略，输出对比图见 `docs/assets/frames/thumb_sharpness_exp/`。

---

### 4. 104 张 2K Logo 全量批处理与早期技术路线探索
- 完成 104 张透明底 2K Logo 全量转换，平均 PSNR 由 `28.05 → 30.16 dB`（104/104 全部提升、零回退），详见 [《104 Logo 全量优化报告》](docs/转换报告_104Logo全量优化.md)；
- 保留完整前期探索源码（自研梯度矢量化 `grad_vectorizer*.py`、分块矢量/位图混合决策 `tile_hybrid.py`、网格与色数上限测算 `headroom.py` 等）。

---

## 仓库目录结构

```text
png2svg/
├── README.md                          # 本说明文档
├── requirements.txt                   # Python 依赖清单
├── src/
│   ├── route_a_pro/                   # 核心引擎 v2：VTracer Pro + 2K 轻量档 + 20-Logo 基准测试
│   ├── custom_frames/                 # 文本框专题：图文分离、TrueType 真字形转曲、极致压缩、缩略图实验
│   └── batch_v1_experiments/          # 104-Logo 批处理流水线与早期梯度/分块混合实验脚本
├── docs/
│   ├── 技术方案与实验总结.md           # 三阶段完整技术演进与参数结论总结
│   ├── 转换报告_104Logo全量优化.md     # 104 张 Logo 全量转换与逐图对比报告
│   └── assets/                        # 所有视觉证明图、4× 文字放大对比、实验诊断图
├── demos/
│   ├── compare_frames_2.html          # ★ 文本框交互对比工具（双击即开，含4档切换+5×缩放+SVG一键下载）
│   ├── compare_tool_104.html          # ★ 104张Logo交互拖动对比工具（单文件自包含）
│   ├── frames_samples/                # 两个文本框原始 PNG + 全4档交付 SVG + 缩略图产物
│   └── route_a_pro_samples/           # Route A Pro 20张Logo 2K甜点轻量档 SVG 与评测指标
└── data/                              # 全量基准测试 CSV / JSON 指标数据
```

---

## 快速体验 Demo

直接用浏览器打开以下单文件自包含交互页面（无需启动后端服务）：
- **装饰性文本框 4 档对比（极致压缩 / 轻量 / 高保真 / 旧版描字）**：`demos/compare_frames_2.html`
- **104 张 Logo 原图 vs SVG 拖动对比**：`demos/compare_tool_104.html`

![文本框交互对比工具界面预览](docs/assets/frames/preview_ultra_html.png)

---

## 环境安装与运行

```bash
pip install -r requirements.txt
playwright install chromium
```

> 说明：部分脚本内含原始实验环境路径（如 `E:\docer-res\_work_vtracer_400` 及 Windows 系统字体 `C:\Windows\Fonts\msyh.ttc`），迁移到新目录或跨平台运行时请按需调整输入/输出路径常量。
