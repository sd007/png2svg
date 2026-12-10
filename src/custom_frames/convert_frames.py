#!/usr/bin/env python
"""High-precision PNG-to-SVG conversion & standalone HTML generator for the 2 decorative frame PNGs."""
import base64
import gzip
import io
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

sys.path.insert(0, r"E:\docer-res\_work_vtracer_400\route_a_pro")
from vtracer_pro import (
    analyze_logo,
    edge_bleed_rgb,
    evaluate_render,
    extract_inner_svg,
    lab_luma_denoise,
    make_rgba_input,
    minify_svg_lossless,
    run_vtracer_raw,
    trace_semantic_components,
    vectorize_compact,
    vectorize_pro,
    wrap_with_soft_halo,
)

OUT_DIR = Path(r"E:\docer-res\_work_vtracer_400\custom_frames")
OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "svg_hq").mkdir(exist_ok=True)
(OUT_DIR / "svg_lite").mkdir(exist_ok=True)
(OUT_DIR / "render_hq").mkdir(exist_ok=True)
(OUT_DIR / "render_lite").mkdir(exist_ok=True)

INPUTS = [
    (
        "willow_swallow_ring",
        "柳枝飞燕圆环边框",
        r"C:\Users\Administrator\.cursor\projects\e-docer-res\assets\e7acbf92bc18486ac07d367bcd9051e6-4b939bc6-83ec-4c6d-8642-0f33611c8fee.png",
    ),
    (
        "landscape_gold_frame",
        "青绿山水描金矩形边框",
        r"C:\Users\Administrator\.cursor\projects\e-docer-res\assets\aa73511e1f7618cf4072d0abc51af085-8eccb05b-f94f-4e2c-859b-3d06dddf13c0.png",
    ),
]


def upscale_rgba_premul(rgba: np.ndarray, scale: int) -> np.ndarray:
    """Premultiplied-alpha Lanczos upscale for smooth sub-pixel curve tracing on small thin-line PNGs."""
    H, W = rgba.shape[:2]
    nh, nw = H * scale, W * scale
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    pm = rgba[:, :, :3].astype(np.float32) * a
    pm_u = cv2.resize(pm, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    a_u = np.clip(cv2.resize(a[:, :, 0], (nw, nh), interpolation=cv2.INTER_LANCZOS4), 0.0, 1.0)
    out = np.zeros((nh, nw, 4), dtype=np.uint8)
    valid = a_u > 1e-4
    rgb_u = np.zeros((nh, nw, 3), dtype=np.float32)
    rgb_u[valid] = np.clip(pm_u[valid] / a_u[valid, None], 0.0, 255.0)
    out[:, :, :3] = np.round(rgb_u).astype(np.uint8)
    out[:, :, 3] = np.round(a_u * 255.0).astype(np.uint8)
    return out


def set_svg_viewport(svg: str, vb_w: int, vb_h: int, disp_w: int, disp_h: int) -> str:
    svg = re.sub(r"<\?xml[^>]*\?>\s*", "", svg)
    def _fix(m):
        tag = m.group(0)
        tag = re.sub(r'\s+width="[^"]*"', "", tag)
        tag = re.sub(r'\s+height="[^"]*"', "", tag)
        tag = re.sub(r'\s+viewBox="[^"]*"', "", tag)
        return tag[:-1] + f' width="{disp_w}" height="{disp_h}" viewBox="0 0 {vb_w} {vb_h}">'
    return re.sub(r"<svg\b[^>]*>", _fix, svg, count=1)


def build_fine_soft_halo(rgba: np.ndarray, alpha_low: int = 42, scale: int = 1) -> str:
    """Color-faithful soft outer halo tailored for thin 2-4px anti-aliased strokes."""
    a = rgba[:, :, 3]
    soft_m = a >= alpha_low
    if not soft_m.any():
        return ""
    rgb_b = edge_bleed_rgb(rgba, solid_thresh=140, max_dist=float(6 * scale))
    arr_s = make_rgba_input(rgb_b, np.where(soft_m, 255, 0).astype(np.uint8), alpha_thresh=128)
    cfg_s = dict(
        mode="spline", hierarchical="cutout",
        color_precision=8, layer_difference=22,
        filter_speckle=max(1, scale), max_colors=None,
        simplify=0.6 * scale, path_precision=1, optimize=2,
    )
    svg_s = run_vtracer_raw(arr_s, cfg_s)
    return extract_inner_svg(svg_s)


def evaluate_on_foreground(src_rgba: np.ndarray, rend_rgba: np.ndarray) -> dict:
    """Standard full-frame metrics PLUS foreground-only PSNR & IoU (critical when 90-97% is transparent!)."""
    m = evaluate_render(src_rgba, rend_rgba)
    # Also compute PSNR strictly inside the dilated foreground mask (where actual strokes live!)
    sa = src_rgba[:, :, 3] >= 10
    ra = rend_rgba[:, :, 3] >= 10
    fg = cv2.dilate((sa | ra).astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1).astype(bool)
    s_w = src_rgba[:, :, :3].astype(np.float32) * (src_rgba[:, :, 3:4].astype(np.float32) / 255.0) + 255.0 * (1.0 - src_rgba[:, :, 3:4].astype(np.float32) / 255.0)
    r_w = rend_rgba[:, :, :3].astype(np.float32) * (rend_rgba[:, :, 3:4].astype(np.float32) / 255.0) + 255.0 * (1.0 - rend_rgba[:, :, 3:4].astype(np.float32) / 255.0)
    fg_mse = float(np.mean((s_w[fg] - r_w[fg]) ** 2)) if fg.any() else 1e-9
    m["fg_psnr"] = float(10.0 * math.log10(255.0 ** 2 / max(fg_mse, 1e-9)))
    # Also check dark-bg PSNR (how it looks on dark/black backgrounds like user preview!)
    s_b = src_rgba[:, :, :3].astype(np.float32) * (src_rgba[:, :, 3:4].astype(np.float32) / 255.0)
    r_b = rend_rgba[:, :, :3].astype(np.float32) * (rend_rgba[:, :, 3:4].astype(np.float32) / 255.0)
    fg_mse_dark = float(np.mean((s_b[fg] - r_b[fg]) ** 2)) if fg.any() else 1e-9
    m["fg_psnr_dark"] = float(10.0 * math.log10(255.0 ** 2 / max(fg_mse_dark, 1e-9)))
    return m


def generate_frame_candidates(src_rgba: np.ndarray):
    """Build specialized candidates for small high-precision decorative borders (708x390)."""
    H, W = src_rgba.shape[:2]
    cands = []

    # Group A: Native 1x (708x390) with ultra-fine detail preservation (no speckle deletion!)
    rgb1 = edge_bleed_rgb(src_rgba, solid_thresh=140, max_dist=6.0)
    a1 = src_rgba[:, :, 3]
    for at in (96, 118):
        svg = run_vtracer_raw(
            make_rgba_input(rgb1, a1, at),
            dict(mode="spline", hierarchical="cutout", color_precision=8, layer_difference=8,
                 filter_speckle=1, max_colors=None, simplify=0.35, path_precision=2, optimize=2),
        )
        cands.append((f"1x_fine_a{at}", minify_svg_lossless(set_svg_viewport(svg, W, H, W, H), True), "hq"))

    # Native 1x + soft outer halo (reproduces thin anti-aliased strokes cleanly on both light & dark bg)
    halo1 = build_fine_soft_halo(src_rgba, alpha_low=38, scale=1)
    svg_core1 = run_vtracer_raw(
        make_rgba_input(rgb1, a1, 138),
        dict(mode="spline", hierarchical="cutout", color_precision=8, layer_difference=8,
             filter_speckle=1, max_colors=None, simplify=0.35, path_precision=2, optimize=2),
    )
    svg_soft1 = wrap_with_soft_halo(svg_core1, halo1, W, H, opacity=0.38)
    cands.append(("1x_fine_soft", minify_svg_lossless(set_svg_viewport(svg_soft1, W, H, W, H), False), "hq"))

    # Group B: 2x Premultiplied-Lanczos Supersampled (1416x780 -> viewBox scaled back to 708x390)
    # Eliminates 1px stair-steps on thin circular rings & gold curves!
    up2 = upscale_rgba_premul(src_rgba, 2)
    H2, W2 = up2.shape[:2]
    rgb2 = edge_bleed_rgb(up2, solid_thresh=145, max_dist=10.0)
    a2 = up2[:, :, 3]

    # 2x fine HQ (exact curves)
    svg2_hq = run_vtracer_raw(
        make_rgba_input(rgb2, a2, 112),
        dict(mode="spline", hierarchical="cutout", color_precision=8, layer_difference=8,
             filter_speckle=2, max_colors=None, simplify=0.5, path_precision=1, optimize=2),
    )
    cands.append(("2x_super_hq", minify_svg_lossless(set_svg_viewport(svg2_hq, W2, H2, W, H), True), "hq"))

    # 2x fine HQ + soft halo (silky smooth anti-aliased thin strokes!)
    halo2 = build_fine_soft_halo(up2, alpha_low=42, scale=2)
    svg2_core = run_vtracer_raw(
        make_rgba_input(rgb2, a2, 142),
        dict(mode="spline", hierarchical="cutout", color_precision=8, layer_difference=8,
             filter_speckle=2, max_colors=None, simplify=0.5, path_precision=1, optimize=2),
    )
    svg2_soft = wrap_with_soft_halo(svg2_core, halo2, W2, H2, opacity=0.38)
    cands.append(("2x_super_soft", minify_svg_lossless(set_svg_viewport(svg2_soft, W2, H2, W, H), False), "hq"))

    # 2x HQ with LAB luma gentle denoise (great for painterly mountain texture on image 2!)
    luma2 = lab_luma_denoise(rgb2, passes=1, d=5, luma_sigma=14.0, sigma_space=2.5)
    svg2_lab = run_vtracer_raw(
        make_rgba_input(luma2, a2, 115),
        dict(mode="spline", hierarchical="cutout", color_precision=8, layer_difference=10,
             filter_speckle=2, max_colors=None, simplify=0.6, path_precision=1, optimize=2),
    )
    cands.append(("2x_lab_hq", minify_svg_lossless(set_svg_viewport(svg2_lab, W2, H2, W, H), True), "hq"))

    svg2_lab_core = run_vtracer_raw(
        make_rgba_input(luma2, a2, 142),
        dict(mode="spline", hierarchical="cutout", color_precision=8, layer_difference=10,
             filter_speckle=2, max_colors=None, simplify=0.6, path_precision=1, optimize=2),
    )
    svg2_lab_soft = wrap_with_soft_halo(svg2_lab_core, halo2, W2, H2, opacity=0.38)
    cands.append(("2x_lab_soft", minify_svg_lossless(set_svg_viewport(svg2_lab_soft, W2, H2, W, H), False), "hq"))

    # 3x Premultiplied-Lanczos Supersampled (extra crisp for tiny 16px Chinese characters & 2px borders!)
    up3 = upscale_rgba_premul(src_rgba, 3)
    H3, W3 = up3.shape[:2]
    rgb3 = edge_bleed_rgb(up3, solid_thresh=145, max_dist=14.0)
    a3 = up3[:, :, 3]
    luma3 = lab_luma_denoise(rgb3, passes=1, d=5, luma_sigma=14.0, sigma_space=2.5)
    halo3 = build_fine_soft_halo(up3, alpha_low=42, scale=3)
    svg3_core = run_vtracer_raw(
        make_rgba_input(luma3, a3, 142),
        dict(mode="spline", hierarchical="cutout", color_precision=8, layer_difference=10,
             filter_speckle=4, max_colors=None, simplify=0.9, path_precision=1, optimize=2),
    )
    svg3_soft = wrap_with_soft_halo(svg3_core, halo3, W3, H3, opacity=0.38)
    cands.append(("3x_lab_soft", minify_svg_lossless(set_svg_viewport(svg3_soft, W3, H3, W, H), False), "hq"))

    # Group C: 2x Compact Lite candidates (ultra-clean small SVG that still keeps Chinese strokes crisp!)
    svg2_lite1 = run_vtracer_raw(
        make_rgba_input(luma2, a2, 118),
        dict(mode="spline", hierarchical="cutout", color_precision=8, layer_difference=16,
             filter_speckle=3, max_colors=None, simplify=1.1, path_precision=1, optimize=2),
    )
    cands.append(("2x_lite_bal", minify_svg_lossless(set_svg_viewport(svg2_lite1, W2, H2, W, H), True), "lite"))

    svg2_lite2 = run_vtracer_raw(
        make_rgba_input(luma2, a2, 118),
        dict(mode="spline", hierarchical="cutout", color_precision=8, layer_difference=20,
             filter_speckle=4, max_colors=None, simplify=1.5, path_precision=0, optimize=2),
    )
    cands.append(("2x_lite_tight", minify_svg_lossless(set_svg_viewport(svg2_lite2, W2, H2, W, H), True), "lite"))

    return cands


def b64_gzip_text(s: str) -> str:
    return base64.b64encode(gzip.compress(s.encode("utf-8"), compresslevel=9)).decode("ascii")


def b64_lossless_webp(png_path: str) -> str:
    buf = io.BytesIO()
    with Image.open(png_path) as im:
        im.convert("RGBA").save(buf, format="WEBP", lossless=True, method=4)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def b64_thumb(png_path: str) -> str:
    buf = io.BytesIO()
    with Image.open(png_path) as im:
        im = im.convert("RGBA")
        # Composite onto crisp white background so dark Chinese calligraphy text inside the frames is clearly visible!
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        comp = Image.alpha_composite(bg, im).convert("RGB")
        comp.thumbnail((240, 132), Image.Resampling.LANCZOS)
        comp.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_standalone_html(records: list, out_html: Path):
    items = []
    for idx, r in enumerate(records, 1):
        items.append(dict(
            index=idx,
            stem=r["stem"],
            title=r["title"],
            w=r["w"],
            h=r["h"],
            hq=r["hq"],
            lite=r["lite"],
            svg_hq_gz=b64_gzip_text(r["hq_svg"]),
            svg_lite_gz=b64_gzip_text(r["lite_svg"]),
            src=b64_lossless_webp(r["src_path"]),
            thumb=b64_thumb(r["src_path"]),
        ))

    data_json = json.dumps(items, ensure_ascii=False)
    html = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PNG → SVG 精绘转换对比（2张国风装饰边框）· 拖动查看差异</title>
<style>
:root{
  --bg:#0e1117; --panel:#161b22; --panel2:#21262d; --line:#30363d;
  --text:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --green:#56d364; --orange:#ffa657; --purple:#d2a8ff;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font-family:system-ui,"Microsoft YaHei","Segoe UI",sans-serif;height:100vh;display:flex;flex-direction:column;overflow:hidden}
header{display:flex;align-items:center;gap:10px;padding:10px 16px;background:var(--panel);border-bottom:1px solid var(--line);flex:none;flex-wrap:nowrap;overflow-x:auto}
header h1{font-size:15px;margin:0;font-weight:700;white-space:nowrap;display:flex;align-items:center;gap:8px}
header .badge{background:rgba(88,166,255,.16);color:var(--accent);border:1px solid rgba(88,166,255,.4);border-radius:6px;padding:2px 7px;font-size:11px;font-weight:600}
header .spacer{flex:1}
.btn-group{display:flex;background:var(--panel2);border:1px solid var(--line);border-radius:8px;overflow:hidden;flex:none}
.seg-btn{background:transparent;color:var(--muted);border:none;padding:6px 11px;font-size:12px;cursor:pointer;transition:.15s;white-space:nowrap}
.seg-btn.active{background:var(--accent);color:#0b1018;font-weight:700}
.seg-btn:hover:not(.active){color:var(--text)}
.nav-btn{background:var(--panel2);color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 11px;font-size:12px;cursor:pointer;transition:.15s;white-space:nowrap;flex:none}
.nav-btn:hover{border-color:var(--accent);color:var(--accent)}
main{flex:1;display:flex;min-height:0}
aside{width:268px;background:var(--panel);border-right:1px solid var(--line);display:flex;flex-direction:column;flex:none;padding:10px}
aside .sec-title{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;margin:2px 4px 10px}
.card{display:flex;flex-direction:column;gap:8px;padding:10px;border-radius:10px;cursor:pointer;border:1px solid var(--line);background:var(--panel2);transition:.15s;margin-bottom:10px}
.card:hover{border-color:#4b5563}
.card.active{background:#1c2738;border-color:var(--accent);box-shadow:0 0 0 1px rgba(88,166,255,.35)}
.card img{width:100%;aspect-ratio:708/390;object-fit:contain;border-radius:6px;background:#ffffff;border:1px solid rgba(255,255,255,.08)}
.card .nm{font-size:13px;font-weight:700}
.card .sub{font-size:11px;color:var(--muted);display:flex;justify-content:space-between;gap:6px}
.hi{color:var(--green)}.pu{color:var(--purple)}.or{color:var(--orange)}
.dl-box{margin-top:auto;padding-top:10px;border-top:1px solid var(--line);display:flex;flex-direction:column;gap:7px}
.dl-btn{width:100%;background:var(--panel2);color:var(--text);border:1px solid var(--line);border-radius:8px;padding:8px 10px;font-size:12px;cursor:pointer;text-align:center;transition:.15s}
.dl-btn:hover{border-color:var(--green);color:var(--green)}
.stage{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:14px 20px;min-width:0;overflow:hidden}
.viewport-wrap{position:relative;width:min(94%,1040px);aspect-ratio:708/390;border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#090b10;box-shadow:0 20px 55px rgba(0,0,0,.5)}
.viewport{position:relative;width:100%;height:100%;user-select:none;touch-action:none;cursor:ew-resize}
.viewport.bg-dark::before{content:"";position:absolute;inset:0;background:#000000;z-index:0}
.viewport.bg-checker::before{content:"";position:absolute;inset:0;background:repeating-conic-gradient(#262b34 0% 25%,#1b1f27 0% 50%) 0 0/20px 20px;z-index:0}
.viewport.bg-white::before{content:"";position:absolute;inset:0;background:#ffffff;z-index:0}
.layer-box{position:absolute;inset:0;transform-origin:50% 50%;transition:transform .12s ease-out}
.viewport img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;pointer-events:none}
#leftLayer{z-index:1}
#rightLayer{z-index:2;clip-path:inset(0 0 0 50%)}
#divider{position:absolute;top:0;bottom:0;left:50%;width:2px;background:#fff;z-index:5;pointer-events:none;box-shadow:0 0 0 1px rgba(0,0,0,.45),0 0 12px rgba(0,0,0,.6)}
#handle{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);width:40px;height:40px;border-radius:50%;background:#fff;color:#111;z-index:6;pointer-events:none;display:flex;align-items:center;justify-content:center;box-shadow:0 2px 12px rgba(0,0,0,.5);font-size:12px;font-weight:800}
.tag{position:absolute;top:12px;z-index:7;background:rgba(13,17,23,.85);color:#fff;padding:5px 10px;border-radius:7px;font-size:12px;backdrop-filter:blur(4px);pointer-events:none;border:1px solid rgba(255,255,255,.12)}
.tag.left{left:12px}.tag.right{right:12px}
.toolbar{display:flex;gap:10px;margin-top:12px;align-items:center;flex-wrap:wrap;justify-content:center}
.metrics{display:flex;gap:8px;margin-top:12px;flex-wrap:wrap;justify-content:center;max-width:1040px}
.m{background:var(--panel);border:1px solid var(--line);border-radius:9px;padding:8px 13px;text-align:center;min-width:108px}
.m .k{font-size:10.5px;color:var(--muted)}
.m .v{font-size:14.5px;font-weight:700;margin-top:2px}
.m .sub{font-size:10.5px;color:var(--muted);margin-top:2px}
.hint{font-size:11.5px;color:var(--muted);margin-top:10px}
kbd{background:var(--panel2);border:1px solid var(--line);border-radius:4px;padding:1px 5px;font-size:11px}
</style>
</head>
<body>
<header>
  <h1>VTracer Pro 精绘转换 <span class="badge">2×超采矢量化 · 离线单文件</span></h1>
  <span class="spacer"></span>
  <div class="btn-group" id="modeGroup">
    <button class="seg-btn active" data-mode="src_hq">原图 ↔ 高保真 SVG</button>
    <button class="seg-btn" data-mode="src_lite">原图 ↔ 轻量版 SVG</button>
    <button class="seg-btn" data-mode="hq_lite">高保真 ↔ 轻量版</button>
  </div>
  <button class="nav-btn" id="prevBtn">← 上一张</button>
  <button class="nav-btn" id="nextBtn">下一张 →</button>
</header>
<main>
  <aside>
    <div class="sec-title">已转换图片 (2)</div>
    <div id="list"></div>
    <div class="dl-box">
      <button class="dl-btn" id="dlHqBtn">⬇ 下载当前「高保真 SVG」</button>
      <button class="dl-btn" id="dlLiteBtn">⬇ 下载当前「轻量版 SVG」</button>
    </div>
  </aside>
  <div class="stage">
    <div class="viewport-wrap">
      <div class="viewport bg-white" id="viewport">
        <div class="layer-box" id="leftBox"><img id="leftLayer" alt="Left"></div>
        <div class="layer-box" id="rightBox"><img id="rightLayer" alt="Right"></div>
        <div id="divider"></div>
        <div id="handle"><span>◀▶</span></div>
        <div class="tag left" id="tagLeft">前 · 原始 PNG</div>
        <div class="tag right" id="tagRight">后 · SVG</div>
      </div>
    </div>
    <div class="toolbar">
      <div class="btn-group" id="zoomGroup">
        <button class="seg-btn active" data-zoom="1">1× 适应</button>
        <button class="seg-btn" data-zoom="2.5">2.5× 细节</button>
        <button class="seg-btn" data-zoom="5">5× 矢量无损放大</button>
      </div>
      <div class="btn-group" id="bgGroup">
        <button class="seg-btn active" data-bg="white">纯白底（推荐看文字）</button>
        <button class="seg-btn" data-bg="checker">棋盘透明底</button>
        <button class="seg-btn" data-bg="dark">纯黑底</button>
      </div>
      <button class="nav-btn" id="resetPanBtn" style="display:none">重置视角</button>
    </div>
    <div class="metrics" id="metrics"></div>
    <div class="hint">拖动中间手柄对比差异 · 推荐点 <b>5× 矢量无损放大</b> 对比原图锯齿与 SVG 锐利度 · 放大后按住 <kbd>Shift</kbd>+拖动（或右键拖动）可平移 · <kbd>Space</kbd> 切模式</div>
  </div>
</main>
<script>
const DATA = __DATA__;
let cur = 0;
let cmpMode = 'src_hq';
const MODES = ['src_hq', 'src_lite', 'hq_lite'];
let splitPct = 50, zoom = 1, panX = 0, panY = 0;
const svgBlobCache = new Map();
const svgUrlCache = new Map();
let layerToken = 0;

const $ = id => document.getElementById(id);

async function decodeGzipSvg(key, b64){
  if(svgUrlCache.has(key)) return {url: svgUrlCache.get(key), blob: svgBlobCache.get(key)};
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for(let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  const ab = await new Response(stream).arrayBuffer();
  const blob = new Blob([ab], {type: 'image/svg+xml'});
  const url = URL.createObjectURL(blob);
  svgBlobCache.set(key, blob);
  svgUrlCache.set(key, url);
  return {url, blob};
}

function renderList(){
  const el = $('list');
  el.innerHTML = '';
  DATA.forEach((it, i) => {
    const c = document.createElement('div');
    c.className = 'card' + (i === cur ? ' active' : '');
    c.innerHTML = `
      <img src="${it.thumb}" alt="">
      <div class="nm">${it.index}. ${it.title}</div>
      <div class="sub">
        <span>高保真 <b class="hi">${it.hq.kb} KB</b></span>
        <span>轻量 <b class="pu">${it.lite.kb} KB</b></span>
      </div>`;
    c.onclick = () => select(i);
    el.appendChild(c);
  });
}

function applyTransform(){
  const tf = `translate(${panX}px, ${panY}px) scale(${zoom})`;
  $('leftBox').style.transform = tf;
  $('rightBox').style.transform = tf;
  $('resetPanBtn').style.display = (zoom > 1 || panX !== 0 || panY !== 0) ? 'inline-block' : 'none';
  setSplit(splitPct);
}

function setSplit(pct){
  splitPct = Math.max(0, Math.min(100, pct));
  const w = $('viewport').clientWidth || 1;
  const xVp = (splitPct / 100) * w;
  const xLocal = (xVp - w / 2 - panX) / zoom + w / 2;
  const localPct = Math.max(0, Math.min(100, (xLocal / w) * 100));
  $('rightLayer').style.clipPath = `inset(0 0 0 ${localPct}%)`;
  $('divider').style.left = splitPct + '%';
  $('handle').style.left = splitPct + '%';
}

function renderMetrics(){
  const it = DATA[cur];
  const m = (cmpMode === 'src_lite' || cmpMode === 'hq_lite') ? it.lite : it.hq;
  const tag = (cmpMode === 'src_lite' || cmpMode === 'hq_lite') ? '轻量版' : '高保真';
  $('metrics').innerHTML = `
    <div class="m"><div class="k">${tag} SVG 体积</div><div class="v hi">${m.kb} KB</div><div class="sub">高保真 ${it.hq.kb} KB · 轻量 ${it.lite.kb} KB</div></div>
    <div class="m"><div class="k">全图 PSNR</div><div class="v hi">${m.psnr} dB</div><div class="sub">SSIM ${m.ssim.toFixed(4)}</div></div>
    <div class="m"><div class="k">前景笔画 PSNR</div><div class="v">${m.fg_psnr} dB</div><div class="sub">黑底前景 ${m.fg_psnr_dark} dB</div></div>
    <div class="m"><div class="k">色彩色差 ΔE</div><div class="v ${m.dE<=5?'hi':''}">${m.dE.toFixed(2)}</div><div class="sub">高彩度偏 ${m.accent_dchroma.toFixed(1)}</div></div>
    <div class="m"><div class="k">轮廓贴合 IoU</div><div class="v">${m.iou.toFixed(4)}</div><div class="sub">原图 ${it.w}×${it.h} RGBA</div></div>
    <div class="m"><div class="k">路径数 / 策略</div><div class="v" style="font-size:13px">${m.paths} 条</div><div class="sub">${m.strategy}</div></div>`;
}

async function updateLayers(){
  const token = ++layerToken;
  const it = DATA[cur];
  renderMetrics();
  if(cmpMode === 'src_hq'){
    $('leftLayer').src = it.src;
    $('tagLeft').textContent = `前 · 原始 PNG (${it.w}×${it.h})`;
    $('tagRight').textContent = `后 · 高保真 SVG (${it.hq.kb} KB · ${it.hq.psnr} dB)`;
    const {url} = await decodeGzipSvg('hq_' + it.stem, it.svg_hq_gz);
    if(token !== layerToken) return;
    $('rightLayer').src = url;
  } else if(cmpMode === 'src_lite'){
    $('leftLayer').src = it.src;
    $('tagLeft').textContent = `前 · 原始 PNG (${it.w}×${it.h})`;
    $('tagRight').textContent = `后 · 轻量版 SVG (${it.lite.kb} KB · ${it.lite.psnr} dB)`;
    const {url} = await decodeGzipSvg('lite_' + it.stem, it.svg_lite_gz);
    if(token !== layerToken) return;
    $('rightLayer').src = url;
  } else {
    $('tagLeft').textContent = `左 · 高保真 SVG (${it.hq.kb} KB · ${it.hq.psnr} dB)`;
    $('tagRight').textContent = `右 · 轻量版 SVG (${it.lite.kb} KB · ${it.lite.psnr} dB)`;
    const [h, l] = await Promise.all([
      decodeGzipSvg('hq_' + it.stem, it.svg_hq_gz),
      decodeGzipSvg('lite_' + it.stem, it.svg_lite_gz),
    ]);
    if(token !== layerToken) return;
    $('leftLayer').src = h.url;
    $('rightLayer').src = l.url;
  }
}

function select(i){
  cur = (i + DATA.length) % DATA.length;
  zoom = 1; panX = 0; panY = 0; splitPct = 50;
  document.querySelectorAll('#zoomGroup .seg-btn').forEach(b => b.classList.toggle('active', Number(b.dataset.zoom) === 1));
  renderList();
  updateLayers();
  applyTransform();
}

async function triggerDownload(tier){
  const it = DATA[cur];
  const key = (tier === 'hq' ? 'hq_' : 'lite_') + it.stem;
  const b64 = tier === 'hq' ? it.svg_hq_gz : it.svg_lite_gz;
  const {url} = await decodeGzipSvg(key, b64);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${it.stem}_${tier}.svg`;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

const vp = $('viewport');
let dragMode = null, lastX = 0, lastY = 0;
vp.addEventListener('contextmenu', e => e.preventDefault());
vp.addEventListener('pointerdown', e => {
  vp.setPointerCapture(e.pointerId);
  if((e.button === 2 || e.shiftKey) && zoom > 1){
    dragMode = 'pan'; lastX = e.clientX; lastY = e.clientY; vp.style.cursor = 'grabbing';
  } else {
    dragMode = 'split';
    const r = vp.getBoundingClientRect();
    setSplit((e.clientX - r.left) / r.width * 100);
  }
});
vp.addEventListener('pointermove', e => {
  if(!dragMode) return;
  if(dragMode === 'pan'){
    panX += e.clientX - lastX; panY += e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY; applyTransform();
  } else {
    const r = vp.getBoundingClientRect();
    setSplit((e.clientX - r.left) / r.width * 100);
  }
});
vp.addEventListener('pointerup', () => { dragMode = null; vp.style.cursor = 'ew-resize'; });
vp.addEventListener('pointercancel', () => { dragMode = null; vp.style.cursor = 'ew-resize'; });

document.querySelectorAll('#modeGroup .seg-btn').forEach(btn => {
  btn.onclick = () => {
    cmpMode = btn.dataset.mode;
    document.querySelectorAll('#modeGroup .seg-btn').forEach(b => b.classList.toggle('active', b === btn));
    updateLayers();
  };
});
document.querySelectorAll('#zoomGroup .seg-btn').forEach(btn => {
  btn.onclick = () => {
    zoom = Number(btn.dataset.zoom);
    if(zoom === 1){ panX = 0; panY = 0; }
    document.querySelectorAll('#zoomGroup .seg-btn').forEach(b => b.classList.toggle('active', b === btn));
    applyTransform();
  };
});
document.querySelectorAll('#bgGroup .seg-btn').forEach(btn => {
  btn.onclick = () => {
    vp.classList.remove('bg-dark', 'bg-checker', 'bg-white');
    vp.classList.add('bg-' + btn.dataset.bg);
    document.querySelectorAll('#bgGroup .seg-btn').forEach(b => b.classList.toggle('active', b === btn));
  };
});
$('resetPanBtn').onclick = () => {
  zoom = 1; panX = 0; panY = 0;
  document.querySelectorAll('#zoomGroup .seg-btn').forEach(b => b.classList.toggle('active', Number(b.dataset.zoom) === 1));
  applyTransform();
};
$('prevBtn').onclick = () => select(cur - 1);
$('nextBtn').onclick = () => select(cur + 1);
$('dlHqBtn').onclick = () => triggerDownload('hq');
$('dlLiteBtn').onclick = () => triggerDownload('lite');

document.addEventListener('keydown', e => {
  if(e.key === 'ArrowLeft') select(cur - 1);
  if(e.key === 'ArrowRight') select(cur + 1);
  if(e.key === ' '){
    e.preventDefault();
    cmpMode = MODES[(MODES.indexOf(cmpMode) + 1) % MODES.length];
    document.querySelectorAll('#modeGroup .seg-btn').forEach(b => b.classList.toggle('active', b.dataset.mode === cmpMode));
    updateLayers();
  }
});

select(0);
</script>
</body>
</html>
'''
    html = html.replace("__DATA__", data_json)
    out_html.write_text(html, encoding="utf-8")
    print(f"\nSaved standalone HTML: {out_html} ({len(html.encode('utf-8'))/1024:.1f} KB)")


def main():
    records = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 708, "height": 390})

        def render_svg(svg_text: str, w: int, h: int) -> np.ndarray:
            page.set_viewport_size({"width": w, "height": h})
            b64 = base64.b64encode(svg_text.encode("utf-8")).decode("ascii")
            page.set_content(
                f'<html><body style="margin:0;padding:0;background:transparent;">'
                f'<img src="data:image/svg+xml;base64,{b64}" width="{w}" height="{h}" '
                f'style="display:block;"/></body></html>'
            )
            png_bytes = page.screenshot(omit_background=True)
            return np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGBA"))

        for stem, title, src_path in INPUTS:
            src_rgba = np.asarray(Image.open(src_path).convert("RGBA"), dtype=np.uint8)
            H, W = src_rgba.shape[:2]
            print(f"\n=== {stem} ({title}, {W}x{H}) ===", flush=True)
            cands = generate_frame_candidates(src_rgba)

            best_hq = None
            best_lite = None
            for label, svg, bucket in cands:
                rend = render_svg(svg, W, H)
                m = evaluate_on_foreground(src_rgba, rend)
                kb = len(svg.encode("utf-8")) / 1024.0
                paths = svg.count("<path")
                # Score prioritizing foreground stroke fidelity on BOTH light & dark bg + low dE!
                sc_hq = (
                    0.45 * m["fg_psnr"] + 0.45 * m["fg_psnr_dark"]
                    + 0.25 * m["psnr"] + 15.0 * m["iou"]
                    - 0.30 * m["dE"] - 0.25 * m["accent_dchroma"]
                    - (0.0 if kb <= 120 else 0.5 * math.log2(kb / 120))
                )
                sc_lite = (
                    0.50 * m["fg_psnr"] + 0.35 * m["fg_psnr_dark"]
                    + 12.0 * m["iou"] - 0.35 * m["dE"]
                    - 0.85 * math.log2(max(kb, 10.0) / 10.0)
                )
                rec = dict(
                    strategy=label, kb=round(kb, 1), paths=paths,
                    psnr=round(m["psnr"], 2), fg_psnr=round(m["fg_psnr"], 2),
                    fg_psnr_dark=round(m["fg_psnr_dark"], 2),
                    edge_psnr=round(m["edge_psnr"], 2), ssim=round(m["ssim"], 4),
                    dE=round(m["dE"], 2), accent_dchroma=round(m["accent_dchroma"], 2),
                    iou=round(m["iou"], 4), sc_hq=round(sc_hq, 3), sc_lite=round(sc_lite, 3),
                )
                print(
                    f"  [{bucket:4s}] {label:14s} | {kb:6.1f} KB | {paths:3d}p | "
                    f"PSNR {m['psnr']:5.2f} | FG(白/黑) {m['fg_psnr']:5.2f}/{m['fg_psnr_dark']:5.2f} | "
                    f"dE {m['dE']:4.2f} | dCh {m['accent_dchroma']:4.1f} | IoU {m['iou']:.4f}",
                    flush=True,
                )
                if bucket == "hq" and (best_hq is None or sc_hq > best_hq[0]["sc_hq"]):
                    best_hq = (rec, svg, rend)
                if bucket == "lite" and (best_lite is None or sc_lite > best_lite[0]["sc_lite"]):
                    best_lite = (rec, svg, rend)

            hq_m, hq_svg, hq_rend = best_hq
            lite_m, lite_svg, lite_rend = best_lite
            print(f"  >>> PICKED HQ  : {hq_m['strategy']} ({hq_m['kb']} KB, FG {hq_m['fg_psnr']}/{hq_m['fg_psnr_dark']} dB)")
            print(f"  >>> PICKED LITE: {lite_m['strategy']} ({lite_m['kb']} KB, FG {lite_m['fg_psnr']}/{lite_m['fg_psnr_dark']} dB)")

            (OUT_DIR / "svg_hq" / f"{stem}_hq.svg").write_text(hq_svg, encoding="utf-8")
            (OUT_DIR / "svg_lite" / f"{stem}_lite.svg").write_text(lite_svg, encoding="utf-8")
            Image.fromarray(hq_rend).save(OUT_DIR / "render_hq" / f"{stem}_hq.png")
            Image.fromarray(lite_rend).save(OUT_DIR / "render_lite" / f"{stem}_lite.png")

            records.append(dict(
                stem=stem, title=title, src_path=src_path, w=W, h=H,
                hq=hq_m, lite=lite_m, hq_svg=hq_svg, lite_svg=lite_svg,
            ))

        browser.close()

    out_html = OUT_DIR / "compare_frames_2.html"
    build_standalone_html(records, out_html)

    # Smoke test standalone HTML + capture screenshots of both images
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        page = b.new_page(viewport={"width": 1440, "height": 900})
        errs = []
        page.on("pageerror", lambda e: errs.append(str(e)))
        page.goto("file:///" + str(out_html).replace("\\", "/"))
        page.wait_for_timeout(500)
        page.screenshot(path=str(OUT_DIR / "preview_frame1.png"))
        page.locator("#list .card").nth(1).click()
        page.wait_for_timeout(400)
        page.screenshot(path=str(OUT_DIR / "preview_frame2.png"))
        print("HTML_SMOKE_ERRORS:", len(errs), errs)
        b.close()


if __name__ == "__main__":
    main()
