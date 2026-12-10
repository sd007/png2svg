#!/usr/bin/env python
"""Scheme 1: Text-Graphic Separation + fontTools TrueType Native Vector Glyph Reconstruction."""
import base64
import gzip
import io
import json
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

sys.path.insert(0, r"E:\docer-res\_work_vtracer_400\route_a_pro")
from vtracer_pro import (
    edge_bleed_rgb,
    extract_inner_svg,
    lab_luma_denoise,
    make_rgba_input,
    minify_svg_lossless,
    run_vtracer_raw,
    wrap_with_soft_halo,
)

sys.path.insert(0, r"E:\docer-res\_work_vtracer_400\custom_frames")
from convert_frames import (
    build_fine_soft_halo,
    evaluate_on_foreground,
    set_svg_viewport,
    upscale_rgba_premul,
)

OUT_DIR = Path(r"E:\docer-res\_work_vtracer_400\custom_frames")
(OUT_DIR / "svg_scheme1_hq").mkdir(exist_ok=True)
(OUT_DIR / "svg_scheme1_lite").mkdir(exist_ok=True)

MSYH_PATH = r"C:\Windows\Fonts\msyh.ttc"

FRAMES = [
    dict(
        stem="willow_swallow_ring",
        title="柳枝飞燕圆环边框",
        src_path=r"C:\Users\Administrator\.cursor\projects\e-docer-res\assets\e7acbf92bc18486ac07d367bcd9051e6-4b939bc6-83ec-4c6d-8642-0f33611c8fee.png",
        text_box=(268, 126, 468, 278),
        lines=[
            "请在此处输入内",
            "容，确保信息清",
            "晰简洁，便于观",
            "众快速理解。",
        ],
        font_path=MSYH_PATH,
        font_index=0,
        size_range=(20.0, 25.0),
    ),
    dict(
        stem="landscape_gold_frame",
        title="青绿山水描金矩形边框",
        src_path=r"C:\Users\Administrator\.cursor\projects\e-docer-res\assets\aa73511e1f7618cf4072d0abc51af085-8eccb05b-f94f-4e2c-859b-3d06dddf13c0.png",
        text_box=(155, 122, 548, 265),
        lines=[
            "东方之美，藏于一笔一画之间。以",
            "墨色写意，以留白寄情，让传统文",
            "化与现代设计相遇",
        ],
        font_path=MSYH_PATH,
        font_index=0,
        size_range=(24.5, 29.0),
    ),
]


def detect_line_yspans(alpha_crop: np.ndarray, y_offset: int, expected_n: int):
    proj = (alpha_crop >= 60).sum(axis=1)
    spans = []
    in_r = False
    ys = 0
    for y, v in enumerate(proj):
        if v >= 8 and not in_r:
            ys = y
            in_r = True
        elif v < 8 and in_r:
            if y - ys >= 8:
                spans.append((y_offset + ys, y_offset + y - 1))
            in_r = False
    if in_r and len(proj) - ys >= 8:
        spans.append((y_offset + ys, y_offset + len(proj) - 1))
    assert len(spans) == expected_n, f"Expected {expected_n} lines, got {spans}"
    return spans


def render_glyph_alpha(font_path: str, font_size: float, ch: str, supersample: int = 4):
    """Render a single glyph at `supersample` scale and return (alpha_img, anchor_x_px, baseline_y_px)."""
    f = ImageFont.truetype(font_path, font_size * supersample)
    pad = int(math.ceil(font_size * supersample * 0.6))
    cw = int(math.ceil(font_size * supersample * 2.4))
    ch_h = int(math.ceil(font_size * supersample * 2.4))
    im = Image.new("L", (cw, ch_h), 0)
    dr = ImageDraw.Draw(im)
    # Draw with anchor='ls' (left-baseline) so we know EXACT baseline coordinate in pixels!
    ox, oy = pad, int(pad + font_size * supersample * 1.1)
    dr.text((ox, oy), ch, fill=255, font=f, anchor="ls")
    arr = np.asarray(im, dtype=np.float32) / 255.0
    ny, nx = np.where(arr > 0.05)
    if len(ny) == 0:
        return None, 0.0, 0.0
    y0, y1 = int(ny.min()), int(ny.max()) + 1
    x0, x1 = int(nx.min()), int(nx.max()) + 1
    tmpl = arr[y0:y1, x0:x1]
    # Offset from top-left of tmpl to (glyph_origin_x=0, baseline_y=0) in supersampled px:
    # origin in im is (ox, oy); top-left of tmpl is (x0, y0)
    # so if tmpl top-left matches at (mx, my) in 4x target, then glyph origin is at (mx + (ox - x0), my + (oy - y0))!
    return tmpl, float(ox - x0), float(oy - y0)


def fit_best_font_size(src_alpha: np.ndarray, line_str: str, ly0: int, ly1: int,
                       x0: int, x1: int, font_path: str, size_range):
    """Find optimal fractional font size (0.25pt step) via 4x supersampled per-character NCC."""
    S = 4
    pad_y = 6
    roi = src_alpha[ly0 - pad_y : ly1 + pad_y, x0:x1].astype(np.float32) / 255.0
    roi_4x = cv2.resize(roi, (roi.shape[1] * S, roi.shape[0] * S), interpolation=cv2.INTER_CUBIC)
    roi_4x = np.clip(roi_4x, 0.0, 1.0)

    sample_chars = [c for c in line_str if c not in "，。、；：！？ "][:6]
    best_sz = size_range[0]
    best_score = -1.0
    for sz in np.arange(size_range[0], size_range[1] + 0.01, 0.25):
        cs = []
        for ch in sample_chars:
            tmpl, _, _ = render_glyph_alpha(font_path, float(sz), ch, supersample=S)
            if tmpl is None or tmpl.shape[0] >= roi_4x.shape[0] or tmpl.shape[1] >= roi_4x.shape[1]:
                cs.append(0.0)
                continue
            res = cv2.matchTemplate(roi_4x, tmpl, cv2.TM_CCOEFF_NORMED)
            cs.append(float(res.max()))
        sc = float(np.mean(cs))
        if sc > best_score:
            best_score = sc
            best_sz = float(sz)
    return best_sz, best_score


def locate_line_glyphs(src_alpha: np.ndarray, line_str: str, ly0: int, ly1: int,
                       x0: int, x1: int, font_path: str, font_size: float):
    """Locate every character on a CJK line using a strict uniform em-grid + ±1.5px sub-pixel polish."""
    S = 4
    pad_y = 6
    roi = src_alpha[ly0 - pad_y : ly1 + pad_y, x0:x1].astype(np.float32) / 255.0
    roi_4x = np.clip(
        cv2.resize(roi, (roi.shape[1] * S, roi.shape[0] * S), interpolation=cv2.INTER_CUBIC),
        0.0, 1.0,
    )
    f_ref = ImageFont.truetype(font_path, font_size * S)
    adv_em = float(f_ref.getlength("东"))
    cum_x = []
    cx_acc = 0.0
    for ch in line_str:
        cum_x.append(cx_acc)
        cx_acc += float(f_ref.getlength(ch))

    # Match anchor CJK chars across the full line ROI (no brittle line_left assumption!)
    # and enforce monotonic left-to-right order via robust linear fit (origin_x ≈ scale_x * cum_x + x0).
    anchors = []
    for idx, ch in enumerate(line_str):
        if ch in "一，。、；：！？ ":
            continue
        tmpl, rel_ox, rel_oy = render_glyph_alpha(font_path, font_size, ch, supersample=S)
        if tmpl is None:
            continue
        th, tw = tmpl.shape
        if roi_4x.shape[0] < th or roi_4x.shape[1] < tw:
            continue
        res = cv2.matchTemplate(roi_4x, tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val >= 0.80:
            origin_x_4x = max_loc[0] + rel_ox
            base_y_4x = max_loc[1] + rel_oy
            anchors.append((cum_x[idx], origin_x_4x, base_y_4x, float(max_val)))

    # RANSAC-style pair consensus for (scale_x in [0.95, 1.15], x_origin0_4x) so duplicate chars never skew the fit!
    best_inliers = []
    best_coef = (1.0, 0.0)
    for i in range(len(anchors)):
        for j in range(i + 1, len(anchors)):
            dx_c = anchors[j][0] - anchors[i][0]
            if abs(dx_c) < adv_em * 0.5:
                continue
            sc = (anchors[j][1] - anchors[i][1]) / dx_c
            if not (0.94 <= sc <= 1.18):
                continue
            b0 = anchors[i][1] - sc * anchors[i][0]
            inls = [a for a in anchors if abs(a[1] - (sc * a[0] + b0)) <= 6.0]
            if len(inls) > len(best_inliers):
                best_inliers = inls
                best_coef = (sc, b0)

    if len(best_inliers) >= 2:
        xs_a = np.array([t[0] for t in best_inliers], dtype=np.float64)
        ys_a = np.array([t[1] for t in best_inliers], dtype=np.float64)
        A = np.stack([xs_a, np.ones_like(xs_a)], axis=1)
        coef, *_ = np.linalg.lstsq(A, ys_a, rcond=None)
        scale_x, x_origin0_4x = float(coef[0]), float(coef[1])
        line_base_y = (ly0 - pad_y) + float(np.median([t[2] for t in best_inliers])) / S
    else:
        scale_x, x_origin0_4x = best_coef
        line_base_y = float(ly1 - font_size * 0.14)

    placed = []
    for idx, ch in enumerate(line_str):
        pred_ox_4x = x_origin0_4x + scale_x * cum_x[idx]
        tmpl, rel_ox, rel_oy = render_glyph_alpha(font_path, font_size, ch, supersample=S)
        if tmpl is None:
            continue
        th, tw = tmpl.shape
        pred_mx = pred_ox_4x - rel_ox
        pred_my = (line_base_y - (ly0 - pad_y)) * S - rel_oy
        tol_x = 4 if ch in "一，。、；：！？" else 7
        tol_y = 4
        sx0 = max(0, int(round(pred_mx)) - tol_x)
        sx1 = min(roi_4x.shape[1], int(round(pred_mx)) + tw + tol_x)
        sy0 = max(0, int(round(pred_my)) - tol_y)
        sy1 = min(roi_4x.shape[0], int(round(pred_my)) + th + tol_y)
        sub = roi_4x[sy0:sy1, sx0:sx1]
        if sub.shape[0] >= th and sub.shape[1] >= tw:
            res = cv2.matchTemplate(sub, tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            mx = sx0 + max_loc[0]
            final_ox_4x = mx + rel_ox if max_val >= 0.70 else pred_ox_4x
        else:
            max_val = 0.0
            final_ox_4x = pred_ox_4x

        placed.append(dict(ch=ch, x=x0 + final_ox_4x / S, y=line_base_y, score=float(max_val)))

    return placed


def extract_fonttools_svg_paths(font_path: str, font_index: int, font_size: float,
                                placements: list, fill_hex: str) -> str:
    """Convert matched characters into exact native TrueType Bézier <path> elements via fontTools."""
    tt = TTFont(font_path, fontNumber=font_index)
    upem = float(tt["head"].unitsPerEm)
    cmap = tt.getBestCmap()
    glyph_set = tt.getGlyphSet()
    scale = font_size / upem

    parts = []
    for p in placements:
        cp = ord(p["ch"])
        gname = cmap.get(cp)
        if not gname:
            continue
        pen = SVGPathPen(glyph_set)
        # Transform font coordinates (Y-up) -> SVG coordinates (Y-down), scaled & translated to (x, baseline_y)
        tpen = TransformPen(pen, (scale, 0.0, 0.0, -scale, p["x"], p["y"]))
        glyph_set[gname].draw(tpen)
        d = pen.getCommands()
        if d:
            # Round coordinates cleanly to 2 decimal places for compact crisp SVG
            d = re.sub(r"-?\d+\.\d+", lambda m: f"{float(m.group(0)):.2f}".rstrip("0").rstrip("."), d)
            parts.append(d)

    # Combine all characters into ONE ultra-clean <path> (same fill, nonzero fill-rule — zero gaps, tiny size!)
    combined_d = "".join(parts)
    return f'<g id="vector-text" fill="{fill_hex}"><path d="{combined_d}"/></g>'


def erase_text_for_graphics(src_rgba: np.ndarray, text_box):
    """Cleanly erase ONLY the dark text pixels inside text_box so decorative borders stay 100% intact."""
    x0, y0, x1, y1 = text_box
    out = src_rgba.copy()
    sub = out[y0:y1, x0:x1]
    r, g, b, a = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2], sub[:, :, 3]
    # Text is dark neutral gray/black (low RGB, low saturation)
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    is_dark_text = (a >= 4) & (max_c < 95) & ((max_c - min_c) < 35)
    # Dilate slightly by 1px to remove any residual anti-aliased fringe of the text
    mask = cv2.dilate(is_dark_text.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
    sub[mask, 3] = 0
    out[y0:y1, x0:x1] = sub
    return out


def trace_graphic_only(gfx_rgba: np.ndarray, mode: str = "hq") -> str:
    """Vectorize the pure decorative border (with text cleanly removed)."""
    H, W = gfx_rgba.shape[:2]
    if mode == "hq":
        up = upscale_rgba_premul(gfx_rgba, 3)
        Hu, Wu = up.shape[:2]
        rgb = edge_bleed_rgb(up, solid_thresh=145, max_dist=14.0)
        a = up[:, :, 3]
        luma = lab_luma_denoise(rgb, passes=1, d=5, luma_sigma=14.0, sigma_space=2.5)
        halo = build_fine_soft_halo(up, alpha_low=42, scale=3)
        core = run_vtracer_raw(
            make_rgba_input(luma, a, 142),
            dict(mode="spline", hierarchical="cutout", color_precision=8, layer_difference=10,
                 filter_speckle=4, max_colors=None, simplify=0.9, path_precision=1, optimize=2),
        )
        svg = wrap_with_soft_halo(core, halo, Wu, Hu, opacity=0.38)
        svg = set_svg_viewport(svg, Wu, Hu, W, H)
        return minify_svg_lossless(svg, merge_same_fill=False)
    else:
        up = upscale_rgba_premul(gfx_rgba, 2)
        Hu, Wu = up.shape[:2]
        rgb = edge_bleed_rgb(up, solid_thresh=145, max_dist=10.0)
        a = up[:, :, 3]
        luma = lab_luma_denoise(rgb, passes=1, d=5, luma_sigma=14.0, sigma_space=2.5)
        svg = run_vtracer_raw(
            make_rgba_input(luma, a, 118),
            dict(mode="spline", hierarchical="cutout", color_precision=8, layer_difference=18,
                 filter_speckle=4, max_colors=None, simplify=1.4, path_precision=0, optimize=2),
        )
        svg = set_svg_viewport(svg, Wu, Hu, W, H)
        return minify_svg_lossless(svg, merge_same_fill=True)


def compose_gfx_and_text_svg(gfx_svg: str, text_group_svg: str, W: int, H: int) -> str:
    """Compose graphic SVG (which may have scaled viewBox Wu x Hu) with 1x-coord text group cleanly."""
    m = re.search(r'viewBox="0 0 (\d+) (\d+)"', gfx_svg)
    vb_w, vb_h = (int(m.group(1)), int(m.group(2))) if m else (W, H)
    sx = vb_w / float(W)
    sy = vb_h / float(H)
    if abs(sx - 1.0) > 1e-4 or abs(sy - 1.0) > 1e-4:
        wrapped_text = f'<g transform="scale({sx:.4f},{sy:.4f})">{text_group_svg}</g>'
    else:
        wrapped_text = text_group_svg
    return gfx_svg.replace("</svg>", wrapped_text + "</svg>", 1)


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
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        comp = Image.alpha_composite(bg, im).convert("RGB")
        comp.thumbnail((240, 132), Image.Resampling.LANCZOS)
        comp.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_updated_html(records: list, out_html: Path):
    items = []
    for idx, r in enumerate(records, 1):
        items.append(dict(
            index=idx,
            stem=r["stem"],
            title=r["title"],
            w=r["w"],
            h=r["h"],
            font_info=r["font_info"],
            s1_hq=r["s1_hq"],
            s1_lite=r["s1_lite"],
            old_vt=r["old_vt"],
            svg_s1_hq_gz=b64_gzip_text(r["s1_hq_svg"]),
            svg_s1_lite_gz=b64_gzip_text(r["s1_lite_svg"]),
            svg_old_vt_gz=b64_gzip_text(r["old_vt_svg"]),
            src=b64_lossless_webp(r["src_path"]),
            thumb=b64_thumb(r["src_path"]),
        ))

    data_json = json.dumps(items, ensure_ascii=False)
    html = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>图文分离 + FontTools 原厂字体真矢量对比（2张国风边框）</title>
<style>
:root{
  --bg:#0e1117; --panel:#161b22; --panel2:#21262d; --line:#30363d;
  --text:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --green:#56d364; --orange:#ffa657; --purple:#d2a8ff;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font-family:system-ui,"Microsoft YaHei","Segoe UI",sans-serif;height:100vh;display:flex;flex-direction:column;overflow:hidden}
header{display:flex;align-items:center;gap:10px;padding:10px 16px;background:var(--panel);border-bottom:1px solid var(--line);flex:none;flex-wrap:nowrap;overflow-x:auto}
header h1{font-size:14.5px;margin:0;font-weight:700;white-space:nowrap;display:flex;align-items:center;gap:8px}
header .badge{background:rgba(86,211,100,.16);color:var(--green);border:1px solid rgba(86,211,100,.4);border-radius:6px;padding:2px 7px;font-size:11px;font-weight:600}
header .spacer{flex:1}
.btn-group{display:flex;background:var(--panel2);border:1px solid var(--line);border-radius:8px;overflow:hidden;flex:none}
.seg-btn{background:transparent;color:var(--muted);border:none;padding:6px 10px;font-size:12px;cursor:pointer;transition:.15s;white-space:nowrap}
.seg-btn.active{background:var(--accent);color:#0b1018;font-weight:700}
.seg-btn:hover:not(.active){color:var(--text)}
.nav-btn{background:var(--panel2);color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 10px;font-size:12px;cursor:pointer;transition:.15s;white-space:nowrap;flex:none}
.nav-btn:hover{border-color:var(--accent);color:var(--accent)}
main{flex:1;display:flex;min-height:0}
aside{width:268px;background:var(--panel);border-right:1px solid var(--line);display:flex;flex-direction:column;flex:none;padding:10px}
aside .sec-title{font-size:11px;color:var(--muted);letter-spacing:.5px;margin:2px 4px 10px}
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
.viewport-wrap{position:relative;width:min(94%,1040px);aspect-ratio:708/390;border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#ffffff;box-shadow:0 20px 55px rgba(0,0,0,.5)}
.viewport{position:relative;width:100%;height:100%;user-select:none;touch-action:none;cursor:ew-resize}
.viewport.bg-white::before{content:"";position:absolute;inset:0;background:#ffffff;z-index:0}
.viewport.bg-checker::before{content:"";position:absolute;inset:0;background:repeating-conic-gradient(#d8dde6 0% 25%,#eef1f6 0% 50%) 0 0/20px 20px;z-index:0}
.viewport.bg-dark::before{content:"";position:absolute;inset:0;background:#000000;z-index:0}
.layer-box{position:absolute;inset:0;transform-origin:50% 50%;transition:transform .12s ease-out}
.viewport img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;pointer-events:none}
#leftLayer{z-index:1}
#rightLayer{z-index:2;clip-path:inset(0 0 0 50%)}
#divider{position:absolute;top:0;bottom:0;left:50%;width:2px;background:#111;z-index:5;pointer-events:none;box-shadow:0 0 0 1px rgba(255,255,255,.8),0 0 10px rgba(0,0,0,.4)}
#handle{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);width:40px;height:40px;border-radius:50%;background:#111;color:#fff;z-index:6;pointer-events:none;display:flex;align-items:center;justify-content:center;box-shadow:0 2px 12px rgba(0,0,0,.4);font-size:12px;font-weight:800;border:2px solid #fff}
.tag{position:absolute;top:12px;z-index:7;background:rgba(13,17,23,.86);color:#fff;padding:5px 10px;border-radius:7px;font-size:12px;backdrop-filter:blur(4px);pointer-events:none;border:1px solid rgba(255,255,255,.12)}
.tag.left{left:12px}.tag.right{right:12px}
.toolbar{display:flex;gap:10px;margin-top:12px;align-items:center;flex-wrap:wrap;justify-content:center}
.metrics{display:flex;gap:8px;margin-top:12px;flex-wrap:wrap;justify-content:center;max-width:1040px}
.m{background:var(--panel);border:1px solid var(--line);border-radius:9px;padding:8px 13px;text-align:center;min-width:110px}
.m .k{font-size:10.5px;color:var(--muted)}
.m .v{font-size:14.5px;font-weight:700;margin-top:2px}
.m .sub{font-size:10.5px;color:var(--muted);margin-top:2px}
.hint{font-size:11.5px;color:var(--muted);margin-top:10px}
kbd{background:var(--panel2);border:1px solid var(--line);border-radius:4px;padding:1px 5px;font-size:11px}
</style>
</head>
<body>
<header>
  <h1>图文分离 · 真字形 SVG <span class="badge">FontTools 原厂字形转曲</span></h1>
  <span class="spacer"></span>
  <div class="btn-group" id="modeGroup">
    <button class="seg-btn active" data-mode="src_s1hq">原图 ↔ 真字形·高保真</button>
    <button class="seg-btn" data-mode="old_s1hq">旧版描字 ↔ 新版真字形</button>
    <button class="seg-btn" data-mode="src_s1lite">原图 ↔ 真字形·轻量版</button>
    <button class="seg-btn" data-mode="src_old">原图 ↔ 旧版描字</button>
  </div>
  <button class="nav-btn" id="prevBtn">← 上一张</button>
  <button class="nav-btn" id="nextBtn">下一张 →</button>
</header>
<main>
  <aside>
    <div class="sec-title">已转换图片 (2)</div>
    <div id="list"></div>
    <div class="dl-box">
      <button class="dl-btn" id="dlHqBtn">⬇ 下载「真字形·高保真 SVG」</button>
      <button class="dl-btn" id="dlLiteBtn">⬇ 下载「真字形·轻量版 SVG」</button>
    </div>
  </aside>
  <div class="stage">
    <div class="viewport-wrap">
      <div class="viewport bg-white" id="viewport">
        <div class="layer-box" id="leftBox"><img id="leftLayer" alt="Left"></div>
        <div class="layer-box" id="rightBox"><img id="rightLayer" alt="Right"></div>
        <div id="divider"></div>
        <div id="handle"><span>◀▶</span></div>
        <div class="tag left" id="tagLeft">前</div>
        <div class="tag right" id="tagRight">后</div>
      </div>
    </div>
    <div class="toolbar">
      <div class="btn-group" id="zoomGroup">
        <button class="seg-btn active" data-zoom="1">1× 适应</button>
        <button class="seg-btn" data-zoom="2.5">2.5× 细节</button>
        <button class="seg-btn" data-zoom="5">5× 放大看字形锐度</button>
      </div>
      <div class="btn-group" id="bgGroup">
        <button class="seg-btn active" data-bg="white">纯白底</button>
        <button class="seg-btn" data-bg="checker">棋盘透明底</button>
        <button class="seg-btn" data-bg="dark">纯黑底</button>
      </div>
      <button class="nav-btn" id="resetPanBtn" style="display:none">重置视角</button>
    </div>
    <div class="metrics" id="metrics"></div>
    <div class="hint">推荐点 <b>旧版描字 ↔ 新版真字形</b> + <b>5× 放大看字形锐度</b>，直观对比「VTracer 描字畸变」与「FontTools 原厂字形转曲」的质变 · 放大后按 <kbd>Shift</kbd>+拖动平移 · <kbd>Space</kbd> 切模式</div>
  </div>
</main>
<script>
const DATA = __DATA__;
let cur = 0;
let cmpMode = 'src_s1hq';
const MODES = ['src_s1hq', 'old_s1hq', 'src_s1lite', 'src_old'];
let splitPct = 50, zoom = 1, panX = 0, panY = 0;
const svgUrlCache = new Map();
let layerToken = 0;
const $ = id => document.getElementById(id);

async function decodeGzipSvgUrl(key, b64){
  if(svgUrlCache.has(key)) return svgUrlCache.get(key);
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for(let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  const ab = await new Response(stream).arrayBuffer();
  const url = URL.createObjectURL(new Blob([ab], {type: 'image/svg+xml'}));
  svgUrlCache.set(key, url);
  return url;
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
        <span>高保真 <b class="hi">${it.s1_hq.kb} KB</b></span>
        <span>轻量 <b class="pu">${it.s1_lite.kb} KB</b></span>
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
  const m = (cmpMode === 'src_s1lite') ? it.s1_lite : ((cmpMode === 'src_old') ? it.old_vt : it.s1_hq);
  const tag = (cmpMode === 'src_s1lite') ? '真字形·轻量' : ((cmpMode === 'src_old') ? '旧版描字' : '真字形·高保真');
  $('metrics').innerHTML = `
    <div class="m"><div class="k">${tag} SVG 体积</div><div class="v hi">${m.kb} KB</div><div class="sub">旧版 ${it.old_vt.kb} KB · 轻量 ${it.s1_lite.kb} KB</div></div>
    <div class="m"><div class="k">文字区域 PSNR</div><div class="v hi">${m.text_psnr} dB</div><div class="sub">旧版描字 ${it.old_vt.text_psnr} dB</div></div>
    <div class="m"><div class="k">全图 PSNR</div><div class="v">${m.psnr} dB</div><div class="sub">SSIM ${m.ssim.toFixed(4)}</div></div>
    <div class="m"><div class="k">前景笔画 PSNR</div><div class="v">${m.fg_psnr} dB</div><div class="sub">色彩 ΔE ${m.dE.toFixed(2)}</div></div>
    <div class="m"><div class="k">匹配字体 / 字号</div><div class="v pu" style="font-size:13px">${it.font_info}</div><div class="sub">零字体依赖 · 原厂字形转曲</div></div>
    <div class="m"><div class="k">文字路径占比</div><div class="v">${m.text_kb} KB</div><div class="sub">图形 ${m.gfx_kb} KB · 共 ${m.paths} 条</div></div>`;
}

async function updateLayers(){
  const token = ++layerToken;
  const it = DATA[cur];
  renderMetrics();
  if(cmpMode === 'src_s1hq'){
    $('leftLayer').src = it.src;
    $('tagLeft').textContent = `左 · 原始 PNG (${it.w}×${it.h})`;
    $('tagRight').textContent = `右 · 图文分离真字形 SVG (${it.s1_hq.kb} KB · 文字 ${it.s1_hq.text_psnr} dB)`;
    const u = await decodeGzipSvgUrl('s1hq_' + it.stem, it.svg_s1_hq_gz);
    if(token !== layerToken) return;
    $('rightLayer').src = u;
  } else if(cmpMode === 'old_s1hq'){
    $('tagLeft').textContent = `左 · 旧版 VTracer 描字 (${it.old_vt.kb} KB · 文字 ${it.old_vt.text_psnr} dB)`;
    $('tagRight').textContent = `右 · 新版 FontTools 真字形 (${it.s1_hq.kb} KB · 文字 ${it.s1_hq.text_psnr} dB)`;
    const [uOld, uNew] = await Promise.all([
      decodeGzipSvgUrl('old_' + it.stem, it.svg_old_vt_gz),
      decodeGzipSvgUrl('s1hq_' + it.stem, it.svg_s1_hq_gz),
    ]);
    if(token !== layerToken) return;
    $('leftLayer').src = uOld;
    $('rightLayer').src = uNew;
  } else if(cmpMode === 'src_s1lite'){
    $('leftLayer').src = it.src;
    $('tagLeft').textContent = `左 · 原始 PNG (${it.w}×${it.h})`;
    $('tagRight').textContent = `右 · 真字形·轻量版 SVG (${it.s1_lite.kb} KB · 文字 ${it.s1_lite.text_psnr} dB)`;
    const u = await decodeGzipSvgUrl('s1lite_' + it.stem, it.svg_s1_lite_gz);
    if(token !== layerToken) return;
    $('rightLayer').src = u;
  } else {
    $('leftLayer').src = it.src;
    $('tagLeft').textContent = `左 · 原始 PNG (${it.w}×${it.h})`;
    $('tagRight').textContent = `右 · 旧版 VTracer 描字 (${it.old_vt.kb} KB)`;
    const u = await decodeGzipSvgUrl('old_' + it.stem, it.svg_old_vt_gz);
    if(token !== layerToken) return;
    $('rightLayer').src = u;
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
  const key = (tier === 'hq' ? 's1hq_' : 's1lite_') + it.stem;
  const b64 = tier === 'hq' ? it.svg_s1_hq_gz : it.svg_s1_lite_gz;
  const url = await decodeGzipSvgUrl(key, b64);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${it.stem}_truefont_${tier}.svg`;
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
    vp.classList.remove('bg-white', 'bg-checker', 'bg-dark');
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


def eval_text_box_psnr(src_rgba: np.ndarray, rend_rgba: np.ndarray, text_box) -> float:
    x0, y0, x1, y1 = text_box
    s = src_rgba[y0:y1, x0:x1]
    r = rend_rgba[y0:y1, x0:x1]
    sw = s[:, :, :3].astype(np.float32) * (s[:, :, 3:4].astype(np.float32) / 255.0) + 255.0 * (1.0 - s[:, :, 3:4].astype(np.float32) / 255.0)
    rw = r[:, :, :3].astype(np.float32) * (r[:, :, 3:4].astype(np.float32) / 255.0) + 255.0 * (1.0 - r[:, :, 3:4].astype(np.float32) / 255.0)
    mse = float(np.mean((sw - rw) ** 2))
    return round(float(10.0 * math.log10(255.0 ** 2 / max(mse, 1e-9))), 2)


def main():
    records = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 708, "height": 390})

        def render_svg(svg_text: str, w: int, h: int, bg: str = "transparent") -> np.ndarray:
            page.set_viewport_size({"width": w, "height": h})
            b64 = base64.b64encode(svg_text.encode("utf-8")).decode("ascii")
            page.set_content(
                f'<html><body style="margin:0;padding:0;background:{bg};">'
                f'<img src="data:image/svg+xml;base64,{b64}" width="{w}" height="{h}" '
                f'style="display:block;"/></body></html>'
            )
            png_bytes = page.screenshot(omit_background=(bg == "transparent"))
            return np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGBA"))

        for spec in FRAMES:
            stem = spec["stem"]
            src_rgba = np.asarray(Image.open(spec["src_path"]).convert("RGBA"), dtype=np.uint8)
            H, W = src_rgba.shape[:2]
            x0, y0, x1, y1 = spec["text_box"]

            # 1. Sample exact text color
            sub = src_rgba[y0:y1, x0:x1]
            op = sub[:, :, 3] >= 220
            col = np.median(sub[:, :, :3][op], axis=0).astype(int)
            fill_hex = f"#{col[0]:02X}{col[1]:02X}{col[2]:02X}"

            # 2. Detect line Y-spans & find optimal fractional font size
            spans = detect_line_yspans(sub[:, :, 3], y0, len(spec["lines"]))
            best_sz, fit_sc = fit_best_font_size(
                src_rgba[:, :, 3], spec["lines"][0], spans[0][0], spans[0][1],
                x0, x1, spec["font_path"], spec["size_range"],
            )
            print(f"\n=== {stem}: font=微软雅黑 sz={best_sz:.2f}px (NCC={fit_sc:.4f}), color={fill_hex} ===")

            # 3. Sub-pixel locate every single character & extract native fontTools Bézier outlines
            all_placed = []
            for line_str, (ly0, ly1) in zip(spec["lines"], spans):
                pl = locate_line_glyphs(
                    src_rgba[:, :, 3], line_str, ly0, ly1, x0, x1, spec["font_path"], best_sz
                )
                all_placed.extend(pl)
                avg_c = float(np.mean([c["score"] for c in pl]))
                print(f"  Line '{line_str}' -> {len(pl)} chars, baseline_y={pl[0]['y']:.2f}, mean_NCC={avg_c:.3f}")

            text_group_svg = extract_fonttools_svg_paths(
                spec["font_path"], spec["font_index"], best_sz, all_placed, fill_hex
            )
            text_kb = round(len(text_group_svg.encode("utf-8")) / 1024.0, 1)

            # 4. Erase text from PNG -> vectorize pure decorative graphic border (HQ + Lite)
            gfx_rgba = erase_text_for_graphics(src_rgba, spec["text_box"])
            gfx_hq = trace_graphic_only(gfx_rgba, mode="hq")
            gfx_lite = trace_graphic_only(gfx_rgba, mode="lite")

            s1_hq_svg = compose_gfx_and_text_svg(gfx_hq, text_group_svg, W, H)
            s1_lite_svg = compose_gfx_and_text_svg(gfx_lite, text_group_svg, W, H)
            old_vt_svg = (OUT_DIR / "svg_hq" / f"{stem}_hq.svg").read_text(encoding="utf-8")

            (OUT_DIR / "svg_scheme1_hq" / f"{stem}_truefont_hq.svg").write_text(s1_hq_svg, encoding="utf-8")
            (OUT_DIR / "svg_scheme1_lite" / f"{stem}_truefont_lite.svg").write_text(s1_lite_svg, encoding="utf-8")

            def score_svg(svg_str, gfx_str_kb, t_kb):
                rend = render_svg(svg_str, W, H)
                m = evaluate_on_foreground(src_rgba, rend)
                tpsnr = eval_text_box_psnr(src_rgba, rend, spec["text_box"])
                return dict(
                    kb=round(len(svg_str.encode("utf-8")) / 1024.0, 1),
                    gfx_kb=round(gfx_str_kb, 1),
                    text_kb=t_kb,
                    paths=svg_str.count("<path"),
                    psnr=round(m["psnr"], 2),
                    fg_psnr=round(m["fg_psnr"], 2),
                    text_psnr=tpsnr,
                    ssim=round(m["ssim"], 4),
                    dE=round(m["dE"], 2),
                ), rend

            m_s1_hq, _ = score_svg(s1_hq_svg, len(gfx_hq.encode("utf-8")) / 1024.0, text_kb)
            m_s1_lite, _ = score_svg(s1_lite_svg, len(gfx_lite.encode("utf-8")) / 1024.0, text_kb)
            m_old_vt, _ = score_svg(old_vt_svg, len(old_vt_svg.encode("utf-8")) / 1024.0, 0.0)

            print(f"  OLD VTracer : {m_old_vt['kb']:5.1f} KB | 全图 {m_old_vt['psnr']} dB | 文字区 {m_old_vt['text_psnr']} dB | ΔE {m_old_vt['dE']}")
            print(f"  NEW S1 HQ   : {m_s1_hq['kb']:5.1f} KB (图{m_s1_hq['gfx_kb']}+字{text_kb}) | 全图 {m_s1_hq['psnr']} dB | 文字区 {m_s1_hq['text_psnr']} dB | ΔE {m_s1_hq['dE']}")
            print(f"  NEW S1 LITE : {m_s1_lite['kb']:5.1f} KB (图{m_s1_lite['gfx_kb']}+字{text_kb}) | 全图 {m_s1_lite['psnr']} dB | 文字区 {m_s1_lite['text_psnr']} dB | ΔE {m_s1_lite['dE']}")

            # Render 4x true vector comparison of text: Top=Original, Middle=Old VTracer, Bottom=New FontTools!
            if stem == "landscape_gold_frame":
                r_old_4x = render_svg(old_vt_svg, W * 4, H * 4, bg="#ffffff")[:, :, :3]
                r_new_4x = render_svg(s1_hq_svg, W * 4, H * 4, bg="#ffffff")[:, :, :3]
                orig_im = Image.open(spec["src_path"]).convert("RGBA")
                orig_w = Image.alpha_composite(Image.new("RGBA", orig_im.size, (255, 255, 255, 255)), orig_im).convert("RGB")
                bx = (160, 130, 385, 212)
                bx4 = tuple(v * 4 for v in bx)
                o4 = orig_w.crop(bx).resize((bx4[2] - bx4[0], bx4[3] - bx4[1]), Image.Resampling.BICUBIC)
                old4 = Image.fromarray(r_old_4x).crop(bx4)
                new4 = Image.fromarray(r_new_4x).crop(bx4)
                pw, ph = o4.size
                bar, gap = 36, 6
                canvas = Image.new("RGB", (pw, (ph + bar) * 3 + gap * 2), (24, 28, 36))
                draw = ImageDraw.Draw(canvas)
                fnt = ImageFont.truetype(r"C:\Windows\Fonts\msyhbd.ttc", 18)
                triples = [
                    (o4, "1. 原始 708×390 PNG (4×双三次放大 — 像素发糊)", (230, 235, 245)),
                    (old4, "2. 旧版 VTracer 直接描字 (4×矢量放大 — 灰边重影 + 蜡烛融化变形)", (255, 130, 120)),
                    (new4, "3. 新版「图文分离 + FontTools 原厂字形转曲」(4×矢量放大 — 印刷级锐利直线与直角)", (100, 240, 160)),
                ]
                for idx_t, (im_t, txt_t, col_t) in enumerate(triples):
                    oy = idx_t * (ph + bar + gap)
                    draw.text((12, oy + 7), txt_t, fill=col_t, font=fnt)
                    canvas.paste(im_t, (0, oy + bar))
                canvas.save(OUT_DIR / "scheme1_text_4x_compare.png")

            records.append(dict(
                stem=stem, title=spec["title"], src_path=spec["src_path"], w=W, h=H,
                font_info=f"微软雅黑 {best_sz:.1f}px",
                s1_hq=m_s1_hq, s1_lite=m_s1_lite, old_vt=m_old_vt,
                s1_hq_svg=s1_hq_svg, s1_lite_svg=s1_lite_svg, old_vt_svg=old_vt_svg,
            ))

        browser.close()

    out_html = OUT_DIR / "compare_frames_2.html"
    build_updated_html(records, out_html)

    # Smoke test HTML & capture 5x zoomed comparison screenshot
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        page = b.new_page(viewport={"width": 1440, "height": 900})
        errs = []
        page.on("pageerror", lambda e: errs.append(str(e)))
        page.goto("file:///" + str(out_html).replace("\\", "/"))
        page.wait_for_timeout(500)
        page.locator("#list .card").nth(1).click()
        page.locator("#modeGroup .seg-btn[data-mode=old_s1hq]").click()
        page.locator("#zoomGroup .seg-btn[data-zoom='2.5']").click()
        page.wait_for_timeout(400)
        page.screenshot(path=str(OUT_DIR / "preview_scheme1_html.png"))
        print("HTML_SMOKE_ERRORS:", len(errs), errs)
        b.close()


if __name__ == "__main__":
    main()
