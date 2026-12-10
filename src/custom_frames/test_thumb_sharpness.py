#!/usr/bin/env python
"""Compare thumbnail downscaling sharpness strategies on both custom_frames SVGs."""
import base64
import io
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from playwright.sync_api import sync_playwright

sys.path.insert(0, r"E:\docer-res\_work_vtracer_400\custom_frames")
from build_scheme1 import FRAMES, detect_line_yspans, fit_best_font_size

OUT_DIR = Path(r"E:\docer-res\_work_vtracer_400\custom_frames")
OPT_DIR = OUT_DIR / "thumb_sharpness_exp"
OPT_DIR.mkdir(exist_ok=True)
SVG_OPT_DIR = OPT_DIR / "svg_opt"
SVG_OPT_DIR.mkdir(exist_ok=True)

MSYH_FONT = r"C:\Windows\Fonts\msyh.ttc"
MSYH_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"


def render_html_shot(pg, html_body: str, w: int, h: int) -> Image.Image:
    pg.set_viewport_size({"width": w, "height": h})
    pg.set_content(
        f'<html><head><meta charset="utf-8"><style>'
        f'html,body{{margin:0;padding:0;background:#fff;overflow:hidden;}}'
        f'</style></head><body>{html_body}</body></html>'
    )
    raw = pg.screenshot()
    return Image.open(io.BytesIO(raw)).convert("RGB")


def render_svg_img_tag(pg, svg_str: str, w: int, h: int) -> Image.Image:
    b64 = base64.b64encode(svg_str.encode("utf-8")).decode("ascii")
    body = f'<img src="data:image/svg+xml;base64,{b64}" width="{w}" height="{h}" style="display:block;object-fit:contain;"/>'
    return render_html_shot(pg, body, w, h)


def render_svg_inline(pg, svg_str: str, w: int, h: int) -> Image.Image:
    s = re.sub(r'\swidth="[^"]+"', f' width="{w}"', svg_str, count=1)
    s = re.sub(r'\sheight="[^"]+"', f' height="{h}"', s, count=1)
    if "preserveAspectRatio" not in s[:300]:
        s = s.replace("<svg ", '<svg preserveAspectRatio="xMidYMid meet" ', 1)
    body = f'<div style="width:{w}px;height:{h}px;display:flex;align-items:center;justify-content:center;background:#fff;">{s}</div>'
    return render_html_shot(pg, body, w, h)


def detect_content_bbox(img_rgb: Image.Image, white_thresh: int = 248):
    arr = np.asarray(img_rgb)
    mask = (arr < white_thresh).any(axis=2)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return (0, 0, img_rgb.width, img_rgb.height)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def pipeline_b_sharp_thumb(
    hi_res_rgb: Image.Image,
    target_w: int,
    target_h: int,
    pad_ratio: float = 0.06,
    dark_gamma: float = 0.62,
    usm_radius: float = 0.6,
    usm_percent: int = 75,
    usm_threshold: int = 3,
    black_lift: float = 12.0,
) -> Image.Image:
    """
    B: Pure image pipeline (zero SVG edits)
      1) Auto-Trim excessive white margin -> uniform safety padding
      2) Dark-preserving downscale (inverse-gamma weighted INTER_AREA so white background
         does not wash out thin dark strokes & sub-pixel text)
      3) Mild dark-point consolidation + restrained UnsharpMask
    """
    x0, y0, x1, y1 = detect_content_bbox(hi_res_rgb)
    cropped = hi_res_rgb.crop((x0, y0, x1, y1))

    inner_w = max(1, int(round(target_w * (1.0 - 2.0 * pad_ratio))))
    inner_h = max(1, int(round(target_h * (1.0 - 2.0 * pad_ratio))))
    scale = min(inner_w / cropped.width, inner_h / cropped.height)
    new_w = max(1, int(round(cropped.width * scale)))
    new_h = max(1, int(round(cropped.height * scale)))

    # On light backgrounds, dark strokes/text get washed out by linear-light averaging.
    # Power < 1.0 (dark-preserving space) gives sub-pixel dark strokes proper visual weight.
    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    # Slight morphological dark-stroke support only when shrinking heavily (>=5x)
    shrink_ratio = max(cropped.width / new_w, cropped.height / new_h)
    if shrink_ratio >= 5.0:
        eroded = cv2.erode(arr, np.ones((3, 3), np.uint8), iterations=1)
        arr = 0.86 * arr + 0.14 * eroded

    weighted = np.power(np.clip(arr, 0.0, 1.0), dark_gamma)
    resized = cv2.resize(weighted, (new_w, new_h), interpolation=cv2.INTER_AREA)
    srgb = np.power(np.clip(resized, 0.0, 1.0), 1.0 / dark_gamma) * 255.0

    # Black-point consolidation + subtle USM
    srgb = np.clip((srgb - black_lift) * (255.0 / (255.0 - black_lift)), 0.0, 255.0).astype(np.uint8)
    sharp = Image.fromarray(srgb).filter(
        ImageFilter.UnsharpMask(radius=usm_radius, percent=usm_percent, threshold=usm_threshold)
    )

    canvas = Image.new("RGB", (target_w, target_h), (255, 255, 255))
    ox = (target_w - new_w) // 2
    oy = (target_h - new_h) // 2
    canvas.paste(sharp, (ox, oy))
    return canvas


def build_svg_variant_c_and_d(
    svg_ultra: str,
    spec: dict,
    hi_res_rgb: Image.Image,
    target_ratio: float,
    pad_ratio: float = 0.06,
):
    """
    Build:
      - C: Tight viewBox + stroke reinforcement on thin frame paths + native <text> (exact original lines)
      - D: Same as C, but with thumbnail-optimized short larger text (>=11px legible Chinese at 180px width)
    """
    idx = svg_ultra.rfind('<g transform="scale(2)">')
    gfx_only = svg_ultra[:idx] + "</svg>"

    # Remove leaked black text fragment path in landscape_gold_frame (`<path fill="#000" .../>`)
    if spec["stem"] == "landscape_gold_frame":
        gfx_only = re.sub(r'<path fill="#000"[^/]*/>', "", gfx_only)

    x0, y0, x1, y1 = detect_content_bbox(hi_res_rgb)
    bw, bh = x1 - x0, y1 - y0
    pad_x = bw * pad_ratio / (1.0 - 2.0 * pad_ratio)
    pad_y = bh * pad_ratio / (1.0 - 2.0 * pad_ratio)
    vx0, vy0 = x0 - pad_x, y0 - pad_y
    vw, vh = bw + 2 * pad_x, bh + 2 * pad_y

    cur_ratio = vw / vh
    if cur_ratio < target_ratio:
        new_vw = vh * target_ratio
        vx0 -= (new_vw - vw) / 2.0
        vw = new_vw
    else:
        new_vh = vw / target_ratio
        vy0 -= (new_vh - vh) / 2.0
        vh = new_vh

    # Reinforce thin decorative borders so they remain >= 1.2px at 180px thumbnail width
    gfx_reinf = gfx_only
    if spec["stem"] == "willow_swallow_ring":
        gfx_reinf = gfx_reinf.replace(
            '<path fill="#759B65" ',
            '<path fill="#759B65" stroke="#6F965E" stroke-width="4.5" stroke-linejoin="round" ',
            1,
        )
    else:
        gfx_reinf = gfx_reinf.replace(
            '<path fill="#9DB1A3" ',
            '<path fill="#9DB1A3" stroke="#8FA597" stroke-width="2.6" ',
            1,
        )
        gfx_reinf = gfx_reinf.replace(
            '<path fill="#8BA396" ',
            '<path fill="#8BA396" stroke="#7E9789" stroke-width="2.6" ',
            1,
        )

    gfx_reinf = re.sub(
        r'viewBox="[^"]+"',
        f'viewBox="{vx0:.1f} {vy0:.1f} {vw:.1f} {vh:.1f}"',
        gfx_reinf,
        count=1,
    )

    src_rgba = np.asarray(Image.open(spec["src_path"]).convert("RGBA"), dtype=np.uint8)
    tx0, ty0, tx1, ty1 = spec["text_box"]
    sub = src_rgba[ty0:ty1, tx0:tx1]
    spans = detect_line_yspans(sub[:, :, 3], ty0, len(spec["lines"]))
    best_sz, _ = fit_best_font_size(
        src_rgba[:, :, 3], spec["lines"][0], spans[0][0], spans[0][1],
        tx0, tx1, spec["font_path"], spec["size_range"],
    )

    # Detect actual left edge of text block for crisp left-aligned layout matching original
    alpha_sub = sub[:, :, 3] > 80
    xs_txt = np.where(alpha_sub.any(axis=0))[0]
    text_left_vb = (tx0 + int(xs_txt.min())) * 2.0
    cx = (tx0 + tx1)
    cy = (ty0 + ty1)

    # Variant C: native <text> preserving exact original lines & left alignment
    font_sz_vb = best_sz * 2.0 * 1.04
    c_lines = []
    for line_str, (ly0, ly1) in zip(spec["lines"], spans):
        line_cy = (ly0 + ly1)
        c_lines.append(
            f'<text x="{text_left_vb:.1f}" y="{line_cy:.1f}" text-anchor="start" dominant-baseline="central" '
            f'font-family="Microsoft YaHei, PingFang SC, sans-serif" font-size="{font_sz_vb:.1f}" '
            f'font-weight="500" fill="#141414">{line_str}</text>'
        )
    svg_c = gfx_reinf.replace("</svg>", "<g>" + "".join(c_lines) + "</g></svg>", 1)

    # Variant D: thumbnail-optimized concise larger preview text
    if spec["stem"] == "willow_swallow_ring":
        d_texts = ["请在此处", "输入内容"]
        d_sz = 92.0
        d_gap = 114.0
        d_cx = (x0 + x1) / 2.0 + 30.0
        d_cy = (y0 + y1) / 2.0 + 18.0
    else:
        d_texts = ["东方之美，藏于一笔一画", "以墨写意，以留白寄情"]
        d_sz = 82.0
        d_gap = 108.0
        d_cx = (x0 + x1) / 2.0
        d_cy = cy + 6.0

    d_lines = []
    start_y = d_cy - (len(d_texts) - 1) * d_gap / 2.0
    for i, t in enumerate(d_texts):
        d_lines.append(
            f'<text x="{d_cx:.1f}" y="{start_y + i * d_gap:.1f}" text-anchor="middle" dominant-baseline="central" '
            f'font-family="Microsoft YaHei, PingFang SC, sans-serif" font-size="{d_sz:.1f}" '
            f'font-weight="600" fill="#181818">{t}</text>'
        )
    svg_d = gfx_reinf.replace("</svg>", "<g>" + "".join(d_lines) + "</g></svg>", 1)

    return svg_c, svg_d


def measure_metrics(img: Image.Image) -> dict:
    arr = np.asarray(img.convert("L"), dtype=np.float32)
    lap_var = float(cv2.Laplacian(arr, cv2.CV_32F).var())
    dark_mask = arr < 235
    fill_ratio = float(dark_mask.mean()) * 100.0
    p5_dark = float(np.percentile(arr[dark_mask], 5)) if dark_mask.any() else 255.0
    return {"sharpness_lap": round(lap_var, 1), "area_pct": round(fill_ratio, 1), "ink_p5": round(p5_dark, 1)}


def draw_card(img: Image.Image, border_color=(216, 220, 226)) -> Image.Image:
    out = img.copy()
    d = ImageDraw.Draw(out)
    d.rounded_rectangle([0, 0, out.width - 1, out.height - 1], radius=6, outline=border_color, width=1)
    return out


def make_comparison_board(
    results: dict,
    card_w: int,
    card_h: int,
    zoom_mode: str,
    board_title: str,
    save_path: Path,
):
    font_title = ImageFont.truetype(MSYH_BOLD, 20)
    font_sub = ImageFont.truetype(MSYH_BOLD, 14)
    font_lbl = ImageFont.truetype(MSYH_FONT, 13)
    font_meta = ImageFont.truetype(MSYH_FONT, 11)

    col_keys = ["A_baseline", "B_pipeline", "C_svg_opt", "D_thumb_text"]
    col_titles = [
        "A. 原状直缩 (基线)",
        "B. 暗色保护出图管线 (不改SVG)",
        "C. SVG裁边+细线+原生<text>",
        "D. 缩略图精简大字态",
    ]
    col_descs = [
        "直接缩原SVG，留白多/字转曲",
        "AutoTrim+暗保降采样+轻量锐化",
        "保留原文案，原生字体Hinting",
        "精简占位文案，突破像素下限",
    ]

    pad_x = 24
    col_gap = 18
    if zoom_mode == "full2x":
        zoom_w, zoom_h = card_w * 2, card_h * 2
        subtitle = f"上排 = {card_w}×{card_h} 真实卡片原寸（模拟列表眼观）；下排 = 2× 像素放大检视（看笔画黑度、边缘锐度与细线完整度）"
    else:
        zoom_w, zoom_h = card_w, card_h
        subtitle = f"上排 = {card_w}×{card_h} 完整 2x 高清缩略图；下排 = 中心区域 2× 局部像素特写（直接检查文字和细线锐度）"

    cell_w = max(zoom_w, card_w, 240)
    board_w = pad_x * 2 + 4 * cell_w + 3 * col_gap

    frame_block_h = 34 + card_h + 36 + zoom_h + 36
    header_h = 84
    board_h = header_h + len(FRAMES) * frame_block_h + 20

    canvas = Image.new("RGB", (board_w, board_h), (247, 248, 250))
    draw = ImageDraw.Draw(canvas)

    draw.text((pad_x, 16), board_title, fill=(20, 24, 31), font=font_title)
    draw.text((pad_x, 46), subtitle, fill=(95, 104, 118), font=font_lbl)

    y_cursor = header_h
    for spec in FRAMES:
        stem = spec["stem"]
        draw.text((pad_x, y_cursor), f"■ {spec['title']}（{stem}）", fill=(28, 36, 51), font=font_sub)
        y_cursor += 28

        for ci, key in enumerate(col_keys):
            cx0 = pad_x + ci * (cell_w + col_gap)
            img = results[stem][key]
            m = measure_metrics(img)

            draw.text((cx0, y_cursor), col_titles[ci], fill=(32, 38, 48), font=font_lbl)
            draw.text((cx0, y_cursor + 17), col_descs[ci], fill=(110, 118, 130), font=font_meta)

            card = draw_card(img)
            px = cx0 + (cell_w - card_w) // 2
            py = y_cursor + 36
            canvas.paste(card, (px, py))

            meta_txt = f"锐度:{m['sharpness_lap']} | 墨黑度(越低越黑):{m['ink_p5']}"
            draw.text((cx0, py + card_h + 6), meta_txt, fill=(72, 82, 98), font=font_meta)

            if zoom_mode == "full2x":
                zoomed = img.resize((zoom_w, zoom_h), Image.Resampling.NEAREST)
            else:
                # Center 50% crop enlarged 2x
                cw, ch = card_w // 2, card_h // 2
                crop = img.crop((cw // 2, ch // 2, cw // 2 + cw, ch // 2 + ch))
                zoomed = crop.resize((zoom_w, zoom_h), Image.Resampling.NEAREST)

            zoomed_card = draw_card(zoomed, border_color=(188, 195, 206))
            zx = cx0 + (cell_w - zoomed.width) // 2
            zy = py + card_h + 24
            canvas.paste(zoomed_card, (zx, zy))

        y_cursor += frame_block_h

    canvas.save(save_path, format="PNG")
    print("Saved comparison board:", save_path)


def main():
    results_1x = {}
    results_2x = {}

    with sync_playwright() as p:
        browser = p.chromium.launch()
        pg = browser.new_page(viewport={"width": 1416, "height": 780})

        for spec in FRAMES:
            stem = spec["stem"]
            svg_ultra_path = OUT_DIR / "svg_ultra" / f"{stem}_ultra.svg"
            svg_ultra = svg_ultra_path.read_text(encoding="utf-8")

            hi_res = render_svg_img_tag(pg, svg_ultra, 1416, 780)
            svg_c, svg_d = build_svg_variant_c_and_d(svg_ultra, spec, hi_res, target_ratio=1.8, pad_ratio=0.06)
            (SVG_OPT_DIR / f"{stem}_opt_c.svg").write_text(svg_c, encoding="utf-8")
            (SVG_OPT_DIR / f"{stem}_opt_d.svg").write_text(svg_d, encoding="utf-8")

            # 1x (180x100)
            a_1x = render_svg_img_tag(pg, svg_ultra, 180, 100)
            b_1x = pipeline_b_sharp_thumb(
                hi_res, 180, 100, pad_ratio=0.06, dark_gamma=0.72,
                usm_radius=0.55, usm_percent=55, usm_threshold=3, black_lift=8.0,
            )
            c_1x = render_svg_inline(pg, svg_c, 180, 100)
            d_1x = render_svg_inline(pg, svg_d, 180, 100)

            b_1x.save(OPT_DIR / f"{stem}_thumb_180x100_B.webp", format="WEBP", lossless=True)
            results_1x[stem] = {
                "A_baseline": a_1x,
                "B_pipeline": b_1x,
                "C_svg_opt": c_1x,
                "D_thumb_text": d_1x,
            }

            # 2x (360x200)
            a_2x = render_svg_img_tag(pg, svg_ultra, 360, 200)
            b_2x = pipeline_b_sharp_thumb(
                hi_res, 360, 200, pad_ratio=0.06, dark_gamma=0.78,
                usm_radius=0.6, usm_percent=45, usm_threshold=3, black_lift=5.0,
            )
            c_2x = render_svg_inline(pg, svg_c, 360, 200)
            d_2x = render_svg_inline(pg, svg_d, 360, 200)

            b_2x.save(OPT_DIR / f"{stem}_thumb_360x200_B.webp", format="WEBP", lossless=True)
            results_2x[stem] = {
                "A_baseline": a_2x,
                "B_pipeline": b_2x,
                "C_svg_opt": c_2x,
                "D_thumb_text": d_2x,
            }

            print(f"\n=== {stem} ===")
            for tag, res in [("180x100 (1x)", results_1x[stem]), ("360x200 (2x)", results_2x[stem])]:
                print(f"  [{tag}]")
                for k, im in res.items():
                    print(f"    {k:14s}: {measure_metrics(im)}")

        browser.close()

    make_comparison_board(
        results_1x, 180, 100, zoom_mode="full2x",
        board_title="1x 卡片缩略图清晰度对比（180×100，Windows 100% 屏最严苛场景）",
        save_path=OPT_DIR / "compare_1x_180x100.png",
    )
    make_comparison_board(
        results_2x, 360, 200, zoom_mode="center2x",
        board_title="2x 高清缩略图清晰度对比（360×200，Retina / 2x 屏场景）",
        save_path=OPT_DIR / "compare_2x_360x200.png",
    )


if __name__ == "__main__":
    main()
