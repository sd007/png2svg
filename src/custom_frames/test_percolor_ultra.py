#!/usr/bin/env python
"""Test Breakthrough Per-Color Binary Stacked Tracing + Exact Text Diff Diagnosis."""
import base64
import io
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

sys.path.insert(0, r"E:\docer-res\_work_vtracer_400\route_a_pro")
from vtracer_pro import edge_bleed_rgb, lab_luma_denoise, run_vtracer_raw

sys.path.insert(0, r"E:\docer-res\_work_vtracer_400\custom_frames")
from build_scheme1 import (
    FRAMES,
    detect_line_yspans,
    erase_text_for_graphics,
    eval_text_box_psnr,
    extract_fonttools_svg_paths,
    fit_best_font_size,
    locate_line_glyphs,
)
from build_ultra import (
    encode_relative_int_path,
    extract_ultra_text_paths,
    quantize_lab_accent_safe,
)
from convert_frames import evaluate_on_foreground, upscale_rgba_premul


def trace_binary_mask_to_rel_d(mask_u8: np.ndarray, filter_speckle: int, simplify: float, coord_scale: float) -> str:
    """Trace a single binary mask (255 = fg, 0 = bg) using VTracer binary spline mode -> minimal relative int path."""
    if not mask_u8.any():
        return ""
    # Pure black (0,0,0,255) on transparent (255,255,255,0) -> VTracer traces the exact 1-color binary mask!
    H, W = mask_u8.shape
    img = np.zeros((H, W, 4), dtype=np.uint8)
    fg = mask_u8 > 0
    img[~fg, :3] = 255
    img[fg, 3] = 255
    raw = run_vtracer_raw(
        img,
        dict(
            mode="spline",
            hierarchical="cutout",
            color_precision=8,
            layer_difference=64,
            filter_speckle=filter_speckle,
            max_colors=None,
            simplify=simplify,
            path_precision=1,
            optimize=2,
        ),
    )
    # Extract all non-white paths and merge into ONE relative-integer path string!
    parts = []
    for pm in re.finditer(r"<path\b([^>]*?)/>", raw):
        attrs = pm.group(1)
        fm = re.search(r'fill="([^"]+)"', attrs)
        if fm and fm.group(1).upper() in ("#FFFFFF", "#FFF"):
            continue
        dm = re.search(r'd="([^"]+)"', attrs)
        if not dm:
            continue
        tx = ty = 0.0
        tm = re.search(r'transform="translate\(([^,)]+)[,\s]+([^)]+)\)"', attrs)
        if tm:
            tx, ty = float(tm.group(1)), float(tm.group(2))
        rd = encode_relative_int_path(dm.group(1), scale=coord_scale, tx=tx, ty=ty)
        if rd:
            parts.append(rd)
    if not parts:
        return ""
    return encode_relative_int_path("".join(parts), scale=1.0)


def build_stacked_percolor_svg(
    q_rgb: np.ndarray,
    solid_mask: np.ndarray,
    disp_w: int,
    disp_h: int,
    filter_speckle: int = 4,
    simplify: float = 1.4,
    coord_scale: float = 0.5,
    mode: str = "underlap",  # "underlap" or "cumulative"
) -> tuple[str, int]:
    """Trace each unique quantized color via exact binary VTracer in largest-to-smallest painter's order.
    Guarantees EXACTLY K <path> elements, ZERO hallucinated colors, ZERO white seams!"""
    H, W = solid_mask.shape
    fg_rgb = q_rgb[solid_mask]
    uniq_cols, counts = np.unique(fg_rgb, axis=0, return_counts=True)
    # Sort descending by pixel count (largest base layer at bottom, smallest vivid highlights on top!)
    order = np.argsort(-counts)
    uniq_cols = uniq_cols[order]
    K = len(uniq_cols)

    # Map every pixel to its layer rank 0..K-1 (-1 for background)
    rank_map = np.full((H, W), -1, dtype=np.int16)
    for rank, col in enumerate(uniq_cols):
        m = solid_mask & (q_rgb[:, :, 0] == col[0]) & (q_rgb[:, :, 1] == col[1]) & (q_rgb[:, :, 2] == col[2])
        rank_map[m] = rank

    kernel3 = np.ones((3, 3), dtype=np.uint8)
    paths = []
    for rank, col in enumerate(uniq_cols):
        if rank == 0:
            # Base layer = ENTIRE solid silhouette (1 clean outer boundary, 0 internal seams!)
            layer_mask = (solid_mask.astype(np.uint8) * 255)
        elif mode == "cumulative":
            layer_mask = ((rank_map >= rank).astype(np.uint8) * 255)
        else:
            # Own pixels, slightly dilated by 1px ONLY into already-painted lower layers (rank_map >= 0 & < rank)
            # OR into higher layers (which will paint over it anyway!) -> eliminates all AA hairline gaps!
            own = (rank_map == rank).astype(np.uint8) * 255
            dil = cv2.dilate(own, kernel3, iterations=1)
            # Only allow dilation where solid_mask is True AND (rank_map != -1), never bleed outside silhouette!
            # And to avoid eating lower layer's visible edge, ONLY dilate into HIGHER layers (rank_map > rank)
            # Wait: higher layers paint OVER this layer anyway! So dilating into rank_map >= rank covers seams cleanly!
            layer_mask = np.where((own > 0) | ((dil > 0) & (rank_map > rank)), 255, 0).astype(np.uint8)

        d_str = trace_binary_mask_to_rel_d(layer_mask, filter_speckle, simplify, coord_scale)
        if not d_str:
            continue
        hx = f"#{col[0]:02X}{col[1]:02X}{col[2]:02X}"
        if hx[1] == hx[2] and hx[3] == hx[4] and hx[5] == hx[6]:
            hx = f"#{hx[1]}{hx[3]}{hx[5]}"
        paths.append(f'<path fill="{hx}" d="{d_str}"/>')

    nw = int(round(W * coord_scale))
    nh = int(round(H * coord_scale))
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{disp_w}" height="{disp_h}" '
        f'viewBox="0 0 {nw} {nh}">{"".join(paths)}</svg>'
    )
    return svg, len(paths)


def main():
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 708, "height": 390})

        def render(svg_s: str, w: int, h: int) -> np.ndarray:
            pg.set_viewport_size({"width": w, "height": h})
            b64 = base64.b64encode(svg_s.encode("utf-8")).decode("ascii")
            pg.set_content(
                f'<html><body style="margin:0;background:transparent;">'
                f'<img src="data:image/svg+xml;base64,{b64}" width="{w}" height="{h}" style="display:block;"/>'
                f'</body></html>'
            )
            return np.asarray(Image.open(io.BytesIO(pg.screenshot(omit_background=True))).convert("RGBA"))

        # 1. Check text diff (old vs ultra coord_mult=4, 8, 10)
        for spec in FRAMES:
            stem = spec["stem"]
            src = np.asarray(Image.open(spec["src_path"]).convert("RGBA"), dtype=np.uint8)
            H, W = src.shape[:2]
            x0, y0, x1, y1 = spec["text_box"]
            spans = detect_line_yspans(src[y0:y1, x0:x1, 3], y0, len(spec["lines"]))
            sz, _ = fit_best_font_size(src[:, :, 3], spec["lines"][0], spans[0][0], spans[0][1], x0, x1, spec["font_path"], spec["size_range"])
            pl = []
            for ls, (ly0, ly1) in zip(spec["lines"], spans):
                pl.extend(locate_line_glyphs(src[:, :, 3], ls, ly0, ly1, x0, x1, spec["font_path"], sz))

            s_old = extract_fonttools_svg_paths(spec["font_path"], spec["font_index"], sz, pl, "#000000")
            svg_old = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">{s_old}</svg>'
            r_old = render(svg_old, W, H)
            print(f"\n[{stem}] TEXT CHECK: old={len(s_old)/1024:.1f}KB PSNR={eval_text_box_psnr(src, r_old, spec['text_box']):.2f}dB")
            for cm in (4, 8, 10):
                s_new = extract_ultra_text_paths(spec["font_path"], spec["font_index"], sz, pl, "#000000", coord_mult=cm)
                svg_new = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">{s_new}</svg>'
                r_new = render(svg_new, W, H)
                diff = np.abs(r_old.astype(float) - r_new.astype(float))[y0:y1, x0:x1]
                print(f"   cm={cm:2d} -> {len(s_new)/1024:.1f}KB | PSNR={eval_text_box_psnr(src, r_new, spec['text_box']):.2f}dB | maxdiff_vs_old={diff.max():.0f} meandiff={diff.mean():.3f}")

            # 2. Test PER-COLOR BINARY STACKED TRACING!
            gfx = erase_text_for_graphics(src, spec["text_box"])
            up2 = upscale_rgba_premul(gfx, 2)
            H2, W2 = up2.shape[:2]
            a2 = up2[:, :, 3]
            rgb2 = edge_bleed_rgb(up2, solid_thresh=145, max_dist=10.0)
            luma2 = lab_luma_denoise(rgb2, passes=1, d=5, luma_sigma=14.0, sigma_space=2.5)
            solid2 = a2 >= 115
            txt_svg = extract_ultra_text_paths(spec["font_path"], spec["font_index"], sz, pl, "#000000", coord_mult=4)
            txt_kb = len(txt_svg.encode()) / 1024.0

            cfgs = (
                [
                    ("K6_s1.4_1x_ul", 6, 11.0, 1.4, 5, 0.5, "underlap"),
                    ("K8_s1.3_1x_ul", 8, 9.0, 1.3, 4, 0.5, "underlap"),
                    ("K8_s1.6_1x_ul", 8, 9.0, 1.6, 5, 0.5, "underlap"),
                    ("K10_s1.3_1x_ul", 10, 7.5, 1.3, 4, 0.5, "underlap"),
                    ("K10_s1.3_1x_cu", 10, 7.5, 1.3, 4, 0.5, "cumulative"),
                ]
                if stem == "willow_swallow_ring"
                else [
                    ("K10_s1.6_1x_ul", 10, 10.0, 1.6, 6, 0.5, "underlap"),
                    ("K12_s1.4_1x_ul", 12, 8.5, 1.4, 5, 0.5, "underlap"),
                    ("K14_s1.4_1x_ul", 14, 7.5, 1.4, 5, 0.5, "underlap"),
                    ("K16_s1.3_1x_ul", 16, 6.5, 1.3, 4, 0.5, "underlap"),
                    ("K16_s1.3_1x_cu", 16, 6.5, 1.3, 4, 0.5, "cumulative"),
                    ("K20_s1.3_1x_ul", 20, 5.5, 1.3, 4, 0.5, "underlap"),
                ]
            )
            print(f"[{stem}] PER-COLOR BINARY STACKED TRACING (txt={txt_kb:.1f}KB):")
            for label, k_col, min_de, simp, fs, cs, mode in cfgs:
                q_rgb = quantize_lab_accent_safe(luma2, solid2, k_colors=k_col, min_de=min_de)
                gfx_svg, n_p = build_stacked_percolor_svg(q_rgb, solid2, W, H, fs, simp, cs, mode)
                full_svg = gfx_svg.replace("</svg>", f"{txt_svg}</svg>", 1)
                r = render(full_svg, W, H)
                m = evaluate_on_foreground(src, r)
                tpsnr = eval_text_box_psnr(src, r, spec["text_box"])
                tot_kb = len(full_svg.encode()) / 1024.0
                gfx_kb = len(gfx_svg.encode()) / 1024.0
                print(
                    f"  {label:15s} | total={tot_kb:5.1f}KB (图{gfx_kb:4.1f}+字{txt_kb:3.1f}) | "
                    f"{n_p:2d}p | PSNR {m['psnr']:5.2f} | FG {m['fg_psnr']:5.2f} | "
                    f"文字 {tpsnr:5.2f} | dE {m['dE']:4.2f} | dCh {m['accent_dchroma']:4.1f}"
                )
        b.close()


if __name__ == "__main__":
    main()
