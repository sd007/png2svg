#!/usr/bin/env python
"""Sweep 0.5px-precision (2x integer space) ultra-compact configs to find the TRUE quality-preserving size limit!"""
import base64
import gzip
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
from vtracer_pro import edge_bleed_rgb, lab_luma_denoise, make_rgba_input, run_vtracer_raw

sys.path.insert(0, r"E:\docer-res\_work_vtracer_400\custom_frames")
from build_scheme1 import (
    FRAMES,
    detect_line_yspans,
    erase_text_for_graphics,
    eval_text_box_psnr,
    fit_best_font_size,
    locate_line_glyphs,
)
from build_ultra import extract_ultra_text_paths
from convert_frames import evaluate_on_foreground, upscale_rgba_premul
from sweep_limit import compress_svg_paths_preserve_order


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

            # Text in 0.25px int (cm=4) & 0.1px int (cm=10)
            txt4 = extract_ultra_text_paths(spec["font_path"], spec["font_index"], sz, pl, "#000000", coord_mult=4)
            txt10 = extract_ultra_text_paths(spec["font_path"], spec["font_index"], sz, pl, "#000000", coord_mult=10)

            gfx = erase_text_for_graphics(src, spec["text_box"])
            up2 = upscale_rgba_premul(gfx, 2)
            H2, W2 = up2.shape[:2]
            a2 = up2[:, :, 3]
            rgb2 = edge_bleed_rgb(up2, solid_thresh=145, max_dist=10.0)
            luma2 = lab_luma_denoise(rgb2, passes=1, d=5, luma_sigma=14.0, sigma_space=2.5)
            luma2_s = lab_luma_denoise(rgb2, passes=2, d=7, luma_sigma=20.0, sigma_space=3.5)

            print(f"\n================ {stem} (2x 0.5px-precision int sweep) ================")
            # (name, rgb, vkw, coord_scale, merge_same, merge_de, min_area, txt_svg)
            tests = [
                ("1_lite_lossless_2xint", luma2,
                 dict(mode="spline", hierarchical="cutout", color_precision=6, layer_difference=18, filter_speckle=5, max_colors=None, simplify=1.2, path_precision=1, optimize=2),
                 1.0, True, 0.0, 0.0, txt10),
                ("2_cut_ld24_s1.5_de4", luma2,
                 dict(mode="spline", hierarchical="cutout", color_precision=6, layer_difference=24, filter_speckle=6, max_colors=None, simplify=1.5, path_precision=1, optimize=2),
                 1.0, True, 4.0, 0.0, txt10),
                ("3_cut_ld30_s1.8_de5", luma2,
                 dict(mode="spline", hierarchical="cutout", color_precision=5, layer_difference=30, filter_speckle=7, max_colors=None, simplify=1.8, path_precision=1, optimize=2),
                 1.0, True, 5.0, 2.0, txt4),
                ("4_cut_ld36_s2.0_de6", luma2_s,
                 dict(mode="spline", hierarchical="cutout", color_precision=5, layer_difference=36, filter_speckle=8, max_colors=None, simplify=2.0, path_precision=1, optimize=2),
                 1.0, True, 6.0, 3.0, txt4),
                ("5_cut_ld44_s2.4_de7", luma2_s,
                 dict(mode="spline", hierarchical="cutout", color_precision=5, layer_difference=44, filter_speckle=10, max_colors=None, simplify=2.4, path_precision=1, optimize=2),
                 1.0, True, 7.0, 4.0, txt4),
                ("6_cut_ld30_s1.8_1.5xint", luma2,
                 dict(mode="spline", hierarchical="cutout", color_precision=5, layer_difference=30, filter_speckle=7, max_colors=None, simplify=1.8, path_precision=1, optimize=2),
                 0.75, True, 5.0, 2.0, txt4),
                ("7_stk_ld28_s1.8_de5", luma2_s,
                 dict(mode="spline", hierarchical="stacked", color_precision=5, layer_difference=28, filter_speckle=8, max_colors=None, simplify=1.8, path_precision=1, optimize=2),
                 1.0, False, 5.0, 3.0, txt4),
                ("8_stk_ld38_s2.2_de6", luma2_s,
                 dict(mode="spline", hierarchical="stacked", color_precision=5, layer_difference=38, filter_speckle=10, max_colors=None, simplify=2.2, path_precision=1, optimize=2),
                 1.0, False, 6.0, 4.0, txt4),
            ]
            for name, irgb, vkw, cs, msame, mde, marea, tsvg in tests:
                raw = run_vtracer_raw(make_rgba_input(irgb, a2, 115), vkw)
                gfx_svg, np_c = compress_svg_paths_preserve_order(
                    raw, W2, H2, W, H,
                    coord_scale=cs, merge_all_same_fill=msame,
                    merge_de_thresh=mde, min_bbox_area=marea,
                )
                # Map text (in 1x W x H) to viewBox (W2*cs x H2*cs = 2*cs times 1x!)
                t_sc = 2.0 * cs
                tw = tsvg if abs(t_sc - 1.0) < 1e-6 else f'<g transform="scale({t_sc:g})">{tsvg}</g>'
                full_svg = gfx_svg.replace("</svg>", f"{tw}</svg>", 1)
                r = render(full_svg, W, H)
                m = evaluate_on_foreground(src, r)
                tpsnr = eval_text_box_psnr(src, r, spec["text_box"])
                tot_b = len(full_svg.encode("utf-8"))
                gfx_b = len(gfx_svg.encode("utf-8"))
                gz_b = len(gzip.compress(full_svg.encode("utf-8"), compresslevel=9))
                print(
                    f"  {name:24s} | tot={tot_b/1024:5.1f}KB (图{gfx_b/1024:4.1f}+字{(tot_b-gfx_b)/1024:3.1f}) "
                    f"gz={gz_b/1024:4.1f}KB | {np_c:3d}p | PSNR {m['psnr']:5.2f} | FG {m['fg_psnr']:5.2f} | "
                    f"文字 {tpsnr:5.2f} | dE {m['dE']:4.2f} | dCh {m['accent_dchroma']:4.1f}"
                )
        b.close()


if __name__ == "__main__":
    main()
