#!/usr/bin/env python
"""Find the true Pareto frontier of extreme SVG size optimization while preserving visual detail."""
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
from build_ultra import encode_relative_int_path, extract_ultra_text_paths
from convert_frames import evaluate_on_foreground, upscale_rgba_premul

OUT_DIR = Path(r"E:\docer-res\_work_vtracer_400\custom_frames")


def _hex_to_rgb(hx: str) -> tuple[int, int, int]:
    h = hx.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _short_hex(r: int, g: int, b: int) -> str:
    hx = f"#{r:02X}{g:02X}{b:02X}"
    if hx[1] == hx[2] and hx[3] == hx[4] and hx[5] == hx[6]:
        return f"#{hx[1]}{hx[3]}{hx[5]}"
    return hx


def _path_bbox_area_est(d: str) -> float:
    """Fast estimate of path bounding box area (after integer relative encoding) to drop microscopic specks."""
    # Parse raw coords after translate
    nums = [float(x) for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+)", d)]
    if len(nums) < 4:
        return 0.0
    xs = nums[0::2]
    ys = nums[1::2]
    return (max(xs) - min(xs)) * (max(ys) - min(ys))


import xml.etree.ElementTree as ET


def compress_svg_paths_preserve_order(
    raw_svg: str,
    vb_w: int,
    vb_h: int,
    disp_w: int,
    disp_h: int,
    coord_scale: float = 1.0,
    merge_all_same_fill: bool = False,
    merge_de_thresh: float = 0.0,
    min_bbox_area: float = 0.0,
) -> tuple[str, int]:
    """Full SVGO-grade relative integer path compressor using XML DOM (preserves inherited <g fill> & default #000!)."""
    root = ET.fromstring(raw_svg)
    items = []  # list of [rgb_tuple, d_rel_str, bbox_area]

    def walk(node, inherited_fill: str, inherited_tx: float, inherited_ty: float):
        tag = node.tag.split("}")[-1]
        cur_fill = node.attrib.get("fill", inherited_fill)
        tx, ty = inherited_tx, inherited_ty
        tf = node.attrib.get("transform", "")
        if tf:
            tm = re.search(r"translate\(([^,)\s]+)(?:[,\s]+([^)]+))?\)", tf)
            if tm:
                tx += float(tm.group(1))
                ty += float(tm.group(2)) if tm.group(2) is not None else 0.0
        if tag == "path":
            raw_d = node.attrib.get("d", "")
            if raw_d and cur_fill != "none":
                area = _path_bbox_area_est(raw_d) * (coord_scale ** 2)
                if min_bbox_area <= 0 or area >= min_bbox_area:
                    rel_d = encode_relative_int_path(raw_d, scale=coord_scale, tx=tx, ty=ty)
                    if rel_d and len(rel_d) >= 4:
                        items.append([_hex_to_rgb(cur_fill), rel_d, max(area, 1.0)])
        for child in node:
            walk(child, cur_fill, tx, ty)

    walk(root, "#000000", 0.0, 0.0)

    if not items:
        nw, nh = int(round(vb_w * coord_scale)), int(round(vb_h * coord_scale))
        return f'<svg xmlns="http://www.w3.org/2000/svg" width="{disp_w}" height="{disp_h}" viewBox="0 0 {nw} {nh}"></svg>', 0

    # Optional perceptual color snapping (merges near-identical shades like #CFB98B and #D0BA8C into 1 color!)
    if merge_de_thresh > 0 and len(items) > 1:
        uniq = {}
        for rgb, _, area in items:
            uniq[rgb] = uniq.get(rgb, 0.0) + area
        sorted_cols = sorted(uniq.keys(), key=lambda c: -uniq[c])
        arr = np.array(sorted_cols, dtype=np.uint8).reshape(-1, 1, 3)
        labs = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
        labs[:, 0] *= 100.0 / 255.0
        labs[:, 1] -= 128.0
        labs[:, 2] -= 128.0

        reps = []  # (rgb, lab)
        mapping = {}
        for col, lab in zip(sorted_cols, labs):
            matched = None
            for r_col, r_lab in reps:
                if float(np.linalg.norm(lab - r_lab)) <= merge_de_thresh:
                    matched = r_col
                    break
            if matched is None:
                reps.append((col, lab))
                mapping[col] = col
            else:
                mapping[col] = matched
        for it in items:
            it[0] = mapping[it[0]]

    body = []
    if merge_all_same_fill:
        buckets: dict[tuple[int, int, int], list[str]] = {}
        for rgb, d, _ in items:
            buckets.setdefault(rgb, []).append(d)
        for rgb, ds in buckets.items():
            merged = encode_relative_int_path("".join(ds), scale=1.0)
            body.append(f'<path fill="{_short_hex(*rgb)}" d="{merged}"/>')
    else:
        # Preserve z-order, merge consecutive identical fills
        cur_rgb = None
        cur_ds: list[str] = []
        for rgb, d, _ in items:
            if rgb == cur_rgb:
                cur_ds.append(d)
            else:
                if cur_rgb is not None:
                    merged = encode_relative_int_path("".join(cur_ds), scale=1.0)
                    body.append(f'<path fill="{_short_hex(*cur_rgb)}" d="{merged}"/>')
                cur_rgb = rgb
                cur_ds = [d]
        if cur_rgb is not None:
            merged = encode_relative_int_path("".join(cur_ds), scale=1.0)
            body.append(f'<path fill="{_short_hex(*cur_rgb)}" d="{merged}"/>')

    nw = int(round(vb_w * coord_scale))
    nh = int(round(vb_h * coord_scale))
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{disp_w}" height="{disp_h}" '
        f'viewBox="0 0 {nw} {nh}">{"".join(body)}</svg>'
    )
    return svg, len(body)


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

            # Ultra text (cm=10 -> 0.1px exact, 7.2/8.9 KB; cm=4 -> 0.25px, 6.3/7.7 KB)
            txt4 = extract_ultra_text_paths(spec["font_path"], spec["font_index"], sz, pl, "#000000", coord_mult=4)
            txt10 = extract_ultra_text_paths(spec["font_path"], spec["font_index"], sz, pl, "#000000", coord_mult=10)
            t4_kb = len(txt4.encode()) / 1024.0
            t10_kb = len(txt10.encode()) / 1024.0

            gfx = erase_text_for_graphics(src, spec["text_box"])
            # Prepare 1x and 2x clean inputs
            a1 = gfx[:, :, 3]
            rgb1 = edge_bleed_rgb(gfx, solid_thresh=145, max_dist=8.0)
            luma1 = lab_luma_denoise(rgb1, passes=1, d=5, luma_sigma=14.0, sigma_space=2.5)
            ms1 = cv2.cvtColor(
                cv2.pyrMeanShiftFiltering(cv2.cvtColor(rgb1, cv2.COLOR_RGB2BGR), sp=6, sr=18),
                cv2.COLOR_BGR2RGB,
            )

            up2 = upscale_rgba_premul(gfx, 2)
            H2, W2 = up2.shape[:2]
            a2 = up2[:, :, 3]
            rgb2 = edge_bleed_rgb(up2, solid_thresh=145, max_dist=10.0)
            luma2 = lab_luma_denoise(rgb2, passes=1, d=5, luma_sigma=14.0, sigma_space=2.5)

            print(f"\n================ {stem} (txt4={t4_kb:.1f}KB, txt10={t10_kb:.1f}KB) ================")

            # Test suite: (name, img_rgb, img_a, scale_mult, vtracer_kw, coord_scale, merge_same, merge_de, min_area, txt_svg)
            tests = [
                # Baseline: re-compress existing Lite (2x cutout ld=18 simp=1.2) -> 1x int coords!
                ("A1_2x_cut_ld18_s1.2_1xint", luma2, a2, 2,
                 dict(mode="spline", hierarchical="cutout", color_precision=6, layer_difference=18, filter_speckle=5, max_colors=None, simplify=1.2, path_precision=1, optimize=2),
                 0.5, True, 5.0, 0.0, txt10),
                # 1x native cutout + ld=24..36 + simplify=1.4..2.4
                ("B1_1x_cut_ld24_s1.5", luma1, a1, 1,
                 dict(mode="spline", hierarchical="cutout", color_precision=6, layer_difference=24, filter_speckle=3, max_colors=None, simplify=1.5, path_precision=1, optimize=2),
                 1.0, True, 6.0, 0.0, txt4),
                ("B2_1x_cut_ld32_s1.8", luma1, a1, 1,
                 dict(mode="spline", hierarchical="cutout", color_precision=5, layer_difference=32, filter_speckle=4, max_colors=None, simplify=1.8, path_precision=1, optimize=2),
                 1.0, True, 7.0, 1.5, txt4),
                ("B3_1x_ms_cut_ld28_s1.8", ms1, a1, 1,
                 dict(mode="spline", hierarchical="cutout", color_precision=5, layer_difference=28, filter_speckle=4, max_colors=None, simplify=1.8, path_precision=1, optimize=2),
                 1.0, True, 7.0, 1.5, txt4),
                # 1x native STACKED (fewer shared edges!) + ld=20..36
                ("C1_1x_stk_ld20_s1.5", luma1, a1, 1,
                 dict(mode="spline", hierarchical="stacked", color_precision=6, layer_difference=20, filter_speckle=3, max_colors=None, simplify=1.5, path_precision=1, optimize=2),
                 1.0, False, 5.0, 0.0, txt4),
                ("C2_1x_stk_ld28_s1.8", luma1, a1, 1,
                 dict(mode="spline", hierarchical="stacked", color_precision=5, layer_difference=28, filter_speckle=4, max_colors=None, simplify=1.8, path_precision=1, optimize=2),
                 1.0, False, 6.0, 1.5, txt4),
                ("C3_1x_stk_ld36_s2.2", luma1, a1, 1,
                 dict(mode="spline", hierarchical="stacked", color_precision=5, layer_difference=36, filter_speckle=5, max_colors=None, simplify=2.2, path_precision=1, optimize=2),
                 1.0, False, 8.0, 2.0, txt4),
                ("C4_1x_ms_stk_ld28_s1.8", ms1, a1, 1,
                 dict(mode="spline", hierarchical="stacked", color_precision=5, layer_difference=28, filter_speckle=4, max_colors=None, simplify=1.8, path_precision=1, optimize=2),
                 1.0, False, 7.0, 1.5, txt4),
                # 2x smooth curves compressed into 1x int coords with STACKED!
                ("D1_2x_stk_ld24_s1.8_1xint", luma2, a2, 2,
                 dict(mode="spline", hierarchical="stacked", color_precision=6, layer_difference=24, filter_speckle=8, max_colors=None, simplify=1.8, path_precision=1, optimize=2),
                 0.5, False, 6.0, 1.5, txt10),
                ("D2_2x_stk_ld32_s2.2_1xint", luma2, a2, 2,
                 dict(mode="spline", hierarchical="stacked", color_precision=5, layer_difference=32, filter_speckle=10, max_colors=None, simplify=2.2, path_precision=1, optimize=2),
                 0.5, False, 8.0, 2.0, txt4),
            ]

            for name, irgb, ia, sm, vkw, cs, msame, mde, marea, tsvg in tests:
                raw = run_vtracer_raw(make_rgba_input(irgb, ia, 115), vkw)
                gfx_svg, np_c = compress_svg_paths_preserve_order(
                    raw, W * sm, H * sm, W, H,
                    coord_scale=cs, merge_all_same_fill=msame,
                    merge_de_thresh=mde, min_bbox_area=marea,
                )
                full_svg = gfx_svg.replace("</svg>", f"{tsvg}</svg>", 1)
                r = render(full_svg, W, H)
                m = evaluate_on_foreground(src, r)
                tpsnr = eval_text_box_psnr(src, r, spec["text_box"])
                tot_b = len(full_svg.encode("utf-8"))
                gfx_b = len(gfx_svg.encode("utf-8"))
                gz_b = len(gzip.compress(full_svg.encode("utf-8"), compresslevel=9))
                print(
                    f"  {name:26s} | tot={tot_b/1024:5.1f}KB (图{gfx_b/1024:4.1f}+字{(tot_b-gfx_b)/1024:3.1f}) "
                    f"gz={gz_b/1024:4.1f}KB | {np_c:3d}p | PSNR {m['psnr']:5.2f} | FG {m['fg_psnr']:5.2f} | "
                    f"文字 {tpsnr:5.2f} | dE {m['dE']:4.2f} | dCh {m['accent_dchroma']:4.1f}"
                )
        b.close()


if __name__ == "__main__":
    main()
