#!/usr/bin/env python
"""Build final Ultra-Compact High-Detail SVGs for both decorative text frames + update standalone HTML."""
import base64
import gzip
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

sys.path.insert(0, r"E:\docer-res\_work_vtracer_400\route_a_pro")
from vtracer_pro import edge_bleed_rgb, lab_luma_denoise, make_rgba_input, run_vtracer_raw

sys.path.insert(0, r"E:\docer-res\_work_vtracer_400\custom_frames")
from build_scheme1 import (
    FRAMES,
    b64_gzip_text,
    b64_lossless_webp,
    b64_thumb,
    detect_line_yspans,
    erase_text_for_graphics,
    eval_text_box_psnr,
    fit_best_font_size,
    locate_line_glyphs,
)
from build_ultra import build_final_html
from convert_frames import evaluate_on_foreground, upscale_rgba_premul
from test_flat_ultra import build_ultra_text, compress_gfx_ultra

OUT_DIR = Path(r"E:\docer-res\_work_vtracer_400\custom_frames")
(OUT_DIR / "svg_ultra").mkdir(exist_ok=True)


def main():
    records = []
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 708, "height": 390})

        def render(svg_s: str, w: int, h: int, bg: str = "transparent") -> np.ndarray:
            pg.set_viewport_size({"width": w, "height": h})
            b64 = base64.b64encode(svg_s.encode("utf-8")).decode("ascii")
            pg.set_content(
                f'<html><body style="margin:0;background:{bg};">'
                f'<img src="data:image/svg+xml;base64,{b64}" width="{w}" height="{h}" style="display:block;"/>'
                f'</body></html>'
            )
            return np.asarray(Image.open(io.BytesIO(pg.screenshot(omit_background=(bg == "transparent")))).convert("RGBA"))

        for spec in FRAMES:
            stem = spec["stem"]
            src_rgba = np.asarray(Image.open(spec["src_path"]).convert("RGBA"), dtype=np.uint8)
            H, W = src_rgba.shape[:2]
            x0, y0, x1, y1 = spec["text_box"]

            sub = src_rgba[y0:y1, x0:x1]
            col = np.median(sub[:, :, :3][sub[:, :, 3] >= 220], axis=0).astype(int)
            fill_hex = f"#{col[0]:02X}{col[1]:02X}{col[2]:02X}"

            spans = detect_line_yspans(sub[:, :, 3], y0, len(spec["lines"]))
            best_sz, _ = fit_best_font_size(
                src_rgba[:, :, 3], spec["lines"][0], spans[0][0], spans[0][1],
                x0, x1, spec["font_path"], spec["size_range"],
            )
            all_placed = []
            for line_str, (ly0, ly1) in zip(spec["lines"], spans):
                all_placed.extend(
                    locate_line_glyphs(src_rgba[:, :, 3], line_str, ly0, ly1, x0, x1, spec["font_path"], best_sz)
                )

            # Ultra-compact relative integer TrueType text (0.25px precision, flat-quad -> h/v/l, <use> dedup)
            ultra_text_svg = build_ultra_text(
                spec["font_path"], spec["font_index"], best_sz, all_placed, fill_hex,
                coord_mult=4, flat_tol=0.55,
            )
            txt_bytes = len(ultra_text_svg.encode("utf-8"))

            # Pure graphic border with text erased
            gfx_rgba = erase_text_for_graphics(src_rgba, spec["text_box"])
            up2 = upscale_rgba_premul(gfx_rgba, 2)
            H2, W2 = up2.shape[:2]
            a2 = up2[:, :, 3]
            rgb2 = edge_bleed_rgb(up2, solid_thresh=145, max_dist=10.0)
            luma2 = lab_luma_denoise(rgb2, passes=1, d=5, luma_sigma=14.0, sigma_space=2.5)

            # Fine-tuned Pareto-optimal settings (detail-preserving extreme compression!)
            if stem == "willow_swallow_ring":
                # 11.0 KB total (图 5.3 + 字 5.6, gzip 5.2 KB), PSNR 32.10 dB, ΔE 6.27, 18 colors
                vkw = dict(
                    mode="spline", hierarchical="cutout", color_precision=5,
                    layer_difference=30, filter_speckle=7, max_colors=None,
                    simplify=1.8, path_precision=1, optimize=2,
                )
                mde, ftol = 5.5, 1.0
            else:
                # Test ld=27 (detail-preserving sweet spot around ~24 KB!)
                vkw = dict(
                    mode="spline", hierarchical="cutout", color_precision=6,
                    layer_difference=27, filter_speckle=6, max_colors=None,
                    simplify=1.65, path_precision=1, optimize=2,
                )
                mde, ftol = 5.0, 0.95

            raw_svg = run_vtracer_raw(make_rgba_input(luma2, a2, 115), vkw)
            gfx_svg, n_colors = compress_gfx_ultra(
                raw_svg, W2, H2, W, H, coord_scale=1.0,
                merge_de_thresh=mde, flat_tol=ftol, smooth_tol=1,
            )
            full_svg = gfx_svg.replace("</svg>", f'<g transform="scale(2)">{ultra_text_svg}</g></svg>', 1)
            out_svg_path = OUT_DIR / "svg_ultra" / f"{stem}_ultra.svg"
            out_svg_path.write_text(full_svg, encoding="utf-8")

            u_rend = render(full_svg, W, H)
            u_eval = evaluate_on_foreground(src_rgba, u_rend)
            u_tpsnr = eval_text_box_psnr(src_rgba, u_rend, spec["text_box"])
            tot_b = len(full_svg.encode("utf-8"))
            gfx_b = len(gfx_svg.encode("utf-8"))
            gz_b = len(gzip.compress(full_svg.encode("utf-8"), compresslevel=9))
            gfx_gz_b = len(gzip.compress(gfx_svg.encode("utf-8"), compresslevel=9))

            u_m = dict(
                kb=round(tot_b / 1024.0, 1),
                gfx_kb=round(gfx_b / 1024.0, 1),
                text_kb=round(txt_bytes / 1024.0, 1),
                gz_kb=round(gz_b / 1024.0, 1),
                gfx_gz_kb=round(gfx_gz_b / 1024.0, 1),
                paths=full_svg.count("<path"),
                colors=n_colors,
                psnr=round(u_eval["psnr"], 2),
                fg_psnr=round(u_eval["fg_psnr"], 2),
                text_psnr=u_tpsnr,
                ssim=round(u_eval["ssim"], 4),
                dE=round(u_eval["dE"], 2),
                accent_dchroma=round(u_eval["accent_dchroma"], 2),
            )

            # Evaluate existing HQ / Lite / Old SVGs
            s1_hq_svg = (OUT_DIR / "svg_scheme1_hq" / f"{stem}_truefont_hq.svg").read_text(encoding="utf-8")
            s1_lite_svg = (OUT_DIR / "svg_scheme1_lite" / f"{stem}_truefont_lite.svg").read_text(encoding="utf-8")
            old_vt_svg = (OUT_DIR / "svg_hq" / f"{stem}_hq.svg").read_text(encoding="utf-8")

            def eval_ex(svg_str, text_kb_est):
                r_img = render(svg_str, W, H)
                m = evaluate_on_foreground(src_rgba, r_img)
                tp = eval_text_box_psnr(src_rgba, r_img, spec["text_box"])
                kb = round(len(svg_str.encode("utf-8")) / 1024.0, 1)
                return dict(
                    kb=kb, gfx_kb=round(max(kb - text_kb_est, 0.0), 1), text_kb=text_kb_est,
                    gz_kb=round(len(gzip.compress(svg_str.encode("utf-8"), 9)) / 1024.0, 1),
                    paths=svg_str.count("<path"), colors="-",
                    psnr=round(m["psnr"], 2), fg_psnr=round(m["fg_psnr"], 2),
                    text_psnr=tp, ssim=round(m["ssim"], 4), dE=round(m["dE"], 2),
                ), r_img

            t_old_kb = 16.2 if stem == "willow_swallow_ring" else 20.0
            m_hq, r_hq = eval_ex(s1_hq_svg, t_old_kb)
            m_lite, _ = eval_ex(s1_lite_svg, t_old_kb)
            m_old, _ = eval_ex(old_vt_svg, 0.0)

            print(
                f"[{stem}]\n"
                f"  Old VTracer : {m_old['kb']:5.1f} KB (gz {m_old['gz_kb']:4.1f} KB) | PSNR {m_old['psnr']:5.2f} | Text {m_old['text_psnr']:5.2f}\n"
                f"  Scheme1 HQ  : {m_hq['kb']:5.1f} KB (gz {m_hq['gz_kb']:4.1f} KB, 图{m_hq['gfx_kb']}+字{m_hq['text_kb']}) | PSNR {m_hq['psnr']:5.2f} | Text {m_hq['text_psnr']:5.2f} | dE {m_hq['dE']}\n"
                f"  Scheme1 Lite: {m_lite['kb']:5.1f} KB (gz {m_lite['gz_kb']:4.1f} KB, 图{m_lite['gfx_kb']}+字{m_lite['text_kb']}) | PSNR {m_lite['psnr']:5.2f} | Text {m_lite['text_psnr']:5.2f} | dE {m_lite['dE']}\n"
                f"  ULTRA FINAL : {u_m['kb']:5.1f} KB (gz {u_m['gz_kb']:4.1f} KB, 图{u_m['gfx_kb']}+字{u_m['text_kb']}, {u_m['colors']}色) | PSNR {u_m['psnr']:5.2f} | FG {u_m['fg_psnr']:5.2f} | Text {u_m['text_psnr']:5.2f} | dE {u_m['dE']} | SSIM {u_m['ssim']}\n"
                f"  If <text>   : ~{u_m['gfx_kb'] + 0.5:4.1f} KB (gz ~{u_m['gfx_gz_kb'] + 0.3:3.1f} KB, requires local YaHei font)"
            )

            # Build crisp visual proof sheet (Row 1: Full frame Orig vs HQ vs Ultra; Row 2: 2.5x zoom detail crop!)
            bg_w = Image.new("RGBA", (W, H), (255, 255, 255, 255))
            p_orig = Image.alpha_composite(bg_w, Image.open(spec["src_path"]).convert("RGBA")).convert("RGB")
            p_hq = Image.alpha_composite(bg_w, Image.fromarray(r_hq)).convert("RGB")
            p_ul = Image.alpha_composite(bg_w, Image.fromarray(u_rend)).convert("RGB")

            # Scale full frames down slightly to 460px wide each for compact 3-column sheet
            tw, th = 460, int(round(460 * H / W))
            f1 = p_orig.resize((tw, th), Image.Resampling.LANCZOS)
            f2 = p_hq.resize((tw, th), Image.Resampling.LANCZOS)
            f3 = p_ul.resize((tw, th), Image.Resampling.LANCZOS)

            # 2.5x high-res detail crops rendered directly from SVG!
            sw2, sh2 = int(round(W * 2.5)), int(round(H * 2.5))
            o25 = p_orig.resize((sw2, sh2), Image.Resampling.BICUBIC)
            hq25 = Image.fromarray(render(s1_hq_svg, sw2, sh2, bg="#ffffff")[:, :, :3])
            ul25 = Image.fromarray(render(full_svg, sw2, sh2, bg="#ffffff")[:, :, :3])
            if stem == "willow_swallow_ring":
                # Swallow + willow leaves + top Chinese text
                cx0, cy0 = 470, 95
                cb = (cx0, cy0, cx0 + tw, cy0 + 290)
            else:
                # Bottom-left mountains + gold clouds + pine trees + Chinese text
                cx0, cy0 = 60, 460
                cb = (cx0, cy0, cx0 + tw, cy0 + 290)
            z1, z2, z3 = o25.crop(cb), hq25.crop(cb), ul25.crop(cb)

            bar, gap = 36, 8
            total_w = tw * 3 + gap * 2
            total_h = bar + th + bar + 290
            canvas = Image.new("RGB", (total_w, total_h), (20, 24, 32))
            dr = ImageDraw.Draw(canvas)
            fnt = ImageFont.truetype(r"C:\Windows\Fonts\msyhbd.ttc", 15)
            save_pct = (1.0 - u_m["kb"] / m_hq["kb"]) * 100.0
            headers = [
                (f"1. 原图 PNG ({W}×{H})", (238, 242, 248)),
                (f"2. 高保真版 SVG ({m_hq['kb']} KB · PSNR {m_hq['psnr']} dB)", (115, 232, 155)),
                (f"3. 极致压缩版 SVG ({u_m['kb']} KB · 省{save_pct:.1f}% · PSNR {u_m['psnr']} dB)", (75, 222, 238)),
            ]
            for i_c, ((lbl, col_t), im_f, im_z) in enumerate(zip(headers, [f1, f2, f3], [z1, z2, z3])):
                ox = i_c * (tw + gap)
                dr.text((ox + 10, 8), lbl, fill=col_t, font=fnt)
                canvas.paste(im_f, (ox, bar))
                dr.text((ox + 10, bar + th + 8), "2.5× 局部细节放大（边框纹理 + 描金/柳叶 + 文字笔画）", fill=(175, 185, 200), font=fnt)
                canvas.paste(im_z, (ox, bar + th + bar))
            canvas.save(OUT_DIR / f"ultra_proof_{stem}.png")

            records.append(dict(
                stem=stem, title=spec["title"], src_path=spec["src_path"], w=W, h=H,
                font_info=f"微软雅黑 {best_sz:.1f}px",
                s1_hq=m_hq, s1_lite=m_lite, ultra=u_m, old_vt=m_old,
                s1_hq_svg=s1_hq_svg, s1_lite_svg=s1_lite_svg, ultra_svg=full_svg, old_vt_svg=old_vt_svg,
            ))

        b.close()

    out_html = OUT_DIR / "compare_frames_2.html"
    build_final_html(records, out_html)

    # Smoke test updated HTML
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        page = b.new_page(viewport={"width": 1440, "height": 900})
        errs = []
        page.on("pageerror", lambda e: errs.append(str(e)))
        page.goto("file:///" + str(out_html).replace("\\", "/"))
        page.wait_for_timeout(500)
        page.locator("#list .card").nth(1).click()
        page.wait_for_timeout(400)
        page.screenshot(path=str(OUT_DIR / "preview_ultra_html.png"))
        hdr_h = page.evaluate("() => document.querySelector('header').getBoundingClientRect().height")
        print(f"HTML_SMOKE: errs={len(errs)} header_h={hdr_h:.1f}px")
        b.close()


if __name__ == "__main__":
    main()
