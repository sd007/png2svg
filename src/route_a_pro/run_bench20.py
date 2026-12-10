#!/usr/bin/env python
"""Run VTracer 1.0 Pro (Route A) benchmark on 20 diverse logos and compare vs legacy opt_whole."""
import base64
import csv
import io
import json
import os
import sys
import time

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from vtracer_pro import evaluate_render, vectorize_pro

SRC = r'E:\docer-res\国际版AI素材库-logo-入库版\LogoPNG'
WORK = r'E:\docer-res\_work_vtracer_400'
OLD_SVG_DIR = os.path.join(WORK, 'svg')
OUT_SVG_DIR = os.path.join(HERE, 'svg')
OUT_RENDER_DIR = os.path.join(HERE, 'render')

os.makedirs(OUT_SVG_DIR, exist_ok=True)
os.makedirs(OUT_RENDER_DIR, exist_ok=True)

# 20 diverse logos spanning 5 style & complexity tiers
SELECTED = [
    # Tier 1: 极简纯色 / 细衬线 / 像素风
    ('loopi',         '极简几何'),
    ('helenaedition', '极细衬线'),
    ('boobit',        '像素抖动'),
    ('ghostaf',       '平滑渐变'),
    # Tier 2: 现代渐变 / 柔和光泽
    ('starla',        '平滑渐变'),
    ('mugstar',       '现代插画'),
    ('sipper',        '现代插画'),
    ('mooncat',       '现代插画'),
    # Tier 3: 卡通吉祥物 / 柔边手绘
    ('almond',        '卡通柔边'),
    ('bunnyloaf',     '卡通柔边'),
    ('cupxx',         '单色插画'),
    ('koalat',        '多彩卡通'),
    # Tier 4: 复杂多彩复古徽章 / 金属立体
    ('ashburn',       '复古多彩'),
    ('codport',       '复古多彩'),
    ('roaston',       '复古多彩'),
    ('sonivx',        '金属立体'),
    # Tier 5: 地狱难度密集木刻雕刻
    ('beaconn',       '地狱雕刻'),
    ('dandon',        '地狱雕刻'),
    ('bellale',       '地狱雕刻'),
    ('bramkeg',       '地狱雕刻'),
]


def main():
    t_all = time.perf_counter()
    results = []

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={'width': 2048, 'height': 2048})

        def render_svg(svg_text: str, w: int = 2048, h: int = 2048) -> np.ndarray:
            b64 = base64.b64encode(svg_text.encode('utf-8')).decode('ascii')
            page.set_content(
                f'<html><body style="margin:0;padding:0;background:transparent;">'
                f'<img src="data:image/svg+xml;base64,{b64}" width="{w}" height="{h}" '
                f'style="display:block;"/></body></html>'
            )
            png_bytes = page.screenshot(omit_background=True)
            return np.asarray(Image.open(io.BytesIO(png_bytes)).convert('RGBA'))

        for idx, (stem, tier_label) in enumerate(SELECTED, 1):
            name = stem + '.png'
            src_path = os.path.join(SRC, name)
            src_rgba = np.asarray(Image.open(src_path).convert('RGBA'), dtype=np.uint8)

            # Evaluate legacy opt_whole SVG under the exact same Chromium renderer
            old_svg_path = os.path.join(OLD_SVG_DIR, stem + '.svg')
            old_svg = open(old_svg_path, encoding='utf-8').read()
            old_rend = render_svg(old_svg, 2048, 2048)
            old_m = evaluate_render(src_rgba, old_rend)
            old_kb = round(len(old_svg.encode('utf-8')) / 1024.0, 1)
            old_paths = old_svg.count('<path')

            # Run VTracer 1.0 Pro (Route A)
            best = vectorize_pro(src_path, render_svg)

            # Save SVG + rendered PNG
            with open(os.path.join(OUT_SVG_DIR, stem + '.svg'), 'w', encoding='utf-8') as fh:
                fh.write(best['svg'])
            Image.fromarray(best['rend'], 'RGBA').save(
                os.path.join(OUT_RENDER_DIR, stem + '.png'), optimize=True
            )

            rec = dict(
                index=idx,
                name=name,
                stem=stem,
                tier=tier_label,
                style=best['style'],
                strategy=best['strategy'],
                psnr=best['psnr'],
                ssim=best['ssim'],
                edge_psnr=best['edge_psnr'],
                mae=best['mae'],
                iou=best['iou'],
                dE=best['dE'],
                accent_dchroma=best['accent_dchroma'],
                sat_drop_pct=best['sat_drop_pct'],
                bytes_svg=best['bytes_svg'],
                svg_kb=best['svg_kb'],
                paths=best['paths'],
                grads=best['grads'],
                elapsed_s=best['elapsed_s'],
                # Legacy baseline comparison (same renderer)
                old_psnr=round(old_m['psnr'], 2),
                old_ssim=round(old_m['ssim'], 4),
                old_edge_psnr=round(old_m['edge_psnr'], 2),
                old_mae=round(old_m['mae'], 2),
                old_iou=round(old_m['iou'], 4),
                old_dE=round(old_m['dE'], 2),
                old_accent_dchroma=round(old_m['accent_dchroma'], 2),
                old_sat_drop_pct=round(old_m['sat_drop_pct'], 1),
                old_kb=old_kb,
                old_paths=old_paths,
                delta_psnr=round(best['psnr'] - old_m['psnr'], 2),
                delta_ssim=round(best['ssim'] - old_m['ssim'], 4),
                delta_edge=round(best['edge_psnr'] - old_m['edge_psnr'], 2),
                tried=best['tried'],
            )
            results.append(rec)
            print(
                f"[{idx:2d}/20] {stem:14s} ({tier_label:4s} -> {best['style']:17s}) | "
                f"PSNR {rec['old_psnr']:5.2f} -> {rec['psnr']:5.2f} ({rec['delta_psnr']:+5.2f}) | "
                f"dE {rec['old_dE']:4.2f} -> {rec['dE']:4.2f} | "
                f"dCh {rec['accent_dchroma']:4.1f} (drop {rec['sat_drop_pct']:+5.1f}%) | "
                f"{rec['svg_kb']:6.1f}KB ({rec['paths']:5d}p, {rec['grads']}g) | "
                f"{rec['strategy']} | {rec['elapsed_s']:.1f}s",
                flush=True,
            )

        browser.close()

    total_s = round(time.perf_counter() - t_all, 1)
    summary = dict(
        total=len(results),
        elapsed_s=total_s,
        psnr_mean=round(float(np.mean([r['psnr'] for r in results])), 2),
        old_psnr_mean=round(float(np.mean([r['old_psnr'] for r in results])), 2),
        delta_psnr_mean=round(float(np.mean([r['delta_psnr'] for r in results])), 2),
        ssim_mean=round(float(np.mean([r['ssim'] for r in results])), 4),
        old_ssim_mean=round(float(np.mean([r['old_ssim'] for r in results])), 4),
        edge_psnr_mean=round(float(np.mean([r['edge_psnr'] for r in results])), 2),
        old_edge_psnr_mean=round(float(np.mean([r['old_edge_psnr'] for r in results])), 2),
        delta_edge_mean=round(float(np.mean([r['delta_edge'] for r in results])), 2),
        mae_mean=round(float(np.mean([r['mae'] for r in results])), 2),
        old_mae_mean=round(float(np.mean([r['old_mae'] for r in results])), 2),
        dE_mean=round(float(np.mean([r['dE'] for r in results])), 2),
        old_dE_mean=round(float(np.mean([r['old_dE'] for r in results])), 2),
        iou_mean=round(float(np.mean([r['iou'] for r in results])), 4),
        old_iou_mean=round(float(np.mean([r['old_iou'] for r in results])), 4),
        svg_kb_mean=round(float(np.mean([r['svg_kb'] for r in results])), 1),
        old_kb_mean=round(float(np.mean([r['old_kb'] for r in results])), 1),
        improved_psnr=int(sum(1 for r in results if r['delta_psnr'] > 0.05)),
        improved_edge=int(sum(1 for r in results if r['delta_edge'] > 0.05)),
        improved_ssim=int(sum(1 for r in results if r['delta_ssim'] > 0.0002)),
    )

    with open(os.path.join(HERE, 'metrics.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(summary=summary, results=results), fh, ensure_ascii=False, indent=2)

    csv_keys = [
        'index', 'name', 'stem', 'tier', 'style', 'strategy',
        'psnr', 'old_psnr', 'delta_psnr', 'ssim', 'old_ssim', 'delta_ssim',
        'edge_psnr', 'old_edge_psnr', 'delta_edge', 'dE', 'old_dE',
        'accent_dchroma', 'sat_drop_pct', 'mae', 'old_mae',
        'iou', 'old_iou', 'svg_kb', 'old_kb', 'paths', 'old_paths', 'grads', 'elapsed_s',
    ]
    with open(os.path.join(HERE, 'manifest.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=csv_keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(results)

    print('\n=== ROUTE A PRO (20-LOGO BENCHMARK) SUMMARY ===')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
