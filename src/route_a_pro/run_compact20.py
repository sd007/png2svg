#!/usr/bin/env python
"""Generate the 2K Sweet-Spot Compact SVG tier (-80%+ size) for all 20 logos and update metrics.json."""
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

from vtracer_pro import vectorize_compact

SRC_DIR = r'E:\docer-res\国际版AI素材库-logo-入库版\LogoPNG'
METRICS_PATH = os.path.join(HERE, 'metrics.json')
LITE_SVG_DIR = os.path.join(HERE, 'svg_lite')
LITE_RENDER_DIR = os.path.join(HERE, 'render_lite')
os.makedirs(LITE_SVG_DIR, exist_ok=True)
os.makedirs(LITE_RENDER_DIR, exist_ok=True)


def main():
    t_all = time.perf_counter()
    data = json.load(open(METRICS_PATH, encoding='utf-8'))
    results = data['results']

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

        for idx, r in enumerate(results, 1):
            stem = r['stem']
            src_path = os.path.join(SRC_DIR, r['name'])
            best = vectorize_compact(src_path, render_svg)

            with open(os.path.join(LITE_SVG_DIR, stem + '.svg'), 'w', encoding='utf-8') as fh:
                fh.write(best['svg'])
            Image.fromarray(best['rend']).save(os.path.join(LITE_RENDER_DIR, stem + '.png'))

            pct_kb = round(best['svg_kb'] / max(r['svg_kb'], 0.1) * 100.0, 1)
            save_pct = round(100.0 - pct_kb, 1)

            r['lite_strategy'] = best['strategy']
            r['lite_psnr'] = best['psnr']
            r['lite_ssim'] = best['ssim']
            r['lite_edge_psnr'] = best['edge_psnr']
            r['lite_mae'] = best['mae']
            r['lite_iou'] = best['iou']
            r['lite_dE'] = best['dE']
            r['lite_accent_dchroma'] = best['accent_dchroma']
            r['lite_sat_drop_pct'] = best['sat_drop_pct']
            r['lite_kb'] = best['svg_kb']
            r['lite_paths'] = best['paths']
            r['lite_grads'] = best['grads']
            r['lite_pct_kb'] = pct_kb
            r['lite_save_pct'] = save_pct
            r['lite_elapsed_s'] = best['elapsed_s']

            print(
                f"[{idx:2d}/20] {stem:14s} | "
                f"KB {r['svg_kb']:6.1f} -> {best['svg_kb']:6.1f} (-{save_pct:4.1f}%) | "
                f"PSNR {r['psnr']:5.2f} -> {best['psnr']:5.2f} | "
                f"SSIM {best['ssim']:.4f} | dE {best['dE']:4.2f} | "
                f"{best['paths']:4d}p ({best['grads']}g) | {best['strategy']} | {best['elapsed_s']:.1f}s",
                flush=True,
            )

        browser.close()

    summary = data['summary']
    summary['lite_psnr_mean'] = round(float(np.mean([r['lite_psnr'] for r in results])), 2)
    summary['lite_ssim_mean'] = round(float(np.mean([r['lite_ssim'] for r in results])), 4)
    summary['lite_edge_psnr_mean'] = round(float(np.mean([r['lite_edge_psnr'] for r in results])), 2)
    summary['lite_dE_mean'] = round(float(np.mean([r['lite_dE'] for r in results])), 2)
    summary['lite_kb_mean'] = round(float(np.mean([r['lite_kb'] for r in results])), 1)
    summary['lite_save_pct_mean'] = round(
        (1.0 - summary['lite_kb_mean'] / max(summary['svg_kb_mean'], 0.1)) * 100.0, 1
    )
    summary['lite_elapsed_s'] = round(time.perf_counter() - t_all, 1)

    with open(METRICS_PATH, 'w', encoding='utf-8') as fh:
        json.dump(dict(summary=summary, results=results), fh, ensure_ascii=False, indent=2)

    csv_keys = [
        'index', 'name', 'stem', 'tier', 'style', 'strategy',
        'psnr', 'old_psnr', 'delta_psnr', 'ssim', 'old_ssim', 'delta_ssim',
        'edge_psnr', 'old_edge_psnr', 'delta_edge', 'dE', 'old_dE',
        'accent_dchroma', 'sat_drop_pct', 'mae', 'old_mae',
        'iou', 'old_iou', 'svg_kb', 'old_kb', 'paths', 'old_paths', 'grads', 'elapsed_s',
        'lite_strategy', 'lite_kb', 'lite_save_pct', 'lite_psnr', 'lite_edge_psnr',
        'lite_ssim', 'lite_dE', 'lite_paths', 'lite_grads',
    ]
    with open(os.path.join(HERE, 'manifest.csv'), 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=csv_keys)
        w.writeheader()
        for r in results:
            w.writerow({k: r.get(k, '') for k in csv_keys})

    print('\n=== 2K COMPACT TIER (20-LOGO) SUMMARY ===')
    print(json.dumps({
        'hq_kb_mean': summary['svg_kb_mean'],
        'lite_kb_mean': summary['lite_kb_mean'],
        'lite_save_pct_mean': summary['lite_save_pct_mean'],
        'hq_psnr_mean': summary['psnr_mean'],
        'lite_psnr_mean': summary['lite_psnr_mean'],
        'old_psnr_mean': summary['old_psnr_mean'],
        'lite_ssim_mean': summary['lite_ssim_mean'],
        'lite_dE_mean': summary['lite_dE_mean'],
        'elapsed_s': summary['lite_elapsed_s'],
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
