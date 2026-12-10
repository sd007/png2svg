#!/usr/bin/env python
"""Batch convert all 104 transparent PNG logos to transparent 400x400 SVG via vtracer.

Pipeline: premultiplied downsample to trace grid -> 50% alpha binarization ->
vtracer trace -> SVG with width/height=400 and viewBox in trace coords.
Produces SVGs, 400px PNG renders, per-image metrics, and comparison sheets.
"""
import os, sys, json, time, csv, traceback, io
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import vtracer
from vtracer_util import prep, set_viewport, render, over_white, metrics, checker

SRC = r'E:/docer-res/国际版AI素材库-logo-入库版/LogoPNG'
WORK = r'E:/docer-res/_work_vtracer_400'
SVG_DIR = os.path.join(WORK, 'svg')
RENDER_DIR = os.path.join(WORK, 'render')
COMPARE_DIR = os.path.join(WORK, 'compare')
MANIFEST = os.path.join(WORK, 'manifest.csv')
REPORT = os.path.join(WORK, 'report.json')

GRID = 1200
OUT = 400
# balanced: good fidelity on both flat and detailed art, manageable file size
SPEC = dict(color_precision=6, filter_speckle=8, mode='polygon',
            path_precision=3, max_colors=16)

for d in (SVG_DIR, RENDER_DIR, COMPARE_DIR):
    os.makedirs(d, exist_ok=True)


def load_font(sz):
    for p in (r'C:/Windows/Fonts/arial.ttf', r'C:/Windows/Fonts/segoeui.ttf',
              r'C:/Windows/Fonts/dejavu-sans.ttf'):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def main():
    cfg = vtracer.Config()
    for k, v in SPEC.items():
        setattr(cfg, k, v)
    names = sorted(n for n in os.listdir(SRC) if n.lower().endswith('.png'))
    results = []
    t0 = time.perf_counter()
    for i, n in enumerate(names, 1):
        stem = os.path.splitext(n)[0]
        svg_path = os.path.join(SVG_DIR, stem + '.svg')
        png_path = os.path.join(RENDER_DIR, stem + '.png')
        rec = dict(name=n, stem=stem, ok=False)
        try:
            p = os.path.join(SRC, n)
            arr = prep(p, GRID)
            svg = cfg.convert_pixels(arr.tobytes(), GRID, GRID)
            svg = set_viewport(svg, GRID, OUT)
            # validate + save
            import xml.etree.ElementTree as ET
            ET.fromstring(svg)
            with open(svg_path, 'w', encoding='utf-8') as fh:
                fh.write(svg)
            rend = render(svg, OUT)
            Image.fromarray(rend, 'RGBA').save(png_path)
            src400 = np.asarray(Image.open(p).convert('RGBA').resize((OUT, OUT), Image.LANCZOS))
            psnr, mae, iou = metrics(src400, rend)
            rec.update(ok=True, ms=None, bytes_svg=len(svg.encode('utf-8')),
                       paths=svg.count('<path'), fills=len(set(__import__('re').findall(r'fill="(#[0-9A-Fa-f]{3,8})"', svg))),
                       psnr=round(float(psnr), 2), mae=round(float(mae), 2),
                       iou=round(float(iou), 4),
                       trans_src=round(float((src400[:,:,3]==0).mean()*100), 1),
                       trans_svg=round(float((rend[:,:,3]==0).mean()*100), 1))
        except BaseException as e:
            rec['error'] = f'{type(e).__name__}: {e}'
            rec['tb'] = traceback.format_exc()[-500:]
        results.append(rec)
        if i % 10 == 0 or i == len(names):
            print(f'{i}/{len(names)} done, {time.perf_counter()-t0:.1f}s', flush=True)

    elapsed = time.perf_counter() - t0
    ok = [r for r in results if r['ok']]
    bad = [r for r in results if not r['ok']]

    # manifest CSV
    keys = ['name','stem','ok','bytes_svg','paths','fills','psnr','mae','iou','trans_src','trans_svg','error']
    with open(MANIFEST, 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(results)

    summary = dict(
        total=len(names), success=len(ok), failed=len(bad),
        elapsed_s=round(elapsed, 1), per_image_ms=round(elapsed/len(names)*1000, 1),
        grid=GRID, out_size=OUT, spec=SPEC,
        svg_bytes_mean=round(np.mean([r['bytes_svg'] for r in ok])) if ok else None,
        svg_bytes_total=sum(r['bytes_svg'] for r in ok),
        paths_mean=round(float(np.mean([r['paths'] for r in ok])), 1) if ok else None,
        psnr_mean=round(float(np.mean([r['psnr'] for r in ok])), 2) if ok else None,
        psnr_min=round(float(np.min([r['psnr'] for r in ok])), 2) if ok else None,
        psnr_max=round(float(np.max([r['psnr'] for r in ok])), 2) if ok else None,
        mae_mean=round(float(np.mean([r['mae'] for r in ok])), 2) if ok else None,
        iou_mean=round(float(np.mean([r['iou'] for r in ok])), 4) if ok else None,
        failures=[dict(name=r['name'], error=r.get('error')) for r in bad],
    )
    with open(REPORT, 'w', encoding='utf-8') as fh:
        json.dump(dict(summary=summary, results=results), fh, ensure_ascii=False, indent=2)
    print('\nSUMMARY:', json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
