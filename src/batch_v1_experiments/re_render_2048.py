#!/usr/bin/env python
"""Re-render all SVGs at 2048x2048 (matching source size) and recompute metrics.

SVGs stay 400x400 as delivered; only the comparison render PNGs are upscaled
to 2048 so they can be compared pixel-for-pixel with the originals.
"""
import os, csv, json, glob, re
from PIL import Image
import numpy as np
import resvg_py
from vtracer_util import render, over_white, metrics

SRC = r'E:/docer-res/国际版AI素材库-logo-入库版/LogoPNG'
WORK = r'E:/docer-res/_work_vtracer_400'
SVG_DIR = os.path.join(WORK, 'svg')
RENDER_DIR = os.path.join(WORK, 'render')
MANIFEST = os.path.join(WORK, 'manifest.csv')
REPORT = os.path.join(WORK, 'report.json')
SIZE = 2048

# load existing manifest/report
with open(MANIFEST, encoding='utf-8-sig') as fh:
    rows = list(csv.DictReader(fh))
with open(REPORT, encoding='utf-8') as fh:
    data = json.load(fh)
by_name = {r['name']: r for r in rows}
res_by_name = {r['name']: r for r in data['results']}

keys = list(rows[0].keys())
for i, svg_path in enumerate(sorted(glob.glob(os.path.join(SVG_DIR, '*.svg'))), 1):
    stem = os.path.splitext(os.path.basename(svg_path))[0]
    name = stem + '.png'
    try:
        svg = open(svg_path, encoding='utf-8').read()
        rend = render(svg, SIZE)  # 2048x2048 RGBA
        png_path = os.path.join(RENDER_DIR, stem + '.png')
        Image.fromarray(rend, 'RGBA').save(png_path, optimize=True)
        src = np.asarray(Image.open(os.path.join(SRC, name)).convert('RGBA'))
        psnr, mae, iou = metrics(src, rend)  # both 2048x2048
        trans_src = float((src[:, :, 3] == 0).mean() * 100)
        trans_svg = float((rend[:, :, 3] == 0).mean() * 100)
        for rec in (by_name.get(name, {}), res_by_name.get(name, {})):
            if rec:
                rec.update(psnr=round(float(psnr), 2), mae=round(float(mae), 2),
                           iou=round(float(iou), 4),
                           trans_src=round(trans_src, 1), trans_svg=round(trans_svg, 1))
    except BaseException as e:
        print(f'FAIL {name}: {type(e).__name__}: {e}')
    if i % 20 == 0:
        print(f'{i}/{len(rows)} re-rendered', flush=True)

# save updated manifest
with open(MANIFEST, 'w', newline='', encoding='utf-8-sig') as fh:
    w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore')
    w.writeheader()
    w.writerows(rows)

# update summary metrics
ok = [r for r in res_by_name.values() if r.get('ok')]
psnrs = np.array([r['psnr'] for r in ok])
data['summary']['render_size'] = SIZE
data['summary']['psnr_mean'] = round(float(psnrs.mean()), 2)
data['summary']['psnr_min'] = round(float(psnrs.min()), 2)
data['summary']['psnr_max'] = round(float(psnrs.max()), 2)
data['summary']['mae_mean'] = round(float(np.mean([r['mae'] for r in ok])), 2)
data['summary']['iou_mean'] = round(float(np.mean([r['iou'] for r in ok])), 4)
data['results'] = list(res_by_name.values())
with open(REPORT, 'w', encoding='utf-8') as fh:
    json.dump(data, fh, ensure_ascii=False, indent=2)

print('re-rendered all to', SIZE, 'summary:', json.dumps(data['summary'], ensure_ascii=False))
