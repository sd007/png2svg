#!/usr/bin/env python
"""Quantify optimization headroom: ceiling test + parameter strategies on a
representative sample spanning the PSNR range."""
import os, json, time, io
import numpy as np
from PIL import Image
import vtracer, resvg_py
from vtracer_util import prep, set_viewport, over_white, metrics

SRC = r'E:/docer-res/国际版AI素材库-logo-入库版/LogoPNG'
WORK = r'E:/docer-res/_work_vtracer_400'
SIZE = 2048

data = json.load(open(os.path.join(WORK,'report.json'),encoding='utf-8'))['results']
ok = [r for r in data if r.get('ok')]
by_psnr = sorted(ok, key=lambda r: r['psnr'])
# sample 12 spanning the range: 3 worst, 3 low-mid, 3 mid, 3 best
sample = [by_psnr[i] for i in [0,1,2, 25,26,27, 50,51,52, -3,-2,-1]]
names = [r['name'] for r in sample]
print('sample:', [(r['stem'],r['psnr']) for r in sample])

def ceiling_test(name, grid):
    """PSNR of source -> downsample to grid -> upsample back, no vectorization."""
    im = Image.open(os.path.join(SRC,name)).convert('RGBA')
    small = im.resize((grid,grid), Image.LANCZOS)
    back = np.asarray(small.resize((SIZE,SIZE), Image.LANCZOS))
    src = np.asarray(im)
    return metrics(src, back)[0]

def trace(name, grid, spec):
    arr = prep(os.path.join(SRC,name), grid)
    cfg = vtracer.Config()
    for k,v in spec.items(): setattr(cfg,k,v)
    t0=time.perf_counter()
    svg = cfg.convert_pixels(arr.tobytes(), grid, grid)
    ms=(time.perf_counter()-t0)*1000
    svg = set_viewport(svg, grid, SIZE)
    png = resvg_py.svg_to_bytes(svg_string=svg, width=SIZE, height=SIZE)
    rend = np.asarray(Image.open(io.BytesIO(png)).convert('RGBA'))
    src = np.asarray(Image.open(os.path.join(SRC,name)).convert('RGBA'))
    psnr,mae,iou = metrics(src,rend)
    return psnr, mae, len(svg.encode()), ms

BASE = dict(color_precision=6,filter_speckle=8,mode='polygon',path_precision=3,max_colors=16)
STRATS = [
 ('baseline g1200', 1200, BASE),
 ('grid1600',       1600, BASE),
 ('grid2048',       2048, dict(BASE, filter_speckle=12)),
 ('cp8 mc0',        1600, dict(BASE, color_precision=8, max_colors=0)),
 ('cp8 mc16',       1600, dict(BASE, color_precision=8, max_colors=16)),
 ('layer8',         1600, dict(BASE, layer_difference=8)),
 ('layer32',        1600, dict(BASE, layer_difference=32)),
 ('opt0',           1600, dict(BASE, optimize=0)),
 ('fs4',            1600, dict(BASE, filter_speckle=4)),
 ('grid1600 cp8',   1600, dict(BASE, color_precision=8, max_colors=0, filter_speckle=10)),
]

print('\n=== CEILING (pure downsample/upsample, no vectorization) ===')
for g in (400,800,1200,1600,2048):
    vals=[ceiling_test(n,g) for n in names]
    print(f'grid{g}: mean={np.mean(vals):.2f} min={min(vals):.2f} max={max(vals):.2f}')

print('\n=== STRATEGIES (mean PSNR over sample) ===')
results={}
for label,grid,spec in STRATS:
    vals=[]
    for n in names:
        try:
            vals.append(trace(n,grid,spec))
        except BaseException as e:
            vals.append((0,0,0,0))
    arr=np.array(vals)
    results[label]=arr
    print(f'{label:16s} psnr={arr[:,0].mean():6.2f} (min {arr[:,0].min():5.2f}) mae={arr[:,1].mean():5.2f} KB={arr[:,2].mean()/1024:6.1f} ms={arr[:,3].mean():6.0f}')

print('\n=== per-image: baseline vs best strategy ===')
best_label='grid1600 cp8'
for i,n in enumerate(names):
    b=results['baseline g1200'][i,0]; x=results[best_label][i,0]
    print(f'{n:22s} base={b:5.2f} best={x:5.2f} delta={x-b:+5.2f}')
