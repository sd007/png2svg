#!/usr/bin/env python
"""Benchmark vtracer settings on 2048x2048 transparent logos destined for 400x400 SVG."""
import os, io, time, sys
import numpy as np
from PIL import Image
import vtracer, resvg_py

SRC = r'E:/docer-res/国际版AI素材库-logo-入库版/LogoPNG'
SAMPLES = ['almond.png','ashburn.png','beaconn.png','boobit.png','bramkeg.png']
OUT = 400

def prep(path, grid):
    im = Image.open(path).convert('RGBA')
    arr = np.asarray(im, dtype=np.float32)
    # downsample in premultiplied space to trace grid
    a = arr[:,:,3:4]/255.0
    premul = np.concatenate([arr[:,:,:3]*a, arr[:,:,3:4]], axis=2)
    up = Image.fromarray(np.clip(premul+0.5,0,255).astype(np.uint8),'RGBA').resize((grid,grid), Image.LANCZOS)
    sc = np.asarray(up, dtype=np.float32)
    a2 = sc[:,:,3:4]/255.0
    rgb = np.clip(sc[:,:,:3]/np.maximum(a2,1e-6),0,255)
    arr = np.concatenate([rgb, sc[:,:,3:4]], axis=2)
    solid = arr[:,:,3] >= 128
    arr[:,:,3] = np.where(solid,255.0,0.0)
    arr[:,:,:3] = np.where(arr[:,:,3:4]>0, arr[:,:,:3], 255.0)
    return np.clip(arr+0.5,0,255).astype(np.uint8)

def make_svg(svg, grid):
    import re
    m = re.search(r'<svg\b[^>]*>', svg)
    tag = m.group(0)
    tag = re.sub(r'\bwidth="[^"]+"', f'width="{OUT}"', tag, count=1)
    tag = re.sub(r'\bheight="[^"]+"', f'height="{OUT}"', tag, count=1)
    if 'viewBox' not in tag:
        tag = tag.replace('<svg', f'<svg viewBox="0 0 {grid} {grid}"', 1)
    return svg[:m.start()] + tag + svg[m.end():]

def composite(rgba, bg=(255,255,255)):
    a = rgba[:,:,3:4].astype(np.float32)/255.0
    rgb = rgba[:,:,:3].astype(np.float32)*a + np.array(bg,dtype=np.float32)*(1-a)
    return rgb

def metrics(src400, rend):
    s = composite(src400); r = composite(rend)
    mse = np.mean((s-r)**2)
    psnr = 10*np.log10(255**2/mse) if mse>0 else 99
    mae = np.mean(np.abs(s-r))
    # alpha IoU
    sa = src400[:,:,3]>127; ra = rend[:,:,3]>127
    inter=(sa&ra).sum(); union=(sa|ra).sum()
    iou = inter/union if union else 1
    return psnr, mae, iou

BENCH = [
    ('raw400',    400, 1, {}),
    ('fast800',   800, 1, dict(color_precision=6,filter_speckle=3,mode='polygon',path_precision=2,max_colors=12)),
    ('bal800',    800, 1, dict(color_precision=6,filter_speckle=6,mode='polygon',path_precision=3,max_colors=12)),
    ('bal1200',  1200, 1, dict(color_precision=6,filter_speckle=8,mode='polygon',path_precision=3,max_colors=12)),
    ('bal2048',  2048, 1, dict(color_precision=6,filter_speckle=12,mode='polygon',path_precision=3,max_colors=12)),
]

for name, grid, _, spec in BENCH:
    cfg = vtracer.Config()
    for k,v in spec.items(): setattr(cfg,k,v)
    rows=[]
    for n in SAMPLES:
        p=os.path.join(SRC,n)
        arr=prep(p,grid)
        t0=time.perf_counter()
        try:
            svg=cfg.convert_pixels(arr.tobytes(), grid, grid)
            ms=(time.perf_counter()-t0)*1000
            svg=make_svg(svg,grid)
            png=resvg_py.svg_to_bytes(svg_string=svg, width=OUT, height=OUT)
            rend=np.asarray(Image.open(io.BytesIO(png)).convert('RGBA'))
            src400=np.asarray(Image.open(p).convert('RGBA').resize((OUT,OUT), Image.LANCZOS))
            psnr,mae,iou=metrics(src400,rend)
            rows.append((n,ms,len(svg.encode()),svg.count('<path'),psnr,mae,iou))
        except BaseException as e:
            rows.append((n,-1,0,0,type(e).__name__,str(e)[:40],0))
    print(f'\n=== {name} grid={grid} ===')
    print(f'{"name":14s} {"ms":>7s} {"bytes":>7s} {"paths":>6s} {"psnr":>7s} {"mae":>6s} {"iou":>6s}')
    for r in rows:
        print(f'{r[0]:14s} {r[1]:7.0f} {r[2]:7d} {r[3]:6d} {r[4]:7.2f} {r[5]:6.2f} {r[6]:6.3f}')
