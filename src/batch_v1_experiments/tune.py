#!/usr/bin/env python
"""Tune max_colors / color_precision on gradient-heavy badges."""
import os, time
import numpy as np
from PIL import Image
import vtracer
from vtracer_util import prep, set_viewport, render, metrics

SRC = r'E:/docer-res/国际版AI素材库-logo-入库版/LogoPNG'
NAMES = ['beaconn.png','ashburn.png','almond.png','boobit.png','bramkeg.png']
GRID = 1200
CONFS = [
    ('mc12cp6', dict(color_precision=6,filter_speckle=8,mode='polygon',path_precision=3,max_colors=12)),
    ('mc16cp6', dict(color_precision=6,filter_speckle=8,mode='polygon',path_precision=3,max_colors=16)),
    ('mc0cp6',  dict(color_precision=6,filter_speckle=8,mode='polygon',path_precision=3,max_colors=0)),
    ('mc16cp8', dict(color_precision=8,filter_speckle=8,mode='polygon',path_precision=3,max_colors=16)),
]
for name, spec in CONFS:
    cfg = vtracer.Config()
    for k,v in spec.items(): setattr(cfg,k,v)
    rows=[]
    for n in NAMES:
        p=os.path.join(SRC,n)
        arr=prep(p,GRID)
        t0=time.perf_counter()
        svg=cfg.convert_pixels(arr.tobytes(),GRID,GRID)
        ms=(time.perf_counter()-t0)*1000
        svg=set_viewport(svg,GRID,400)
        rend=render(svg,400)
        src400=np.asarray(Image.open(p).convert('RGBA').resize((400,400), Image.LANCZOS))
        psnr,mae,iou=metrics(src400,rend)
        rows.append((n,ms,len(svg.encode()),svg.count('<path'),psnr,mae))
    print(f'\n=== {name} ===')
    for r in rows:
        print(f'{r[0]:14s} {r[1]:6.0f}ms {r[2]:7d}B {r[3]:5d}p psnr={r[4]:5.2f} mae={r[5]:5.2f}')
