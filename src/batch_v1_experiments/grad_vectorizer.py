#!/usr/bin/env python
"""Self-developed gradient-aware vectorizer prototype.

Core idea (unlike vtracer's flat color quantization):
  1. SLIC superpixels segment the image into coherent regions.
  2. For each region, fit a LINEAR RGB gradient (least squares on x,y).
     - If the linear model explains the region well (low residual) -> emit
       a true <linearGradient> fill.
     - Otherwise -> emit a solid average color (vtracer-style fallback).
  3. Alpha is handled by a coarse-to-fine opacity ramp: instead of
     binarizing anti-aliased edges, emit several di'lated/hard masks with
     decreasing fill-opacity so soft edges survive.
  4. Region outlines are traced by vtracer's polygon mode on a per-region
     binary mask, giving crisp geometric paths.
Output: SVG with <defs><linearGradient> + <path fill="url(#...)">, plus
soft-edge layers with fill-opacity. No external services.
"""
import os, io, sys, time
import numpy as np
from PIL import Image, ImageDraw
from skimage.segmentation import slic, mark_boundaries
import vtracer, resvg_py

SRC = r'E:/docer-res/国际版AI素材库-logo-入库版/LogoPNG'
WORK = r'E:/docer-res/_work_vtracer_400'
OUT = os.path.join(WORK, 'gradproto')
os.makedirs(OUT, exist_ok=True)
SIZE = 2048
GRID = 512  # trace grid for region masks


def hexcol(rgb):
    return '#%02X%02X%02X' % tuple(int(max(0, min(255, v))) for v in rgb)


def fit_linear_gradient(ys, xs, colors):
    """Least-squares RGB = a*x + b*y + c. Returns (coef, residual_mae)."""
    A = np.stack([xs, ys, np.ones_like(xs)], axis=1).astype(np.float64)
    coef, *_ = np.linalg.lstsq(A, colors.astype(np.float64), rcond=None)
    pred = A @ coef
    residual = np.abs(pred - colors).mean()
    return coef, float(residual)


def gradient_svg_def(coef, x0, y0, x1, y1, gid):
    """Build a linearGradient from a planar RGB model along the region's
    principal direction. Color at endpoints = model evaluated there."""
    a, b, c = coef[:, 0], coef[:, 1], coef[:, 2]
    dx, dy = x1 - x0, y1 - y0
    def val(x, y):
        # channel-wise: color[k] = a[k]*x + b[k]*y + c[k]  -> shape (3,)
        return a * x + b * y + c
    c0 = val(x0, y0)
    c1 = val(x1, y1)
    # gradientUnits=userSpaceOnUse, endpoints in source pixel coords mapped to viewBox
    return (f'<linearGradient id="{gid}" gradientUnits="userSpaceOnUse" '
            f'x1="{x0*GRID/SIZE:.2f}" y1="{y0*GRID/SIZE:.2f}" '
            f'x2="{x1*GRID/SIZE:.2f}" y2="{y1*GRID/SIZE:.2f}">'
            f'<stop offset="0" stop-color="{hexcol(c0)}"/>'
            f'<stop offset="1" stop-color="{hexcol(c1)}"/>'
            f'</linearGradient>')


def vectorize(name, n_segments=280, compactness=18, grad_residual=6.0):
    path = os.path.join(SRC, name)
    im = Image.open(path).convert('RGBA')
    base = np.asarray(im.resize((GRID, GRID), Image.LANCZOS))
    rgb = base[:, :, :3].astype(np.float32)
    alpha = base[:, :, 3].astype(np.float32)
    # SLIC segmentation on (downscaled) RGB + position weight
    seg = slic(base[:, :, :3], n_segments=n_segments, compactness=compactness,
               sigma=1, start_label=0)
    defs = []
    body = []
    yy, xx = np.mgrid[0:GRID, 0:GRID]
    n = seg.max() + 1
    cfg = vtracer.Config()
    cfg.mode = 'polygon'
    cfg.filter_speckle = 3
    cfg.path_precision = 2
    for sid in range(n):
        mask = (seg == sid)
        if mask.sum() < 12:
            continue
        ys, xs = yy[mask].astype(np.float64), xx[mask].astype(np.float64)
        cols = rgb[mask]
        coef, res = fit_linear_gradient(ys, xs, cols)
        # region extent for gradient endpoints
        x0, x1 = float(xs.min()), float(xs.max())
        y0, y1 = float(ys.min()), float(ys.max())
        if x1 == x0: x1 = x0 + 1
        if y1 == y0: y1 = y0 + 1
        # principal axis: use longer extent direction
        if (x1 - x0) >= (y1 - y0):
            gx0, gy0, gx1, gy1 = x0*SIZE/GRID, (y0+y1)/2*SIZE/GRID, x1*SIZE/GRID, (y0+y1)/2*SIZE/GRID
        else:
            gx0, gy0, gx1, gy1 = (x0+x1)/2*SIZE/GRID, y0*SIZE/GRID, (x0+x1)/2*SIZE/GRID, y1*SIZE/GRID
        use_grad = res <= grad_residual and (x1-x0) > 3 and (y1-y0) > 3
        if use_grad:
            gid = f'g{sid}'
            defs.append(gradient_svg_def(coef, gx0, gy0, gx1, gy1, gid))
            fill = f'url(#{gid})'
        else:
            fill = hexcol(cols.mean(axis=0))
        # trace this region's binary mask WITH transparent background so
        # vtracer's keying discards the outside instead of tracing it as a
        # full-canvas black shape.
        reg_rgba = np.zeros((GRID, GRID, 4), dtype=np.uint8)
        # shape only matters here; use mean color for the opaque region
        reg_rgba[mask, :3] = cols.mean(axis=0).astype(np.uint8)
        reg_rgba[mask, 3] = 255
        svg = cfg.convert_pixels(reg_rgba.tobytes(), GRID, GRID)
        import re
        paths = re.findall(r'<path[^>]*d="([^"]+)"[^>]*/?>', svg)
        for d in paths:
            body.append(f'<path d="{d}" fill="{fill}"/>')
    # soft edge layer: alpha ramp as 2 extra opacity bands around solid core
    soft = []
    for thr_lo, thr_hi, op in [(40, 128, 0.35), (128, 220, 0.7)]:
        edge = ((alpha >= thr_lo) & (alpha < thr_hi)).astype(np.uint8)*255
        if edge.sum() < 20:
            continue
        edge_rgba = np.zeros((GRID, GRID, 4), dtype=np.uint8)
        edge_rgba[edge > 0, :3] = rgb[edge > 0].mean(axis=0).astype(np.uint8)
        edge_rgba[edge > 0, 3] = 255
        svg = cfg.convert_pixels(edge_rgba.tobytes(), GRID, GRID)
        import re
        paths = re.findall(r'<path[^>]*d="([^"]+)"[^>]*/?>', svg)
        avg = hexcol(rgb[(alpha >= thr_lo) & (alpha < thr_hi)].mean(axis=0))
        for d in paths:
            soft.append(f'<path d="{d}" fill="{avg}" fill-opacity="{op}"/>')
    svg_out = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIZE}" height="{SIZE}" '
               f'viewBox="0 0 {GRID} {GRID}">'
               f'<defs>{"".join(defs)}</defs>'
               f'{"".join(body)}{"".join(soft)}</svg>')
    return svg_out


def metrics(src, rend):
    from vtracer_util import over_white
    if rend.shape[:2] != src.shape[:2]:
        rend = np.asarray(Image.fromarray(rend,'RGBA').resize((src.shape[1],src.shape[0]), Image.LANCZOS))
    s = over_white(src); r = over_white(rend)
    mse = np.mean((s-r)**2)
    psnr = 10*np.log10(255**2/mse) if mse > 0 else 99
    ma_e = np.mean(np.abs(s-r))
    sa = src[:,:,3] > 127; ra = rend[:,:,3] > 127
    iou = (sa&ra).sum()/max(1,(sa|ra).sum())
    return psnr, ma_e, iou


if __name__ == '__main__':
    names = sys.argv[1:] or ['almond.png','ashburn.png','codport.png','beaconn.png','boobit.png']
    for name in names:
        t0 = time.perf_counter()
        try:
            svg = vectorize(name)
            stem = os.path.splitext(name)[0]
            open(os.path.join(OUT, stem+'.svg'), 'w', encoding='utf-8').write(svg)
            png = resvg_py.svg_to_bytes(svg_string=svg, width=SIZE, height=SIZE)
            rend = np.asarray(Image.open(io.BytesIO(png)).convert('RGBA'))
            Image.fromarray(rend, 'RGBA').save(os.path.join(OUT, stem+'.png'))
            src = np.asarray(Image.open(os.path.join(SRC, name)).convert('RGBA'))
            psnr, mae, iou = metrics(src, rend)
            print(f'{stem:14s} psnr={psnr:5.2f} mae={mae:5.2f} iou={iou:.3f} '
                  f'grads={svg.count("linearGradient")-1:3d} KB={len(svg.encode())//1024:3d} '
                  f'{time.perf_counter()-t0:.0f}s', flush=True)
        except BaseException as e:
            import traceback
            print(f'{name} FAIL {type(e).__name__}: {e}', flush=True)
            traceback.print_exc()
