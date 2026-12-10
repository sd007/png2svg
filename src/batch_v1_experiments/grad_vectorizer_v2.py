#!/usr/bin/env python
"""Self-developed gradient-aware vectorizer v2.

Fix over v1 prototype:
  - Linear gradient coefficients: lstsq gives (3,3) [channel][a,b,c].
    Correct indexing is coef[k] = [a_k, b_k, c_k] for channel k.
  - Region outlines come from skimage.measure.find_contours on the label mask
    (real geometry), NOT from vtracer on a synthetic image (whose keying
    heuristic traced the whole canvas).
  - Soft edges: separate contours of alpha bands, emitted with fill-opacity.
Output: SVG with true <linearGradient> fills + opacity edges. Fully local.
"""
import os, io, sys, time
import numpy as np
from PIL import Image
from skimage.segmentation import slic
from skimage.measure import find_contours
import resvg_py

SRC = r'E:/docer-res/国际版AI素材库-logo-入库版/LogoPNG'
WORK = r'E:/docer-res/_work_vtracer_400'
OUT = os.path.join(WORK, 'gradproto2')
os.makedirs(OUT, exist_ok=True)
SIZE = 2048
GRID = 512


def hexcol(rgb):
    return '#%02X%02X%02X' % tuple(int(max(0, min(255, float(v)))) for v in np.asarray(rgb).reshape(-1)[:3])


def fit_linear(ys, xs, colors):
    """colors: (N,3). Returns coef (3,3) where coef[k]=[a_k,b_k,c_k], residual."""
    A = np.stack([xs, ys, np.ones_like(xs)], axis=1).astype(np.float64)
    # lstsq solves A @ X = colors  -> X shape (3,3); X[j] = coefficients for channel j
    X, *_ = np.linalg.lstsq(A, colors.astype(np.float64), rcond=None)
    pred = A @ X
    return X, float(np.abs(pred - colors).mean())


def contour_paths(mask, min_area=20):
    """Return path d strings (in GRID coords) for a binary mask."""
    contours = find_contours(mask.astype(float), 0.5, fully_connected='high')
    out = []
    for c in contours:
        if len(c) < 8:
            continue
        # c is (row=y, col=x)
        pts = [(float(p[1]), float(p[0])) for p in c]
        d = 'M' + ' L'.join(f'{x:.2f},{y:.2f}' for x, y in pts) + ' Z'
        out.append(d)
    return out


def vectorize(name, n_segments=240, compactness=16, grad_res=4.0):
    path = os.path.join(SRC, name)
    im = Image.open(path).convert('RGBA')
    base = np.asarray(im.resize((GRID, GRID), Image.LANCZOS))
    rgb = base[:, :, :3].astype(np.float32)
    alpha = base[:, :, 3].astype(np.float32)
    seg = slic(base[:, :, :3], n_segments=n_segments, compactness=compactness,
               sigma=1, start_label=0)
    yy, xx = np.mgrid[0:GRID, 0:GRID]
    defs, body = [], []
    # all coordinates in GRID space (viewBox is 0 0 GRID GRID)
    for sid in range(seg.max() + 1):
        mask = (seg == sid) & (alpha > 128)  # exclude transparent background
        if mask.sum() < 16:
            continue
        ys, xs = yy[mask].astype(np.float64), xx[mask].astype(np.float64)
        cols = rgb[mask]
        coef, res = fit_linear(ys, xs, cols)
        x0, x1 = xs.min(), xs.max()
        y0, y1 = ys.min(), ys.max()
        use_grad = (res <= grad_res) and (x1 - x0) > 4 and (y1 - y0) > 4
        if use_grad:
            # gradient endpoints in GRID coords along the longer dimension
            if (x1 - x0) >= (y1 - y0):
                gx0, gy0, gx1, gy1 = x0, (y0+y1)/2, x1, (y0+y1)/2
            else:
                gx0, gy0, gx1, gy1 = (x0+x1)/2, y0, (x0+x1)/2, y1
            # coef[k] = [a,b,c]; evaluate with GRID coords (same space as fit)
            def ev(gx, gy):
                return [coef[k][0]*gx + coef[k][1]*gy + coef[k][2] for k in range(3)]
            c0, c1 = ev(gx0, gy0), ev(gx1, gy1)
            gid = f'g{sid}'
            defs.append(f'<linearGradient id="{gid}" gradientUnits="userSpaceOnUse" '
                        f'x1="{gx0:.2f}" y1="{gy0:.2f}" x2="{gx1:.2f}" y2="{gy1:.2f}">'
                        f'<stop offset="0" stop-color="{hexcol(c0)}"/>'
                        f'<stop offset="1" stop-color="{hexcol(c1)}"/></linearGradient>')
            fill = f'url(#{gid})'
        else:
            fill = hexcol(cols.mean(axis=0))
        for d in contour_paths(mask):
            body.append(f'<path d="{d}" fill="{fill}"/>')
    # soft edges: 2 alpha bands with opacity, to preserve antialiasing
    soft = []
    for lo, hi, op in [(32, 110, 0.3), (110, 200, 0.65)]:
        band = (alpha >= lo) & (alpha < hi)
        if band.sum() < 30:
            continue
        col = hexcol(rgb[band].mean(axis=0))
        for d in contour_paths(band, min_area=6):
            soft.append(f'<path d="{d}" fill="{col}" fill-opacity="{op}"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIZE}" height="{SIZE}" '
            f'viewBox="0 0 {GRID} {GRID}"><defs>{"".join(defs)}</defs>'
            f'{"".join(body)}{"".join(soft)}</svg>')


def metrics(src, rend):
    a = rend[:, :, 3:4].astype(np.float32)/255.0
    r = rend[:, :, :3].astype(np.float32)*a + 255*(1-a)
    s = src[:, :, :3].astype(np.float32)*(src[:, :, 3:4].astype(np.float32)/255.0) + 255*(1-src[:, :, 3:4].astype(np.float32)/255.0)
    mse = np.mean((s-r)**2)
    sa = src[:, :, 3] > 127
    ra = rend[:, :, 3] > 127
    iou = (sa & ra).sum() / max(1, (sa | ra).sum())
    return (10*np.log10(255**2/mse) if mse>0 else 99, np.mean(np.abs(s-r)), iou)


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
            print(f'{name} FAIL {type(e).__name__}: {e}', flush=True); traceback.print_exc()
