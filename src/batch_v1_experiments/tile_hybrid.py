#!/usr/bin/env python
"""Hybrid tile pipeline: per-tile restoration with automatic method selection.

This is the CORRECT version of the tiled idea:
  - Split image into N x N tiles.
  - For each tile, trace it with vtracer, render it back, and MEASURE its error.
  - If the tile is well reproduced by pure vector (PSNR >= THRESH), keep the
    vector tile. Otherwise, use the ORIGINAL PIXELS of that tile, embedded as a
    base64 PNG <image> (lossless for that region).
  - Stitch all tiles into one SVG, render, and run a final whole-image check.

Result: pure-vector wherever vtracer can do it; lossless pixels exactly where
gradients / soft edges defeat vtracer. No seam artifacts because bitmap tiles
are the original pixels 1:1.

Reports vector-vs-bitmap tile ratio, overall PSNR/MAE/IoU, and SVG size.
"""
import os, io, re, json, base64, time
import numpy as np
from PIL import Image
import vtracer, resvg_py
from vtracer_util import over_white

SRC = r'E:/docer-res/国际版AI素材库-logo-入库版/LogoPNG'
WORK = r'E:/docer-res/_work_vtracer_400'
OUT = 2048
PATH_RE = re.compile(r'<path\b[^>]*/>')


def trace_tile(arr, cp=8, mc=0, fs=10):
    h, w = arr.shape[:2]
    solid = arr[:, :, 3] > 127
    if int(solid.sum()) < 16:
        return ''
    if bool(solid.all()) and len(np.unique(arr[solid][:, :3], axis=0)) < 2:
        col = '#%02X%02X%02X' % tuple(arr[0, 0, :3])
        return '<path d="M0,0L%d,0l0,%dL0,%dZ" fill="%s"/>' % (w, h, h, col)
    cfg = vtracer.Config()
    cfg.color_precision = cp
    cfg.max_colors = mc
    cfg.filter_speckle = fs
    cfg.mode = 'polygon'
    cfg.path_precision = 3
    try:
        svg = cfg.convert_pixels(np.ascontiguousarray(arr).tobytes(), w, h)
    except BaseException:
        return ''
    return ''.join(PATH_RE.findall(svg))


def render_tile(paths, w, h, x, y):
    if not paths:
        return None
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
           'viewBox="0 0 %d %d">%s</svg>' % (w, h, w, h, paths))
    png = resvg_py.svg_to_bytes(svg_string=svg, width=w, height=h)
    return np.asarray(Image.open(io.BytesIO(png)).convert('RGBA'))


def png_data_uri(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format='PNG', optimize=True)
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def metrics(src_s, rend_s, src_a, rend_a):
    mse = np.mean((src_s - rend_s) ** 2)
    psnr = float(10 * np.log10(255.0 ** 2 / mse)) if mse > 0 else 99.0
    mae = float(np.abs(src_s - rend_s).mean())
    sa, ra = src_a > 127, rend_a > 127
    iou = float((sa & ra).sum() / max((sa | ra).sum(), 1))
    return psnr, mae, iou


def hybrid(name, N, thresh):
    src = np.asarray(Image.open(os.path.join(SRC, name)).convert('RGBA'))
    tile = OUT // N
    parts, bitmap_tiles, vector_tiles = [], [], []
    decision = np.zeros((N, N), dtype='<U1')
    for r in range(N):
        for c in range(N):
            y0, y1 = r * tile, (r + 1) * tile
            x0, x1 = c * tile, (c + 1) * tile
            blk = src[y0:y1, x0:x1]
            paths = trace_tile(blk)
            if paths:
                rend = render_tile(paths, tile, tile, x0, y0)
                s = over_white(blk).astype(np.float32)
                rr = over_white(rend).astype(np.float32)
                mse = np.mean((s - rr) ** 2)
                p = float(10 * np.log10(255.0 ** 2 / mse)) if mse > 0 else 99.0
            else:
                p = 0.0
            if p >= thresh and paths:
                parts.append('<g transform="translate(%d,%d)">%s</g>' % (x0, y0, paths))
                vector_tiles.append((r, c, p))
                decision[r, c] = 'V'
            else:
                uri = png_data_uri(blk)
                parts.append('<image x="%d" y="%d" width="%d" height="%d" '
                             'preserveAspectRatio="none" href="%s"/>'
                             % (x0, y0, tile, tile, uri))
                bitmap_tiles.append((r, c, p))
                decision[r, c] = 'B'
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
           'width="%d" height="%d" viewBox="0 0 %d %d">%s</svg>'
           % (OUT, OUT, OUT, OUT, ''.join(parts)))
    rend = render_tile_full(svg)
    src_s = over_white(src).astype(np.float32)
    rend_s = over_white(rend).astype(np.float32)
    psnr, mae, iou = metrics(src_s, rend_s, src, rend)
    return dict(svg=svg, rend=rend, decision=decision,
                vector=len(vector_tiles), bitmap=len(bitmap_tiles),
                total=N * N, psnr=psnr, mae=mae, iou=iou,
                vec_mae=round(float(np.mean([p for _, _, p in vector_tiles])), 1),
                svg_kb=round(len(svg.encode()) / 1024, 1))


def render_tile_full(svg):
    png = resvg_py.svg_to_bytes(svg_string=svg, width=OUT, height=OUT)
    return np.asarray(Image.open(io.BytesIO(png)).convert('RGBA'))


def main():
    names = ['almond.png', 'ashburn.png', 'bunnyloaf.png', 'cupxx.png', 'beaconn.png', 'bramkeg.png']
    thresh = 28.0
    rep = {}
    os.makedirs(os.path.join(WORK, 'hybrid'), exist_ok=True)
    for name in names:
        for N in [4, 8]:
            t0 = time.perf_counter()
            r = hybrid(name, N, thresh)
            stem = os.path.splitext(name)[0]
            open(os.path.join(WORK, 'hybrid', f'{stem}_N{N}.svg'), 'w', encoding='utf-8').write(r['svg'])
            Image.fromarray(r['rend']).save(os.path.join(WORK, 'hybrid', f'{stem}_N{N}.png'))
            np.savetxt(os.path.join(WORK, 'hybrid', f'{stem}_N{N}_decision.txt'),
                       r['decision'], fmt='%s')
            rep[f'{stem}_N{N}'] = {k: v for k, v in r.items() if k not in ('svg', 'rend', 'decision')}
            print(f'{stem:12s} N={N}  PSNR={r["psnr"]:6.2f} MAE={r["mae"]:5.2f} '
                  f'IoU={r["iou"]:.4f}  矢量块 {r["vector"]:3d}/{r["total"]} '
                  f'({100*r["vector"]/r["total"]:5.1f}%)  SVG {r["svg_kb"]:7.1f}KB  '
                  f'{time.perf_counter()-t0:5.1f}s', flush=True)
    json.dump(rep, open(os.path.join(WORK, 'hybrid', 'metrics.json'), 'w'), indent=2)


if __name__ == '__main__':
    main()
