#!/usr/bin/env python
"""Tile-wise vectorization experiment.

Isolate ONE variable: global color clustering (N=1) vs local clustering (N>1).
Total traced pixels are constant (2048^2) for every N, so any difference comes
purely from clustering being global vs local.

Each NxN tile is traced at native resolution with vtracer, then stitched into a
single SVG via <g transform="translate(x,y)"> wrappers.
"""
import os, io, re, json, time, sys
import numpy as np
from PIL import Image
import vtracer, resvg_py

SRC = r'E:/docer-res/国际版AI素材库-logo-入库版/LogoPNG'
WORK = r'E:/docer-res/_work_vtracer_400'
OUT = 2048
PATH_RE = re.compile(r'<path\b[^>]*/>')


def trace_tile(arr, cp=6, mc=16, fs=6):
    h, w = arr.shape[:2]
    # vtracer's color-cluster builder divides by zero on empty/single-color
    # tiles (common for corner tiles of a centered logo). Skip them: an empty
    # tile is simply fully transparent -> emit no paths.
    solid = arr[:, :, 3] > 127
    if int(solid.sum()) < 16:
        return []
    # single solid color, fully opaque tile: emit one rect, avoid vtracer panic
    uniq = len(np.unique(arr[solid][:, :3], axis=0))
    if uniq < 2 and bool(solid.all()):
        col = '#%02X%02X%02X' % tuple(arr[0, 0, :3])
        return ['<path d="M0,0L%d,0l0,%dL0,%dZ" fill="%s"/>' % (w, h, h, col)]
    cfg = vtracer.Config()
    cfg.color_precision = cp
    cfg.max_colors = mc
    cfg.mode = 'polygon'
    cfg.filter_speckle = fs
    cfg.path_precision = 3
    try:
        svg = cfg.convert_pixels(np.ascontiguousarray(arr).tobytes(), w, h)
    except BaseException:
        return []
    return PATH_RE.findall(svg)


def vectorize_tiled(src, N, cp=6, mc=16, fs=6):
    H, W = src.shape[:2]
    tile = W // N
    parts = []
    for r in range(N):
        for c in range(N):
            y0, y1 = r * tile, (r + 1) * tile
            x0, x1 = c * tile, (c + 1) * tile
            paths = trace_tile(src[y0:y1, x0:x1], cp, mc, fs)
            if paths:
                parts.append('<g transform="translate(%d,%d)">' % (x0, y0)
                             + ''.join(paths) + '</g>')
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
           'viewBox="0 0 %d %d">' % (W, H, W, H)) + ''.join(parts) + '</svg>'
    return svg


def render(svg):
    png = resvg_py.svg_to_bytes(svg_string=svg, width=OUT, height=OUT)
    return np.asarray(Image.open(io.BytesIO(png)).convert('RGBA'))


def over_white(rgba):
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    return rgba[:, :, :3].astype(np.float32) * a + 255.0 * (1 - a)


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / mse)) if mse > 0 else 99.0


def seam_score(src_s, rend_s, N, tile):
    """Ratio of MAE on tile-boundary bands vs interior. >1 means visible seams."""
    d = np.abs(src_s - rend_s).mean(axis=2)
    band = np.zeros(d.shape, bool)
    for k in range(1, N):
        p = k * tile
        band[:, max(0, p - 2):p + 2] = True
        band[max(0, p - 2):p + 2, :] = True
    return float(d[band].mean() / max(d[~band].mean(), 1e-6))


def main():
    names = sys.argv[1:] or ['almond.png', 'ashburn.png', 'bunnyloaf.png', 'cupxx.png']
    Ns = [1, 2, 4, 8]
    rep = {}
    for name in names:
        path = os.path.join(SRC, name)
        src = np.asarray(Image.open(path).convert('RGBA'))
        src_s = over_white(src)
        rep[name] = {}
        for N in Ns:
            t0 = time.perf_counter()
            svg = vectorize_tiled(src, N)
            rend = render(svg)
            rend_s = over_white(rend)
            tile = OUT // N
            rep[name][N] = dict(
                psnr=round(psnr(src_s, rend_s), 2),
                mae=round(float(np.abs(src_s - rend_s).mean()), 2),
                seam=round(seam_score(src_s, rend_s, N, tile), 3) if N > 1 else 1.0,
                paths=svg.count('<path'),
                svg_kb=round(len(svg.encode()) / 1024, 1),
                sec=round(time.perf_counter() - t0, 1),
            )
            # save svg + render for visual QA
            stem = os.path.splitext(name)[0]
            os.makedirs(os.path.join(WORK, 'tileprobe'), exist_ok=True)
            open(os.path.join(WORK, 'tileprobe', f'{stem}_N{N}.svg'), 'w', encoding='utf-8').write(svg)
            Image.fromarray(rend).save(os.path.join(WORK, 'tileprobe', f'{stem}_N{N}.png'))
            print(f'{name:20s} N={N}  psnr={rep[name][N]["psnr"]:6.2f}  '
                  f'mae={rep[name][N]["mae"]:5.2f}  seam={rep[name][N]["seam"]:5.3f}  '
                  f'paths={rep[name][N]["paths"]:5d}  {rep[name][N]["sec"]:5.1f}s', flush=True)
    json.dump(rep, open(os.path.join(WORK, 'tileprobe', 'metrics.json'), 'w'), indent=2)


if __name__ == '__main__':
    main()
