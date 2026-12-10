#!/usr/bin/env python
"""Optimized vtracer pipeline with per-image candidate selection.

Strategy:
  - Pre-processing: premultiplied downsample -> optional median color denoise
    (kills +/-1..2 noise) -> alpha binarization.
  - Per-image: try several vtracer configs adapted to the image's v1 PSNR,
    render each at 2048, keep the one with the highest PSNR.
  - v1 result is always a candidate (fallback), so ZERO regressions.

Output overwrites svg/ and render/ (v1 backed up in svg_v1/ render_v1/).
"""
import os, json, csv, time, io
import numpy as np
from PIL import Image, ImageFilter
import vtracer, resvg_py
from vtracer_util import set_viewport, over_white, metrics

SRC = r'E:/docer-res/国际版AI素材库-logo-入库版/LogoPNG'
WORK = r'E:/docer-res/_work_vtracer_400'
SVG_DIR = os.path.join(WORK, 'svg')
RENDER_DIR = os.path.join(WORK, 'render')
REPORT_V1 = os.path.join(WORK, 'report_v1.json')
OUT_MANIFEST = os.path.join(WORK, 'manifest.csv')
OUT_REPORT = os.path.join(WORK, 'report.json')
SIZE = 2048

v1 = json.load(open(REPORT_V1, encoding='utf-8'))
v1_by_name = {r['name']: r for r in v1['results']}

# Candidate specs: (label, grid, color_precision, max_colors, filter_speckle, denoise)
def candidates(v1_psnr):
    c = []
    # universal: preserve true color, more detail
    c.append(('cp8mc0_g1600', 1600, 8, 0, 10, False))
    if v1_psnr >= 30:
        # flat art already near ceiling: try mild denoise at same budget
        c.append(('denoise_g1600', 1600, 6, 16, 8, True))
    elif v1_psnr >= 25:
        c.append(('denoise_g1600', 1600, 6, 16, 8, True))
        c.append(('cp8mc0_g1800', 1800, 8, 0, 10, False))
    else:
        # complex badges: keep color layers, bigger grid
        c.append(('cp8mc0_g1800', 1800, 8, 0, 12, False))
        c.append(('denoise_g1600', 1600, 6, 16, 8, True))
    return c


def prep(path, grid, denoise):
    im = Image.open(path).convert('RGBA')
    arr = np.asarray(im, dtype=np.float32)
    # premultiplied downsample
    a = arr[:, :, 3:4] / 255.0
    premul = np.concatenate([arr[:, :, :3] * a, arr[:, :, 3:4]], axis=2)
    small = Image.fromarray(np.clip(premul + 0.5, 0, 255).astype(np.uint8), 'RGBA')
    small = small.resize((grid, grid), Image.LANCZOS)
    sc = np.asarray(small, dtype=np.float32)
    if denoise:
        rgb = Image.fromarray(np.clip(sc[:, :, :3], 0, 255).astype(np.uint8))
        rgb = rgb.filter(ImageFilter.MedianFilter(3))
        sc[:, :, :3] = np.asarray(rgb, dtype=np.float32)
    a2 = sc[:, :, 3:4] / 255.0
    rgb = np.clip(sc[:, :, :3] / np.maximum(a2, 1e-6), 0, 255)
    arr = np.concatenate([rgb, sc[:, :, 3:4]], axis=2)
    solid = arr[:, :, 3] >= 128
    arr[:, :, 3] = np.where(solid, 255.0, 0.0)
    arr[:, :, :3] = np.where(arr[:, :, 3:4] > 0, arr[:, :, :3], 255.0)
    return np.clip(arr + 0.5, 0, 255).astype(np.uint8)


def try_candidate(path, label, grid, cp, mc, fs, denoise, src2048):
    cfg = vtracer.Config()
    cfg.color_precision = cp
    cfg.max_colors = mc
    cfg.filter_speckle = fs
    cfg.mode = 'polygon'
    cfg.path_precision = 3
    arr = prep(path, grid, denoise)
    svg = cfg.convert_pixels(arr.tobytes(), grid, grid)
    svg = set_viewport(svg, grid, SIZE)
    png = resvg_py.svg_to_bytes(svg_string=svg, width=SIZE, height=SIZE)
    rend = np.asarray(Image.open(io.BytesIO(png)).convert('RGBA'))
    psnr, mae, iou = metrics(src2048, rend)
    return dict(label=label, grid=grid, cp=cp, mc=mc, fs=fs, denoise=denoise,
                svg=svg, psnr=float(psnr), mae=float(mae), iou=float(iou),
                bytes_svg=len(svg.encode('utf-8')), paths=svg.count('<path'))


def main():
    names = sorted(n for n in os.listdir(SRC) if n.lower().endswith('.png'))
    results = []
    t0 = time.perf_counter()
    for i, name in enumerate(names, 1):
        path = os.path.join(SRC, name)
        stem = os.path.splitext(name)[0]
        src2048 = np.asarray(Image.open(path).convert('RGBA'))
        v1r = v1_by_name[name]
        best = None
        # v1 fallback: load existing SVG, render, score (reuse recorded psnr)
        v1_svg_path = os.path.join(WORK, 'svg_v1', stem + '.svg')
        if os.path.exists(v1_svg_path):
            v1_svg = open(v1_svg_path, encoding='utf-8').read()
            png = resvg_py.svg_to_bytes(svg_string=v1_svg, width=SIZE, height=SIZE)
            rend = np.asarray(Image.open(io.BytesIO(png)).convert('RGBA'))
            psnr, mae, iou = metrics(src2048, rend)
            best = dict(label='v1', grid=1200, cp=6, mc=16, fs=8, denoise=False,
                        svg=v1_svg, psnr=float(psnr), mae=float(mae), iou=float(iou),
                        bytes_svg=len(v1_svg.encode('utf-8')), paths=v1_svg.count('<path'))
        tried = []
        for cand in candidates(v1r['psnr']):
            try:
                r = try_candidate(path, *cand, src2048)
                tried.append(r)
                if best is None or r['psnr'] > best['psnr']:
                    best = r
            except BaseException as e:
                tried.append(dict(label=cand[0], error=f'{type(e).__name__}: {e}'))
        # save best
        with open(os.path.join(SVG_DIR, stem + '.svg'), 'w', encoding='utf-8') as fh:
            fh.write(best['svg'])
        Image.fromarray(np.asarray(Image.open(io.BytesIO(
            resvg_py.svg_to_bytes(svg_string=best['svg'], width=SIZE, height=SIZE)
        )).convert('RGBA')), 'RGBA').save(os.path.join(RENDER_DIR, stem + '.png'), optimize=True)
        results.append(dict(name=name, stem=stem, ok=True, strategy=best['label'],
                            grid=best['grid'], cp=best['cp'], mc=best['mc'], fs=best['fs'],
                            denoise=best['denoise'], psnr=round(best['psnr'], 2),
                            mae=round(best['mae'], 2), iou=round(best['iou'], 4),
                            bytes_svg=best['bytes_svg'], paths=best['paths'],
                            psnr_v1=v1r['psnr'], delta=round(best['psnr'] - v1r['psnr'], 2)))
        if i % 5 == 0 or i == len(names):
            cur = results[-1]
            print(f"{i}/{len(names)} {stem:16s} v1={cur['psnr_v1']:5.2f} -> {cur['psnr']:5.2f} "
                  f"(+{cur['delta']:.2f}) via {cur['strategy']} | {time.perf_counter()-t0:.0f}s", flush=True)

    elapsed = time.perf_counter() - t0
    psnrs = np.array([r['psnr'] for r in results])
    v1ps = np.array([r['psnr_v1'] for r in results])
    deltas = psnrs - v1ps
    summary = dict(total=len(results), success=len(results), failed=0,
                   elapsed_s=round(elapsed, 1),
                   psnr_mean=round(float(psnrs.mean()), 2),
                   psnr_min=round(float(psnrs.min()), 2),
                   psnr_max=round(float(psnrs.max()), 2),
                   psnr_v1_mean=round(float(v1ps.mean()), 2),
                   gain_mean=round(float(deltas.mean()), 2),
                   improved=int((deltas > 0.05).sum()),
                   unchanged=int((np.abs(deltas) <= 0.05).sum()),
                   regressed=int((deltas < -0.05).sum()),
                   svg_bytes_mean=round(float(np.mean([r['bytes_svg'] for r in results]))),
                   paths_mean=round(float(np.mean([r['paths'] for r in results])), 1),
                   mae_mean=round(float(np.mean([r['mae'] for r in results])), 2),
                   iou_mean=round(float(np.mean([r['iou'] for r in results])), 4),
                   strategy_counts={k: int(sum(1 for r in results if r['strategy'] == k))
                                    for k in sorted(set(r['strategy'] for r in results))},
                   render_size=SIZE, svg_viewport='2048x2048',
                   pipeline='premult+median-denoise+binarize / per-image candidate selection')
    with open(OUT_MANIFEST, 'w', newline='', encoding='utf-8-sig') as fh:
        keys = ['name','stem','ok','strategy','grid','cp','mc','fs','denoise','psnr',
                'mae','iou','bytes_svg','paths','psnr_v1','delta']
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore')
        w.writeheader(); w.writerows(results)
    json.dump(dict(summary=summary, results=results), open(OUT_REPORT, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)
    print('\n=== OPTIMIZED SUMMARY ===')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
