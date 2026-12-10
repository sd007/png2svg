#!/usr/bin/env python
"""Build visual comparison sheets from the converted output.

- grid sheets: SOURCE (left) vs SVG render (right) on checkerboard, all 104
- worst/best hero sheets: 3-column SOURCE / SVG / DIFF heatmap
- html report: browse all 104 side-by-side with metrics
"""
import os, csv, json, html
from PIL import Image, ImageDraw, ImageFont, ImageChops, ImageEnhance
import numpy as np

SRC = r'E:/docer-res/国际版AI素材库-logo-入库版/LogoPNG'
WORK = r'E:/docer-res/_work_vtracer_400'
RENDER_DIR = os.path.join(WORK, 'render')
COMPARE_DIR = os.path.join(WORK, 'compare')
MANIFEST = os.path.join(WORK, 'manifest.csv')
REPORT = os.path.join(WORK, 'report.json')
OUT = 400


def load_font(sz):
    for p in (r'C:/Windows/Fonts/arial.ttf', r'C:/Windows/Fonts/segoeui.ttf'):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def checker(size, step=20):
    tile = Image.new('RGBA', (size, size), (255, 255, 255, 255))
    d = ImageDraw.Draw(tile)
    for y in range(0, size, step):
        for x in range(0, size, step):
            if (x // step + y // step) % 2 == 0:
                d.rectangle([x, y, x + step, y + step], fill=(214, 214, 214, 255))
    return tile


def read_rows():
    with open(MANIFEST, encoding='utf-8-sig') as fh:
        rows = list(csv.DictReader(fh))
    return rows


def cell_image(src_path, render_path, cell_w, cell_h, label):
    """Source | SVG side by side inside one cell."""
    img_sz = min(cell_w // 2 - 8, cell_h - 30)
    canvas = Image.new('RGB', (cell_w, cell_h), (245, 245, 245))
    d = ImageDraw.Draw(canvas)
    d.text((4, 4), label, fill=(0, 0, 0), font=load_font(13))
    for j, p in enumerate([src_path, render_path]):
        if os.path.exists(p):
            im = Image.open(p).convert('RGBA').resize((img_sz, img_sz), Image.LANCZOS)
        else:
            im = Image.new('RGBA', (img_sz, img_sz), (255, 0, 0, 255))
        bg = checker(img_sz, 12)
        bg.alpha_composite(im)
        canvas.paste(bg.convert('RGB'), (4 + j * (img_sz + 8), 24))
    return canvas


def build_grid_sheets(rows):
    """Big sheets, 4x4 cells per sheet (16 logos each), SOURCE | SVG."""
    font = load_font(13)
    cell_w, cell_h = 470, 264
    cols, rows_n = 4, 4
    per = cols * rows_n
    sheets = []
    for si in range(0, len(rows), per):
        chunk = rows[si:si + per]
        sheet = Image.new('RGB', (cols * cell_w, rows_n * cell_h + 24), (235, 235, 235))
        d = ImageDraw.Draw(sheet)
        d.text((10, 4), f'vtracer SVG 400x400 (rendered at 2048 for comparison)  |  LEFT=source PNG  RIGHT=SVG render  |  page {si//per+1}', fill=(0, 0, 0), font=font)
        for k, r in enumerate(chunk):
            src = os.path.join(SRC, r['name'])
            rend = os.path.join(RENDER_DIR, r['stem'] + '.png')
            label = f"{r['stem']}  psnr={r.get('psnr','?')}  {r.get('bytes_svg','?')}B"
            im = cell_image(src, rend, cell_w, cell_h, label)
            x = (k % cols) * cell_w
            y = (k // cols) * cell_h + 20
            sheet.paste(im, (x, y))
        path = os.path.join(COMPARE_DIR, f'contact_{si//per+1:02d}.png')
        sheet.save(path, optimize=True)
        sheets.append(path)
        print('saved', path)
    return sheets


def diff_image(src_path, rend_path, size=400):
    s = Image.open(src_path).convert('RGBA').resize((size, size), Image.LANCZOS)
    r = Image.open(rend_path).convert('RGBA').resize((size, size), Image.LANCZOS)
    # composite over white then abs diff
    def flat(im):
        a = np.asarray(im).astype(np.float32)
        al = a[:, :, 3:4] / 255
        return a[:, :, :3] * al + 255 * (1 - al)
    diff = np.abs(flat(s) - flat(r))
    diff = np.clip(diff * 4, 0, 255).astype(np.uint8)  # amplify 4x
    return Image.fromarray(diff, 'RGB')


def build_hero_sheet(rows, title, filename):
    """3 columns per logo: source PNG | SVG render | amplified diff (4x)."""
    img_sz = 150
    cell_w = img_sz * 3 + 20
    cell_h = img_sz + 24
    cols = 5
    sel = rows[:15]
    sheet = Image.new('RGB', (cols * cell_w, 3 * cell_h + 26), (240, 240, 240))
    d = ImageDraw.Draw(sheet)
    d.text((10, 4), title + '   |   columns: SOURCE / SVG / DIFF(4x)', fill=(0, 0, 0), font=load_font(14))
    for k, r in enumerate(sel):
        src = os.path.join(SRC, r['name'])
        rend = os.path.join(RENDER_DIR, r['stem'] + '.png')
        x = (k % cols) * cell_w
        y = (k // cols) * cell_h + 26
        d.text((x + 2, y - 16), f"{r['stem']} ({r.get('psnr','?')}dB)", fill=(0, 0, 0), font=load_font(12))
        # source
        bg = checker(img_sz, 12)
        bg.alpha_composite(Image.open(src).convert('RGBA').resize((img_sz, img_sz), Image.LANCZOS))
        sheet.paste(bg.convert('RGB'), (x, y))
        # svg render
        bg = checker(img_sz, 12)
        bg.alpha_composite(Image.open(rend).convert('RGBA').resize((img_sz, img_sz), Image.LANCZOS))
        sheet.paste(bg.convert('RGB'), (x + img_sz + 4, y))
        # diff
        diff = diff_image(src, rend, img_sz)
        sheet.paste(diff.convert('RGB'), (x + 2 * (img_sz + 4), y))
    path = os.path.join(COMPARE_DIR, filename)
    sheet.save(path, optimize=True)
    print('saved', path)
    return path


def build_html(rows, summary):
    best = sorted([r for r in rows if r.get('ok') == 'True' or r.get('ok') is True], key=lambda r: -float(r['psnr']))[:8]
    worst = sorted([r for r in rows if r.get('ok') == 'True' or r.get('ok') is True], key=lambda r: float(r['psnr']))[:8]
    def card(r):
        src = os.path.relpath(os.path.join(SRC, r['name']), WORK).replace('\\', '/')
        rend = os.path.relpath(os.path.join(RENDER_DIR, r['stem'] + '.png'), WORK).replace('\\', '/')
        return f'''<div class="card">
  <div class="pair">
    <div class="imgbox"><img src="{html.escape(src)}"><span>source PNG</span></div>
    <div class="imgbox"><img src="{html.escape(rend)}"><span>SVG → PNG（2048）</span></div>
  </div>
  <div class="meta"><b>{html.escape(r['stem'])}</b> · PSNR {r['psnr']}dB · MAE {r['mae']} · IoU {r['iou']} · {r['bytes_svg']}B · {r['paths']} paths</div>
</div>'''
    html_txt = f'''<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>vtracer 400×400 SVG 转换对比报告</title>
<style>
body{{font-family:system-ui,"Microsoft YaHei",sans-serif;margin:24px;background:#f6f7f9;color:#1a1a1a}}
h1{{font-size:22px}} h2{{font-size:18px;margin-top:34px;border-bottom:2px solid #444;padding-bottom:6px}}
.summary{{background:#fff;border:1px solid #dcdcdc;border-radius:10px;padding:16px 20px;line-height:1.8}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(560px,1fr));gap:16px}}
.card{{background:#fff;border:1px solid #dcdcdc;border-radius:10px;padding:10px;break-inside:avoid}}
.pair{{display:flex;gap:8px}} .imgbox{{flex:1;text-align:center}}
.imgbox img{{width:100%;height:auto;aspect-ratio:1;object-fit:contain;background:
  repeating-conic-gradient(#ddd 0% 25%, #fff 0% 50%) 0 0/20px 20px;border:1px solid #ccc;border-radius:6px}}
.imgbox span{{display:block;font-size:11px;color:#666;margin-top:4px}}
.meta{{font-size:12px;color:#444;margin-top:8px}}
</style></head><body>
<h1>vtracer：透明底 PNG → 透明底 400×400 SVG · 全量测试对比</h1>
<div class="summary">
源目录：<code>{html.escape(SRC)}</code><br>
共 <b>{summary['total']}</b> 张 · 成功 <b>{summary['success']}</b> · 失败 <b>{summary['failed']}</b> · 耗时 <b>{summary['elapsed_s']}s</b>（{summary['per_image_ms']}ms/张）<br>
trace 网格 {summary['grid']} → 输出 {summary['out_size']}×{summary['out_size']} · 参数 {html.escape(json.dumps(summary['spec'], ensure_ascii=False))}<br>
保真度：PSNR 均值 <b>{summary['psnr_mean']} dB</b>（v1: {summary.get('psnr_v1_mean','?')} → 提升 {summary.get('gain_mean','?')}，{summary.get('improved','?')}/{summary['total']} 张改善）· 范围 {summary['psnr_min']}~{summary['psnr_max']} · MAE {summary['mae_mean']} · IoU {summary['iou_mean']}<br>
PSNR 平均 {summary['psnr_mean']}dB（最低 {summary['psnr_min']} / 最高 {summary['psnr_max']}）· MAE 平均 {summary['mae_mean']} · 轮廓 IoU 平均 {summary['iou_mean']}
</div>
<h2>最佳 8 张（保真度最高）</h2><div class="grid">{''.join(card(r) for r in best)}</div>
<h2>最差 8 张（差异最大）</h2><div class="grid">{''.join(card(r) for r in worst)}</div>
<h2>全部 104 张</h2><div class="grid">{''.join(card(r) for r in rows if (r.get('ok')=='True' or r.get('ok') is True))}</div>
</body></html>'''
    p = os.path.join(COMPARE_DIR, 'report.html')
    with open(p, 'w', encoding='utf-8') as fh:
        fh.write(html_txt)
    print('saved', p)


if __name__ == '__main__':
    rows = read_rows()
    with open(REPORT, encoding='utf-8') as fh:
        summary = json.load(fh)['summary']
    build_grid_sheets(rows)
    ok = [r for r in rows if str(r.get('ok')) == 'True']
    worst = sorted(ok, key=lambda r: float(r['psnr']))[:15]
    best = sorted(ok, key=lambda r: -float(r['psnr']))[:15]
    build_hero_sheet(worst, 'WORST 15 by PSNR — source PNG (left)', 'worst15.png')
    build_hero_sheet(best, 'BEST 15 by PSNR — source PNG (left)', 'best15.png')
    build_html(rows, summary)
