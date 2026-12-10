#!/usr/bin/env python
"""Build visual QA sheet for tile experiment: source / N=1 / N=2 / N=4 / N=8."""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from vtracer_util import over_white, checker, composite_on

WORK = r'E:/docer-res/_work_vtracer_400'
SRC = r'E:/docer-res/国际版AI素材库-logo-入库版/LogoPNG'
NAMES = ['almond.png', 'ashburn.png', 'bunnyloaf.png', 'cupxx.png', 'beaconn.png', 'bramkeg.png']
Ns = [1, 2, 4, 8]
CELL = 400
LABEL = 28
BG = (20, 22, 28)


def font(sz):
    for p in ['C:/Windows/Fonts/msyh.ttc', 'C:/Windows/Fonts/arial.ttf']:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def main():
    f = font(16)
    fb = font(18)
    cols = ['源图'] + [f'N={n}' for n in Ns]
    W = CELL * len(cols)
    H = (CELL + LABEL) * len(NAMES) + LABEL
    sheet = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(sheet)
    for j, c in enumerate(cols):
        d.text((j * CELL + CELL // 2 - 20, 6), c, font=fb, fill=(240, 240, 240))
    for i, name in enumerate(NAMES):
        stem = os.path.splitext(name)[0]
        y0 = LABEL + i * (CELL + LABEL)
        src = np.asarray(Image.open(os.path.join(SRC, name)).convert('RGBA'))
        imgs = [src] + [
            np.asarray(Image.open(os.path.join(WORK, 'tileprobe', f'{stem}_N{n}.png')).convert('RGBA'))
            for n in Ns
        ]
        for j, rgba in enumerate(imgs):
            # checkerboard so soft edges are visible
            tile = checker(CELL, 20)
            im = Image.fromarray(rgba).resize((CELL, CELL), Image.LANCZOS)
            tile.alpha_composite(im)
            sheet.paste(tile.convert('RGB'), (j * CELL, y0 + LABEL))
        d.text((6, y0 + 6), stem, font=f, fill=(255, 200, 100))
        # draw grid lines on tiled panels to mark seams
        for j, n in enumerate(Ns, 1):
            x0 = j * CELL
            for k in range(1, n):
                p = x0 + k * CELL // n
                d.line([(p, y0 + LABEL), (p, y0 + LABEL + CELL)], fill=(255, 70, 70), width=1)
                d.line([(x0, y0 + LABEL + k * CELL // n), (x0 + CELL, y0 + LABEL + k * CELL // n)],
                       fill=(255, 70, 70), width=1)
    out = os.path.join(WORK, 'tile_probe_sheet.png')
    sheet.save(out)
    print('saved', out, sheet.size)


if __name__ == '__main__':
    main()
