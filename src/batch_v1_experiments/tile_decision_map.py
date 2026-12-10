#!/usr/bin/env python
"""Visualize per-tile V(ector)/B(itmap) decisions from the hybrid experiment."""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORK = r'E:/docer-res/_work_vtracer_400'
NAMES = ['almond', 'ashburn', 'bunnyloaf', 'cupxx', 'beaconn', 'bramkeg']
CELL = 240
PAD = 30
BG = (245, 246, 248)
VC = (223, 238, 226)   # light green
BC = (250, 224, 220)   # light red


def font(sz):
    for p in ['C:/Windows/Fonts/msyh.ttc', 'C:/Windows/Fonts/arial.ttf']:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def main():
    f = font(13)
    fb = font(16)
    W = CELL * 3 + PAD * 4
    rows = len(NAMES)
    H = (CELL + PAD) * rows + 50
    sheet = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(sheet)
    d.text((PAD, 10), '每块自动选择还原方式  V=矢量  B=位图(原始像素)', font=fb, fill=(30, 30, 30))
    for i, stem in enumerate(NAMES):
        ybase = 44 + i * (CELL + PAD)
        d.text((PAD, ybase), stem, font=fb, fill=(30, 30, 30))
        for j, N in enumerate([4, 8]):
            xbase = PAD + j * (CELL + PAD // 2)
            p = os.path.join(WORK, 'hybrid', f'{stem}_N{N}_decision.txt')
            dec = np.loadtxt(p, dtype=str, ndmin=2)
            s = CELL // N
            for r in range(N):
                for c in range(N):
                    col = VC if dec[r, c] == 'V' else BC
                    d.rectangle([xbase + c * s, ybase + 20 + r * s,
                                 xbase + (c + 1) * s - 1, ybase + 20 + (r + 1) * s - 1],
                                fill=col, outline=(255, 255, 255))
                    if N <= 4 or (r + c) % 2 == 0:
                        d.text((xbase + c * s + s // 2 - 4, ybase + 20 + r * s + s // 2 - 6),
                               dec[r, c], font=f, fill=(70, 70, 70))
            d.text((xbase, ybase + 20 + CELL + 2), f'N={N}', font=f, fill=(90, 90, 90))
    out = os.path.join(WORK, 'hybrid_decision_map.png')
    sheet.save(out)
    print('saved', out, sheet.size)


if __name__ == '__main__':
    main()
