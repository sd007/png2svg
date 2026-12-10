#!/usr/bin/env python
"""Visual A/B: source vs several trace grids, all rendered/composited at 400px."""
import os
from PIL import Image, ImageDraw
import vtracer
from vtracer_util import prep, set_viewport, render, checker, composite_on

SRC = r'E:/docer-res/国际版AI素材库-logo-入库版/LogoPNG'
NAMES = ['boobit.png','almond.png','bunsx.png','beaconn.png','ashburn.png','bramkeg.png']
GRIDS = [400, 800, 1200, 2048]
CELL = 240
HEAD = 22

cfg = vtracer.Config()
cfg.color_precision = 6
cfg.filter_speckle = 8
cfg.mode = 'polygon'
cfg.path_precision = 3
cfg.max_colors = 12

cols = 1 + len(GRIDS)  # source + 4
sheet = Image.new('RGB', (cols * CELL, len(NAMES) * CELL), (250, 250, 250))
d = ImageDraw.Draw(sheet)
headers = ['SOURCE'] + [f'grid{g}' for g in GRIDS]
for c, h in enumerate(headers):
    d.text((c * CELL + 4, 4), h, fill=(0, 0, 0))

for r, n in enumerate(NAMES):
    p = os.path.join(SRC, n)
    src = Image.open(p).convert('RGBA').resize((CELL - 8, CELL - 8), Image.LANCZOS)
    tile = checker(CELL - 8, 16)
    tile.alpha_composite(src)
    sheet.paste(tile.convert('RGB'), (4, r * CELL + HEAD))
    for c, g in enumerate(GRIDS, 1):
        arr = prep(p, g)
        try:
            svg = cfg.convert_pixels(arr.tobytes(), g, g)
            svg = set_viewport(svg, g, CELL - 8)
            rend = render(svg, CELL - 8)
            tile = checker(CELL - 8, 16)
            tile.alpha_composite(Image.fromarray(rend, 'RGBA'))
            sheet.paste(tile.convert('RGB'), (c * CELL + 4, r * CELL + HEAD))
        except BaseException as e:
            d.text((c * CELL + 4, r * CELL + HEAD + 40), f'ERR {type(e).__name__}', fill=(200, 0, 0))
    d.text((4, r * CELL + 4), n, fill=(0, 0, 0))

sheet.save('profile_ab.png')
print('saved profile_ab.png', sheet.size)
