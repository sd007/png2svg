#!/usr/bin/env python
"""Shared helpers for the vtracer 400x40Q transparent-logo batch."""
import io, re
import numpy as np
from PIL import Image
import resvg_py

OUT = 400
SVG_TAG_RE = re.compile(r'<svg\b[^>]*>')
WIDTH_RE = re.compile(r'\bwidth="[^"]+"')
HEIGHT_RE = re.compile(r'\bheight="[^"]+"')
PATH_RE = re.compile(r'<path\b')
FILL_RE = re.compile(r'fill="(#[0-9A-Fa-f]{3,8})"')


def prep(path, grid):
    """Premultiplied downsample to the trace grid + 50% alpha binarization."""
    im = Image.open(path).convert('RGBA')
    arr = np.asarray(im, dtype=np.float32)
    a = arr[:, :, 3:4] / 255.0
    premul = np.concatenate([arr[:, :, :3] * a, arr[:, :, 3:4]], axis=2)
    small = Image.fromarray(np.clip(premul + 0.5, 0, 255).astype(np.uint8), 'RGBA')
    if grid != im.width:
        small = small.resize((grid, grid), Image.LANCZOS)
    sc = np.asarray(small, dtype=np.float32)
    a2 = sc[:, :, 3:4] / 255.0
    rgb = np.clip(sc[:, :, :3] / np.maximum(a2, 1e-6), 0, 255)
    arr = np.concatenate([rgb, sc[:, :, 3:4]], axis=2)
    solid = arr[:, :, 3] >= 128
    arr[:, :, 3] = np.where(solid, 255.0, 0.0)
    arr[:, :, :3] = np.where(arr[:, :, 3:4] > 0, arr[:, :, :3], 255.0)
    return np.clip(arr + 0.5, 0, 255).astype(np.uint8)


def set_viewport(svg, grid, out=OUT):
    """width/height = out px; viewBox = traced grid coordinate system."""
    m = SVG_TAG_RE.search(svg)
    tag = m.group(0)
    tag = WIDTH_RE.sub(f'width="{out}"', tag, count=1)
    tag = HEIGHT_RE.sub(f'height="{out}"', tag, count=1)
    if 'viewBox' not in tag:
        tag = tag.replace('<svg', f'<svg viewBox="0 0 {grid} {grid}"', 1)
    return svg[:m.start()] + tag + svg[m.end():]


def render(svg_string, out=OUT):
    png = resvg_py.svg_to_bytes(svg_string=svg_string, width=out, height=out)
    return np.asarray(Image.open(io.BytesIO(png)).convert('RGBA'))


def over_white(rgba):
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    return rgba[:, :, :3].astype(np.float32) * a + 255.0 * (1 - a)


def metrics(src400, rend):
    s = over_white(src400)
    r = over_white(rend)
    mse = np.mean((s - r) ** 2)
    psnr = 10 * np.log10(255.0 ** 2 / mse) if mse > 0 else 99.0
    mae = np.mean(np.abs(s - r))
    sa = src400[:, :, 3] > 127
    ra = rend[:, :, 3] > 127
    inter = (sa & ra).sum()
    union = (sa | ra).sum()
    iou = inter / union if union else 1.0
    return psnr, mae, iou


def checker(size=400, step=20):
    tile = Image.new('RGBA', (size, size), (255, 255, 255, 255))
    d = __import__('PIL.ImageDraw', fromlist=['ImageDraw']).Draw(tile)
    for y in range(0, size, step):
        for x in range(0, size, step):
            if (x // step + y // step) % 2 == 0:
                d.rectangle([x, y, x + step, y + step], fill=(216, 216, 216, 255))
    return tile


def composite_on(rgba, bg):
    tile = checker(rgba.shape[0]) if bg == 'checker' else Image.new('RGBA', (rgba.shape[1], rgba.shape[0]), (255, 255, 255, 255) if bg == 'white' else (32, 32, 32, 255))
    tile.alpha_composite(Image.fromarray(rgba, 'RGBA'))
    return tile.convert('RGB')
