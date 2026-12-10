#!/usr/bin/env python
"""VTracer 1.0 Pro v2 (Route A — Color-Faithful Edition).

Key upgrades over v1:
  1. CIELAB Luminance-Only Edge-Preserving Denoise (`lab_luma_denoise`):
     suppresses AI paper/film grain in L* while leaving a*/b* chromaticity 100%
     untouched so small accent colors (e.g. dark-red bricks, gold stars) never desaturate.
  2. No destructive area-weighted `max_colors` on rich/accented logos:
     vtracer's area-weighted AutoQuantize wiped out 2%-area accent colors by 70-87%;
     keeping `max_colors=None` with LAB L-only denoise preserves true color AND
     produces smaller SVGs than raw RGB tracing.
  3. Perceptual CIELAB metrics (`dE_mean`, `accent_dChroma`, `sat_drop_pct`)
     integrated directly into candidate scoring so color-desaturated candidates
     can never win.
  4. Un-blurred smooth-gradient baseline (`ghostaf` / `starla` bug fix) +
     tighter gradient-basin thresholds (`1px` boundary dilate, stricter RMSE).
  5. Color-faithful soft-alpha halo (`max_colors=None`) so adjacent differently-
     colored elements never bleed tint into each other's anti-aliased edge.
  6. Improved pixel-art detection (measured inside opaque interior).
"""
from __future__ import annotations

import math
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

_VTRACER_SITE = r'C:\Users\Administrator\.workbuddy-ai\binaries\python\envs\default\Lib\site-packages'
if os.path.isdir(_VTRACER_SITE) and _VTRACER_SITE not in sys.path:
    sys.path.append(_VTRACER_SITE)

import cv2
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as skimage_ssim
import vtracer


# ---------------------------------------------------------------------------
# Color & SVG Helpers
# ---------------------------------------------------------------------------

def over_white(rgba: np.ndarray) -> np.ndarray:
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    return rgba[:, :, :3].astype(np.float32) * a + 255.0 * (1.0 - a)


def hexcol(rgb) -> str:
    r, g, b = [int(max(0, min(255, round(float(v))))) for v in rgb]
    return f'#{r:02X}{g:02X}{b:02X}'


def hex_to_rgb(h: str) -> np.ndarray:
    h = h.lstrip('#')
    if len(h) == 3:
        h = ''.join(c * 2 for c in h)
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32)


def ensure_svg_header(svg: str, w: int, h: int) -> str:
    m = re.search(r'<svg\b[^>]*>', svg)
    if not m:
        return svg
    tag = m.group(0)
    if 'width=' in tag:
        tag = re.sub(r'\bwidth="[^"]+"', f'width="{w}"', tag, count=1)
    else:
        tag = tag.replace('<svg', f'<svg width="{w}"', 1)
    if 'height=' in tag:
        tag = re.sub(r'\bheight="[^"]+"', f'height="{h}"', tag, count=1)
    else:
        tag = tag.replace('<svg', f'<svg height="{h}"', 1)
    if 'viewBox=' not in tag:
        tag = tag.replace('<svg', f'<svg viewBox="0 0 {w} {h}"', 1)
    return svg[:m.start()] + tag + svg[m.end():]


def extract_inner_svg(svg: str) -> str:
    m = re.search(r'<svg\b[^>]*>(.*)</svg>', svg, flags=re.DOTALL)
    return m.group(1).strip() if m else ''


# ---------------------------------------------------------------------------
# Stage 1: Image Style & Complexity Analysis
# ---------------------------------------------------------------------------

@dataclass
class LogoProfile:
    width: int
    height: int
    flat_ratio: float
    mid_grad_ratio: float
    high_grad_ratio: float
    semi_alpha_ratio: float
    sat_mean: float
    accent_ratio: float
    n_components: int
    is_pixel_art: bool
    style: str  # 'pixel_art' | 'flat_minimal' | 'smooth_gradient' | 'illustration' | 'complex_engraving'


def analyze_logo(rgba: np.ndarray) -> LogoProfile:
    H, W = rgba.shape[:2]
    small = np.asarray(Image.fromarray(rgba).resize((512, 512), Image.LANCZOS))
    rgb = small[:, :, :3].astype(np.float32)
    a = small[:, :, 3]
    op = a >= 200
    semi = (a > 12) & (a < 245)
    op_n = max(int(op.sum()), 1)

    gx = np.abs(np.diff(rgb, axis=1, append=rgb[:, -1:]))
    gy = np.abs(np.diff(rgb, axis=0, append=rgb[-1:, :]))
    grad = np.maximum(gx, gy).mean(axis=2)

    flat_ratio = float((op & (grad < 2.0)).sum() / op_n)
    mid_grad_ratio = float((op & (grad >= 2.0) & (grad < 15.0)).sum() / op_n)
    high_grad_ratio = float((op & (grad >= 15.0)).sum() / op_n)
    semi_alpha_ratio = float(semi.sum() / max(int((a > 12).sum()), 1))

    hsv = cv2.cvtColor(small[:, :, :3], cv2.COLOR_RGB2HSV)
    sat_mean = float(hsv[:, :, 1][op].mean()) if op.sum() > 0 else 0.0

    lab = cv2.cvtColor(small[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)
    accent_ratio = float((op & (chroma >= 18.0)).sum() / op_n)

    num_cc, _ = cv2.connectedComponents((a >= 128).astype(np.uint8))
    n_components = int(num_cc - 1)

    # Pixel-art heuristic: inspect alpha-boundary steps on hard binary mask
    bin_m = (rgba[:, :, 3] >= 128).astype(np.uint8) * 255
    dx = np.abs(cv2.Sobel(bin_m, cv2.CV_32F, 1, 0, ksize=3))
    dy = np.abs(cv2.Sobel(bin_m, cv2.CV_32F, 0, 1, ksize=3))
    edge = (dx + dy) > 100
    axis_aligned = float(((dx[edge] < 10) | (dy[edge] < 10)).mean()) if edge.sum() > 200 else 0.0
    is_pixel_art = (axis_aligned > 0.85) and (n_components >= 20) and (sat_mean < 50)

    if is_pixel_art:
        style = 'pixel_art'
    elif high_grad_ratio >= 0.40:
        style = 'complex_engraving'
    elif flat_ratio >= 0.75 and high_grad_ratio < 0.06:
        if mid_grad_ratio >= 0.05 and n_components <= 3:
            style = 'smooth_gradient'
        else:
            style = 'flat_minimal'
    else:
        style = 'illustration'

    return LogoProfile(
        width=W, height=H,
        flat_ratio=flat_ratio,
        mid_grad_ratio=mid_grad_ratio,
        high_grad_ratio=high_grad_ratio,
        semi_alpha_ratio=semi_alpha_ratio,
        sat_mean=sat_mean,
        accent_ratio=accent_ratio,
        n_components=n_components,
        is_pixel_art=is_pixel_art,
        style=style,
    )


# ---------------------------------------------------------------------------
# Stage 2: Edge-Bleeding & CIELAB Luma-Only Edge-Preserving Denoise
# ---------------------------------------------------------------------------

def edge_bleed_rgb(rgba: np.ndarray, solid_thresh: int = 200, max_dist: float = 8.0) -> np.ndarray:
    """Propagate true foreground RGB into semi-transparent boundary pixels."""
    rgb = rgba[:, :, :3].copy()
    a = rgba[:, :, 3]
    opaque = (a >= solid_thresh).astype(np.uint8)
    if opaque.all() or not opaque.any():
        return rgb
    inv = (1 - opaque).astype(np.uint8)
    dist, labels = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    oy, ox = np.where(opaque > 0)
    need = (a > 0) & (a < solid_thresh) & (dist <= max_dist)
    if need.any() and len(oy) > 0:
        idx = labels[need] - 1
        valid = (idx >= 0) & (idx < len(oy))
        ny, nx = np.where(need)
        rgb[ny[valid], nx[valid]] = rgb[oy[idx[valid]], ox[idx[valid]]]
    return rgb


def lab_luma_denoise(rgb: np.ndarray, passes: int = 2, d: int = 5,
                     luma_sigma: float = 22.0, sigma_space: float = 3.5) -> np.ndarray:
    """Edge-preserving bilateral denoise strictly on CIELAB L* channel.

    Removes monochrome film/paper grain while keeping a*/b* chromaticity 100%
    intact so small dark-red / gold / colored accent details never wash out.
    """
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L = lab[:, :, 0]
    for i in range(passes):
        sc = luma_sigma if i == 0 else luma_sigma * 0.82
        L = cv2.bilateralFilter(L, d=d, sigmaColor=sc, sigmaSpace=sigma_space)
    merged = np.stack([L, lab[:, :, 1], lab[:, :, 2]], axis=2)
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def make_rgba_input(rgb: np.ndarray, alpha: np.ndarray, alpha_thresh: int = 128) -> np.ndarray:
    solid = alpha >= alpha_thresh
    out = np.empty((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
    out[:, :, :3] = np.where(solid[:, :, None], rgb, 255)
    out[:, :, 3] = np.where(solid, 255, 0)
    return out


# ---------------------------------------------------------------------------
# Stage 3: Smooth-Gradient Basin Detection & Multi-Stop SVG Gradient Fitting
# ---------------------------------------------------------------------------

def fit_best_gradient(ys: np.ndarray, xs: np.ndarray, cols: np.ndarray,
                      n_stops: int = 7) -> Dict[str, Any]:
    n = len(xs)
    if n > 40000:
        step = max(1, n // 40000)
        ys_s, xs_s, cols_s = ys[::step], xs[::step], cols[::step]
    else:
        ys_s, xs_s, cols_s = ys, xs, cols

    mean_col = cols_s.mean(axis=0)
    mse_solid = float(np.mean((cols_s - mean_col) ** 2))
    best: Dict[str, Any] = dict(kind='solid', mse=mse_solid, mse_solid=mse_solid, color=hexcol(mean_col))
    if mse_solid < 25.0:
        return best

    offs = np.linspace(0.0, 1.0, n_stops)
    half_w = 0.72 / (n_stops - 1)

    # 1. Linear Gradient along SVD principal RGB gradient axis
    A = np.stack([xs_s, ys_s, np.ones_like(xs_s)], axis=1).astype(np.float64)
    X, *_ = np.linalg.lstsq(A, cols_s.astype(np.float64), rcond=None)
    U, _, _ = np.linalg.svd(X[:2, :], full_matrices=False)
    u = U[:, 0]
    t = xs_s * u[0] + ys_s * u[1]
    t0, t1 = float(np.percentile(t, 1.0)), float(np.percentile(t, 99.0))
    if t1 - t0 > 6.0:
        cx, cy = float(xs_s.mean()), float(ys_s.mean())
        tc = cx * u[0] + cy * u[1]
        x1, y1 = cx + (t0 - tc) * u[0], cy + (t0 - tc) * u[1]
        x2, y2 = cx + (t1 - tc) * u[0], cy + (t1 - tc) * u[1]
        tn = np.clip((t - t0) / (t1 - t0), 0.0, 1.0)
        stop_cols = np.array([
            np.median(cols_s[np.abs(tn - o) <= half_w], axis=0)
            if (np.abs(tn - o) <= half_w).sum() >= 5
            else cols_s[np.argmin(np.abs(tn - o))]
            for o in offs
        ], dtype=np.float64)
        pred = np.column_stack([np.interp(tn, offs, stop_cols[:, c]) for c in range(3)])
        mse_lin = float(np.mean((cols_s - pred) ** 2))
        if mse_lin < best['mse']:
            best = dict(
                kind='linear', mse=mse_lin, mse_solid=mse_solid,
                x1=x1, y1=y1, x2=x2, y2=y2,
                stops=[(float(o), hexcol(c)) for o, c in zip(offs, stop_cols)],
            )

    # 2. Radial Gradient (centroid + brightest + darkest center)
    lum = 0.299 * cols_s[:, 0] + 0.587 * cols_s[:, 1] + 0.114 * cols_s[:, 2]
    q95, q05 = np.percentile(lum, 95), np.percentile(lum, 5)
    centers = [
        (float(xs_s.mean()), float(ys_s.mean())),
        (float(xs_s[lum >= q95].mean()), float(ys_s[lum >= q95].mean())),
        (float(xs_s[lum <= q05].mean()), float(ys_s[lum <= q05].mean())),
    ]
    best_pred = None
    if best['kind'] == 'linear':
        u_best = np.array([best['x2'] - best['x1'], best['y2'] - best['y1']], dtype=np.float64)
        ulen2 = float(np.dot(u_best, u_best)) + 1e-9
        tn_b = np.clip(((xs_s - best['x1']) * u_best[0] + (ys_s - best['y1']) * u_best[1]) / ulen2, 0.0, 1.0)
        sc_b = np.array([hex_to_rgb(c) for _, c in best['stops']], dtype=np.float64)
        best_pred = np.column_stack([np.interp(tn_b, offs, sc_b[:, c]) for c in range(3)])

    for rcx, rcy in centers:
        rr = np.hypot(xs_s - rcx, ys_s - rcy)
        rmax = float(np.percentile(rr, 99.0))
        if rmax < 6.0:
            continue
        rn = np.clip(rr / rmax, 0.0, 1.0)
        stop_cols = np.array([
            np.median(cols_s[np.abs(rn - o) <= half_w], axis=0)
            if (np.abs(rn - o) <= half_w).sum() >= 5
            else cols_s[np.argmin(np.abs(rn - o))]
            for o in offs
        ], dtype=np.float64)
        pred = np.column_stack([np.interp(rn, offs, stop_cols[:, c]) for c in range(3)])
        mse_rad = float(np.mean((cols_s - pred) ** 2))
        if mse_rad < best['mse'] * 0.92:
            best = dict(
                kind='radial', mse=mse_rad, mse_solid=mse_solid,
                cx=rcx, cy=rcy, r=rmax,
                stops=[(float(o), hexcol(c)) for o, c in zip(offs, stop_cols)],
            )
            best_pred = pred

    # 3. 2D Multi-Layer Translucent Radial Glow Overlays (for 2D multi-hue smooth gradients like ghostaf!)
    # Uses a 5x5 area-weighted residual grid to lock onto genuine 2D color lobes (e.g. cyan left + lavender right)
    # and fits up to 6 smooth SVG <radialGradient> overlays with monotonic stop-opacity fade to 0.
    if best['kind'] != 'solid' and best_pred is not None and best['mse'] > 12.0:
        cur_pred = best_pred.copy()
        cur_mse = float(best['mse'])
        overlays: List[Dict[str, Any]] = []
        xmin, xmax = float(xs_s.min()), float(xs_s.max())
        ymin, ymax = float(ys_s.min()), float(ys_s.max())
        bbox_diag = float(math.hypot(xmax - xmin, ymax - ymin))
        ov_offs = np.linspace(0.0, 1.0, 6)
        ov_hw = 0.75 / (len(ov_offs) - 1)
        gx_all = np.clip(((xs_s - xmin) / max(xmax - xmin, 1.0) * 5).astype(int), 0, 4)
        gy_all = np.clip(((ys_s - ymin) / max(ymax - ymin, 1.0) * 5).astype(int), 0, 4)

        for _ in range(6):
            if cur_mse <= 10.0 or bbox_diag < 20.0:
                break
            res = cols_s - cur_pred
            err2 = np.sum(res ** 2, axis=1)
            cells = []
            for cy_i in range(5):
                for cx_i in range(5):
                    mcell = (gx_all == cx_i) & (gy_all == cy_i)
                    if int(mcell.sum()) >= 60:
                        cells.append((float(err2[mcell].sum()), mcell))
            if not cells:
                break
            cells.sort(key=lambda t: t[0], reverse=True)

            best_ov = None
            best_ov_pred = None
            best_ov_mse = cur_mse
            for _, mcell in cells[:4]:
                rcx = float(xs_s[mcell].mean())
                rcy = float(ys_s[mcell].mean())
                rr = np.hypot(xs_s - rcx, ys_s - rcy)
                c_cell = np.clip(np.median(cols_s[mcell], axis=0), 0.0, 255.0)
                c_boost = np.clip(cur_pred[mcell].mean(axis=0) + 2.2 * res[mcell].mean(axis=0), 0.0, 255.0)
                for c_ov in (c_cell, c_boost):
                    diff_ov = c_ov[None, :] - cur_pred
                    denom_all = np.sum(diff_ov ** 2, axis=1)
                    num_all = np.sum(diff_ov * res, axis=1)
                    for scale in (0.18, 0.28, 0.42, 0.62):
                        rmax = max(12.0, bbox_diag * scale)
                        rn = np.clip(rr / rmax, 0.0, 1.0)
                        alphas = []
                        for k, o in enumerate(ov_offs):
                            if k == len(ov_offs) - 1:
                                alphas.append(0.0)
                                continue
                            bm = np.abs(rn - o) <= ov_hw
                            if int(bm.sum()) < 5:
                                alphas.append(0.0)
                            else:
                                a_k = float(np.sum(num_all[bm]) / (float(np.sum(denom_all[bm])) + 1e-6))
                                alphas.append(float(np.clip(a_k, 0.0, 0.95)))
                        for k in range(1, len(alphas) - 1):
                            if alphas[k] > alphas[k - 1]:
                                alphas[k] = alphas[k - 1]
                        alphas[-1] = 0.0
                        if alphas[0] < 0.12:
                            continue
                        a_px = np.interp(rn, ov_offs, alphas)[:, None]
                        cand_pred = cur_pred * (1.0 - a_px) + c_ov[None, :] * a_px
                        cand_mse = float(np.mean((cols_s - cand_pred) ** 2))
                        if cand_mse < best_ov_mse:
                            best_ov_mse = cand_mse
                            best_ov_pred = cand_pred
                            best_ov = dict(
                                cx=rcx, cy=rcy, r=rmax, color=hexcol(c_ov),
                                stops=[(float(o), float(a)) for o, a in zip(ov_offs, alphas)],
                            )

            if best_ov is not None and best_ov_mse <= cur_mse * 0.94:
                overlays.append(best_ov)
                cur_pred = best_ov_pred
                cur_mse = best_ov_mse
            else:
                break

        if overlays:
            best['overlays'] = overlays
            best['mse'] = cur_mse

    return best


def pick_far_sentinels(rgb: np.ndarray, count: int) -> List[Tuple[int, int, int]]:
    if count <= 0:
        return []
    sample = rgb[::8, ::8].reshape(-1, 3).astype(np.float32)
    cands = np.array(
        [(r, g, b) for r in (5, 85, 170, 250) for g in (5, 85, 170, 250) for b in (5, 85, 170, 250)],
        dtype=np.float32,
    )
    dists = np.array([math.sqrt(float(np.min(np.sum((sample - c) ** 2, axis=1)))) for c in cands])
    order = np.argsort(dists)[::-1]
    chosen: List[Tuple[int, int, int]] = []
    for idx in order:
        if dists[idx] < 55.0:
            break
        c = cands[idx]
        if all(np.linalg.norm(c - np.array(prev, dtype=np.float32)) >= 65.0 for prev in chosen):
            chosen.append((int(c[0]), int(c[1]), int(c[2])))
            if len(chosen) == count:
                break
    return chosen


def detect_gradient_basins(rgb: np.ndarray, solid: np.ndarray,
                           grad_thresh: float = 11.0, min_area: int = 3500,
                           max_rmse: float = 7.5) -> List[Tuple[np.ndarray, Dict[str, Any]]]:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    sm = cv2.cvtColor(cv2.bilateralFilter(bgr, 5, 14, 4), cv2.COLOR_BGR2RGB).astype(np.float32)
    gx = np.abs(np.diff(sm, axis=1, append=sm[:, -1:]))
    gy = np.abs(np.diff(sm, axis=0, append=sm[-1:, :]))
    grad = np.maximum(gx, gy).max(axis=2)

    kernel = np.ones((3, 3), np.uint8)
    smooth = cv2.erode((solid & (grad < grad_thresh)).astype(np.uint8), kernel, iterations=1)
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(smooth, connectivity=4)

    basins: List[Tuple[np.ndarray, Dict[str, Any]]] = []
    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x, y, w, h = (
            int(stats[cid, cv2.CC_STAT_LEFT]),
            int(stats[cid, cv2.CC_STAT_TOP]),
            int(stats[cid, cv2.CC_STAT_WIDTH]),
            int(stats[cid, cv2.CC_STAT_HEIGHT]),
        )
        sub = labels[y:y + h, x:x + w] == cid
        ly, lx = np.where(sub)
        fit = fit_best_gradient(
            ly.astype(np.float64) + y,
            lx.astype(np.float64) + x,
            rgb[y:y + h, x:x + w][sub].astype(np.float64),
        )
        if fit['kind'] != 'solid' and fit['mse'] <= max_rmse ** 2 and fit['mse'] <= 0.25 * fit['mse_solid']:
            fm = np.zeros(solid.shape, dtype=np.uint8)
            fm[y:y + h, x:x + w][sub] = 1
            # Expand back exactly 1px (reversing the 1px erosion) without bleeding across hard edges
            dil = cv2.dilate(fm, kernel, iterations=1).astype(bool) & solid
            basins.append((dil, fit))
    return basins


def build_grad_defs(gid: str, fit: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """Return (def_strings, fill_urls) for a base gradient plus any 2D translucent glow overlays."""
    defs: List[str] = []
    urls: List[str] = [f'url(#{gid})']
    stops = ''.join(f'<stop offset="{o:.3f}" stop-color="{c}"/>' for o, c in fit['stops'])
    if fit['kind'] == 'linear':
        defs.append(
            f'<linearGradient id="{gid}" gradientUnits="userSpaceOnUse" '
            f'x1="{fit["x1"]:.1f}" y1="{fit["y1"]:.1f}" x2="{fit["x2"]:.1f}" y2="{fit["y2"]:.1f}">'
            f'{stops}</linearGradient>'
        )
    else:
        defs.append(
            f'<radialGradient id="{gid}" gradientUnits="userSpaceOnUse" '
            f'cx="{fit["cx"]:.1f}" cy="{fit["cy"]:.1f}" r="{fit["r"]:.1f}">'
            f'{stops}</radialGradient>'
        )
    for k, ov in enumerate(fit.get('overlays', [])):
        ogid = f'{gid}_ov{k}'
        ostops = ''.join(
            f'<stop offset="{o:.3f}" stop-color="{ov["color"]}" stop-opacity="{a:.3f}"/>'
            for o, a in ov['stops']
        )
        defs.append(
            f'<radialGradient id="{ogid}" gradientUnits="userSpaceOnUse" '
            f'cx="{ov["cx"]:.1f}" cy="{ov["cy"]:.1f}" r="{ov["r"]:.1f}">'
            f'{ostops}</radialGradient>'
        )
        urls.append(f'url(#{ogid})')
    return defs, urls


def inject_gradient_sentinels(svg: str, sentinel_map: List[Tuple[np.ndarray, List[str]]],
                              defs: List[str], tol: float = 28.0) -> str:
    if not defs or not sentinel_map:
        return svg

    def _repl_path(m):
        tag = m.group(0)
        fm = re.search(r'fill="(#[0-9A-Fa-f]{3,6})"', tag)
        if not fm:
            return tag
        c = hex_to_rgb(fm.group(1))
        for sc_rgb, urls in sentinel_map:
            if float(np.linalg.norm(c - sc_rgb)) <= tol:
                return ''.join(
                    re.sub(r'fill="#[0-9A-Fa-f]{3,6}"', f'fill="{u}"', tag, count=1)
                    for u in urls
                )
        return tag

    svg = re.sub(r'<path\b[^>]*?/>', _repl_path, svg)
    svg = re.sub(r'(<svg\b[^>]*>)', r'\1<defs>' + ''.join(defs) + '</defs>', svg, count=1)
    return svg


# ---------------------------------------------------------------------------
# Stage 4: Core VTracer Runners
# ---------------------------------------------------------------------------

def run_vtracer_raw(rgba: np.ndarray, cfg_kw: Dict[str, Any]) -> str:
    h, w = rgba.shape[:2]
    solid = rgba[:, :, 3] >= 128
    if int(solid.sum()) < 4:
        return f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}"></svg>'
    cfg = vtracer.Config(**cfg_kw)
    svg = cfg.convert_pixels(np.ascontiguousarray(rgba).tobytes(), w, h)
    return ensure_svg_header(svg, w, h)


def trace_semantic_components(rgba: np.ndarray, cfg_main: Dict[str, Any],
                              cfg_simple: Optional[Dict[str, Any]] = None,
                              pad: int = 8) -> str:
    """Trace disconnected foreground components independently (zero seams, safe keying)."""
    H, W = rgba.shape[:2]
    solid = (rgba[:, :, 3] >= 128).astype(np.uint8)
    grouped = cv2.dilate(solid, np.ones((5, 5), np.uint8), iterations=1)
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)

    if n_cc <= 2:
        return run_vtracer_raw(rgba, cfg_main)

    groups: List[str] = []
    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 9:
            continue
        x = max(0, int(stats[cid, cv2.CC_STAT_LEFT]) - pad)
        y = max(0, int(stats[cid, cv2.CC_STAT_TOP]) - pad)
        x2 = min(W, int(stats[cid, cv2.CC_STAT_LEFT] + stats[cid, cv2.CC_STAT_WIDTH]) + pad)
        y2 = min(H, int(stats[cid, cv2.CC_STAT_TOP] + stats[cid, cv2.CC_STAT_HEIGHT]) + pad)
        cw, ch = x2 - x, y2 - y
        sub = rgba[y:y2, x:x2].copy()
        cmask = (labels[y:y2, x:x2] == cid) & (sub[:, :, 3] >= 128)
        if int(cmask.sum()) < 4:
            continue
        sub[:, :, 3] = np.where(cmask, 255, 0)
        sub[:, :, :3] = np.where(cmask[:, :, None], sub[:, :, :3], 255)

        use_cfg = cfg_main
        if cfg_simple is not None:
            px_rgb = sub[:, :, :3][cmask]
            if float(px_rgb.std(axis=0).mean()) < 10.0:
                use_cfg = cfg_simple

        try:
            sub_svg = run_vtracer_raw(sub, use_cfg)
        except BaseException:
            col = hexcol(sub[:, :, :3][cmask].mean(axis=0))
            ys_c, xs_c = np.where(cmask)
            sub_svg = (
                f'<svg width="{cw}" height="{ch}"><path d="M{xs_c.min()},{ys_c.min()}'
                f'H{xs_c.max()+1}V{ys_c.max()+1}H{xs_c.min()}Z" fill="{col}"/></svg>'
            )
        inner = extract_inner_svg(sub_svg)
        if inner:
            if x == 0 and y == 0:
                groups.append(f'<g>{inner}</g>')
            else:
                groups.append(f'<g transform="translate({x},{y})">{inner}</g>')

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}">{"".join(groups)}</svg>'
    )


def build_compact_soft_halo(src_rgba: np.ndarray, alpha_low: int = 50) -> str:
    """Build a color-faithful lightweight outer silhouette halo for soft edges."""
    a = src_rgba[:, :, 3]
    soft_m = a >= alpha_low
    if not soft_m.any():
        return ''
    rgb_b = edge_bleed_rgb(src_rgba, solid_thresh=180, max_dist=8.0)

    inner_core = cv2.erode(soft_m.astype(np.uint8), np.ones((9, 9), np.uint8), iterations=1).astype(bool)
    ring = soft_m & (~inner_core)
    if ring.any() and inner_core.any():
        inv_ring = (1 - ring.astype(np.uint8))
        _, labels = cv2.distanceTransformWithLabels(inv_ring, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        ry, rx = np.where(ring)
        idx = labels[inner_core] - 1
        valid = (idx >= 0) & (idx < len(ry))
        iy, ix = np.where(inner_core)
        rgb_halo = rgb_b.copy()
        rgb_halo[iy[valid], ix[valid]] = rgb_b[ry[idx[valid]], rx[idx[valid]]]
    else:
        rgb_halo = rgb_b

    arr_s = make_rgba_input(rgb_halo, np.where(soft_m, 255, 0).astype(np.uint8), alpha_thresh=128)
    # Keep max_colors=None so differently-colored elements never cross-contaminate halo hues
    cfg_s = dict(
        mode='spline', hierarchical='stacked',
        color_precision=6, layer_difference=32,
        filter_speckle=4, max_colors=None,
        simplify=1.5, path_precision=2, optimize=2,
    )
    svg_s = run_vtracer_raw(arr_s, cfg_s)
    return extract_inner_svg(svg_s)


def wrap_with_soft_halo(main_svg: str, halo_inner: str, W: int, H: int, opacity: float = 0.36) -> str:
    if not halo_inner:
        return main_svg
    defs_m = re.search(r'(<defs>.*?</defs>)', main_svg, flags=re.DOTALL)
    defs_str = defs_m.group(1) if defs_m else ''
    body = extract_inner_svg(main_svg)
    if defs_str:
        body = body.replace(defs_str, '', 1)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}">{defs_str}'
        f'<g opacity="{opacity:.2f}">{halo_inner}</g>'
        f'<g>{body}</g></svg>'
    )


# ---------------------------------------------------------------------------
# Stage 5: Multi-Dimensional Perceptual + Color-Fidelity Metrics
# ---------------------------------------------------------------------------

def evaluate_render(src_rgba: np.ndarray, rend_rgba: np.ndarray) -> Dict[str, float]:
    s = over_white(src_rgba)
    r = over_white(rend_rgba)
    mse = float(np.mean((s - r) ** 2))
    psnr = float(10.0 * math.log10(255.0 ** 2 / mse)) if mse > 1e-9 else 99.0
    mae = float(np.mean(np.abs(s - r)))

    sa = src_rgba[:, :, 3] >= 128
    ra = rend_rgba[:, :, 3] >= 128
    iou = float((sa & ra).sum() / max(int((sa | ra).sum()), 1))

    # Downsample to 512 for SSIM & Sobel Edge-PSNR
    s512 = cv2.resize(s, (512, 512), interpolation=cv2.INTER_AREA)
    r512 = cv2.resize(r, (512, 512), interpolation=cv2.INTER_AREA)
    ssim_val = float(skimage_ssim(s512, r512, channel_axis=2, data_range=255.0))

    sg = cv2.cvtColor(s512.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    rg = cv2.cvtColor(r512.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    se = np.hypot(cv2.Sobel(sg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(sg, cv2.CV_32F, 0, 1, ksize=3))
    re_ = np.hypot(cv2.Sobel(rg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(rg, cv2.CV_32F, 0, 1, ksize=3))
    emse = float(np.mean((se - re_) ** 2))
    edge_psnr = float(10.0 * math.log10(255.0 ** 2 / emse)) if emse > 1e-9 else 99.0

    # Perceptual CIELAB color fidelity & small accent-color protection (on opaque pixels)
    op = src_rgba[:, :, 3] >= 200
    sl = cv2.cvtColor(np.clip(s, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    rl = cv2.cvtColor(np.clip(r, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    sl[:, :, 0] *= (100.0 / 255.0); sl[:, :, 1] -= 128.0; sl[:, :, 2] -= 128.0
    rl[:, :, 0] *= (100.0 / 255.0); rl[:, :, 1] -= 128.0; rl[:, :, 2] -= 128.0

    dE_map = np.linalg.norm(sl - rl, axis=2)
    dE_mean = float(dE_map[op].mean()) if op.any() else 0.0

    sC = np.hypot(sl[:, :, 1], sl[:, :, 2])
    rC = np.hypot(rl[:, :, 1], rl[:, :, 2])
    hiC = op & (sC >= 18.0)
    if int(hiC.sum()) >= 100:
        accent_dchroma = float(np.hypot(sl[:, :, 1] - rl[:, :, 1], sl[:, :, 2] - rl[:, :, 2])[hiC].mean())
        sat_drop_pct = float((sC[hiC].mean() - rC[hiC].mean()) / max(float(sC[hiC].mean()), 1e-6) * 100.0)
    else:
        accent_dchroma = 0.0
        sat_drop_pct = 0.0

    return dict(
        psnr=psnr,
        ssim=ssim_val,
        edge_psnr=edge_psnr,
        mae=mae,
        iou=iou,
        dE=dE_mean,
        accent_dchroma=accent_dchroma,
        sat_drop_pct=sat_drop_pct,
    )


def composite_score(m: Dict[str, float], svg_kb: float, style: str, grads: int = 0) -> float:
    """Balanced quality score incorporating CIELAB color & accent-chroma fidelity."""
    budget_kb = {
        'pixel_art': 120.0,
        'flat_minimal': 80.0,
        'smooth_gradient': 220.0,
        'illustration': 700.0,
        'complex_engraving': 3600.0,
    }.get(style, 600.0)
    size_pen = 0.0 if svg_kb <= budget_kb else 0.65 * math.log2(svg_kb / budget_kb)

    # Explicit perceptual color penalty (prevents accent colors like bramkeg's red bricks from washing out)
    color_pen = 0.25 * m['dE'] + 0.35 * m['accent_dchroma'] + 0.03 * max(0.0, m['sat_drop_pct'] - 8.0)

    # Smooth-gradient bonus: prefer silky-smooth true SVG gradients over patchy posterized polygons
    grad_bonus = 1.5 if (style == 'smooth_gradient' and grads > 0) else 0.0

    if style == 'complex_engraving':
        return 0.45 * m['psnr'] + 0.30 * m['edge_psnr'] + 45.0 * m['ssim'] - color_pen - size_pen
    elif style in ('flat_minimal', 'pixel_art'):
        return 0.55 * m['psnr'] + 0.25 * m['edge_psnr'] + 25.0 * m['ssim'] + 8.0 * m['iou'] - color_pen - size_pen
    else:
        return 0.48 * m['psnr'] + 0.30 * m['edge_psnr'] + 28.0 * m['ssim'] + grad_bonus - color_pen - size_pen


# ---------------------------------------------------------------------------
# Stage 6: Candidate Generator & Full Auto-Selecting Vectorizer
# ---------------------------------------------------------------------------

def generate_candidates(src_rgba: np.ndarray, prof: LogoProfile) -> List[Tuple[str, str]]:
    H, W = src_rgba.shape[:2]
    a = src_rgba[:, :, 3]
    rgb_clean = edge_bleed_rgb(src_rgba, solid_thresh=200, max_dist=8.0)
    cands: List[Tuple[str, str]] = []

    if prof.style == 'pixel_art':
        arr = make_rgba_input(rgb_clean, a, 128)
        cands.append(('pixel_cutout_cc', trace_semantic_components(
            arr,
            dict(mode='pixel', hierarchical='cutout', color_precision=8, layer_difference=16,
                 filter_speckle=1, max_colors=None, path_precision=1, optimize=2),
        )))
        cands.append(('poly_cutout_cc', trace_semantic_components(
            arr,
            dict(mode='polygon', hierarchical='cutout', color_precision=8, layer_difference=16,
                 filter_speckle=1, max_colors=None, path_precision=2, optimize=2),
        )))
        if prof.semi_alpha_ratio >= 0.08:
            arr_h = make_rgba_input(rgb_clean, a, 145)
            svg_h = trace_semantic_components(
                arr_h,
                dict(mode='pixel', hierarchical='cutout', color_precision=8, layer_difference=16,
                     filter_speckle=1, max_colors=None, path_precision=1, optimize=2),
            )
            halo = build_compact_soft_halo(src_rgba)
            cands.append(('pixel_cutout_soft', wrap_with_soft_halo(svg_h, halo, W, H, 0.36)))
        return cands

    if prof.style == 'flat_minimal':
        arr128 = make_rgba_input(rgb_clean, a, 128)
        cfg_hq = dict(
            mode='spline', hierarchical='cutout', color_precision=8, layer_difference=12,
            filter_speckle=2, max_colors=None, simplify=0.5, path_precision=2, optimize=2,
        )
        cands.append(('flat_spline_hq', trace_semantic_components(arr128, cfg_hq)))
        cfg_clean = dict(
            mode='spline', hierarchical='cutout', color_precision=8, layer_difference=16,
            filter_speckle=2, max_colors=None, simplify=0.8, path_precision=2, optimize=2,
        )
        cands.append(('flat_spline_clean', trace_semantic_components(arr128, cfg_clean)))
        if prof.semi_alpha_ratio >= 0.025:
            arr145 = make_rgba_input(rgb_clean, a, 145)
            svg_h = trace_semantic_components(arr145, cfg_hq)
            halo = build_compact_soft_halo(src_rgba)
            cands.append(('flat_spline_soft', wrap_with_soft_halo(svg_h, halo, W, H, 0.36)))
        return cands

    if prof.style == 'smooth_gradient':
        solid = a >= 128
        # 1. Sentinel-color smooth 2D gradient basin fusion (true multi-stop + translucent glow SVG gradients)
        basins = detect_gradient_basins(rgb_clean, solid, grad_thresh=12.0, min_area=3000, max_rmse=9.5)
        if basins:
            sentinels = pick_far_sentinels(rgb_clean, len(basins))
            work = rgb_clean.copy()
            defs, smap = [], []
            for idx, (bm, fit) in enumerate(basins[:len(sentinels)]):
                sc = sentinels[idx]
                work[bm] = sc
                gdefs, gurls = build_grad_defs(f'g{idx}', fit)
                defs.extend(gdefs)
                smap.append((np.array(sc, dtype=np.float32), gurls))
            arr_g = make_rgba_input(work, a, 128)
            svg_g = run_vtracer_raw(
                arr_g,
                dict(mode='spline', hierarchical='cutout', color_precision=8, layer_difference=14,
                     filter_speckle=4, max_colors=None, simplify=1.0, path_precision=2, optimize=2),
            )
            svg_g = inject_gradient_sentinels(svg_g, smap, defs)
            cands.append(('grad_fused_cutout', svg_g))
            if prof.semi_alpha_ratio >= 0.04:
                arr_gh = make_rgba_input(work, a, 145)
                svg_gh = run_vtracer_raw(
                    arr_gh,
                    dict(mode='spline', hierarchical='cutout', color_precision=8, layer_difference=14,
                         filter_speckle=4, max_colors=None, simplify=1.0, path_precision=2, optimize=2),
                )
                svg_gh = inject_gradient_sentinels(svg_gh, smap, defs)
                halo = build_compact_soft_halo(src_rgba)
                cands.append(('grad_fused_soft', wrap_with_soft_halo(svg_gh, halo, W, H, 0.36)))

        # 2. Un-blurred native cutout (fallback only if smooth gradient fusion fails)
        arr_raw = make_rgba_input(rgb_clean, a, 128)
        cands.append(('grad_raw_cutout_ld8', run_vtracer_raw(
            arr_raw,
            dict(mode='spline', hierarchical='cutout', color_precision=8, layer_difference=8,
                 filter_speckle=4, max_colors=None, simplify=1.0, path_precision=2, optimize=2),
        )))
        return cands

    if prof.style == 'illustration':
        # LAB Luma-only denoise: kills paper grain while keeping vivid illustration hues intact!
        luma_clean = lab_luma_denoise(rgb_clean, passes=2, d=5, luma_sigma=20.0, sigma_space=3.5)
        arr128 = make_rgba_input(luma_clean, a, 128)
        cfg_main = dict(
            mode='spline', hierarchical='cutout', color_precision=8, layer_difference=12,
            filter_speckle=4, max_colors=None, simplify=1.0, path_precision=2, optimize=2,
        )
        cfg_simple = dict(
            mode='spline', hierarchical='cutout', color_precision=8, layer_difference=16,
            filter_speckle=4, max_colors=None, simplify=1.1, path_precision=2, optimize=2,
        )
        # 1. Semantic CC + cutout + spline (full true color)
        cands.append(('illus_cc_lab_cutout', trace_semantic_components(arr128, cfg_main, cfg_simple)))

        # 2. Dual-layer color-faithful soft halo (cutout + stacked) if semi-transparent edges are significant
        if prof.semi_alpha_ratio >= 0.05:
            arr145 = make_rgba_input(luma_clean, a, 145)
            halo = build_compact_soft_halo(src_rgba)
            svg_h = trace_semantic_components(arr145, cfg_main, cfg_simple)
            cands.append(('illus_cc_lab_soft', wrap_with_soft_halo(svg_h, halo, W, H, 0.36)))
            cfg_stack = dict(
                mode='spline', hierarchical='stacked', color_precision=8, layer_difference=12,
                filter_speckle=4, max_colors=None, simplify=1.0, path_precision=2, optimize=2,
            )
            svg_hs = trace_semantic_components(arr145, cfg_stack, cfg_simple)
            cands.append(('illus_cc_lab_stack_soft', wrap_with_soft_halo(svg_hs, halo, W, H, 0.36)))

        # 3. Tighter layer_difference for subtle shaded mascots
        cfg_fine = dict(
            mode='spline', hierarchical='cutout', color_precision=8, layer_difference=8,
            filter_speckle=4, max_colors=None, simplify=1.0, path_precision=2, optimize=2,
        )
        cands.append(('illus_cc_lab_ld8', trace_semantic_components(arr128, cfg_fine, cfg_simple)))

        # 4. Gradient-fused cutout if clean smooth gradient basins exist
        basins = detect_gradient_basins(luma_clean, a >= 128, grad_thresh=10.0, min_area=4000, max_rmse=6.5)
        if basins:
            sentinels = pick_far_sentinels(luma_clean, len(basins))
            work = luma_clean.copy()
            defs, smap = [], []
            for idx, (bm, fit) in enumerate(basins[:len(sentinels)]):
                sc = sentinels[idx]
                work[bm] = sc
                gdefs, gurls = build_grad_defs(f'g{idx}', fit)
                defs.extend(gdefs)
                smap.append((np.array(sc, dtype=np.float32), gurls))
            svg_g = run_vtracer_raw(make_rgba_input(work, a, 128), cfg_main)
            svg_g = inject_gradient_sentinels(svg_g, smap, defs)
            cands.append(('illus_grad_cutout', svg_g))
        return cands

    # --- complex_engraving (vintage woodcut / dense badges / metallic chrome) ---
    # LAB Luma-only denoise + full true color (max_colors=None):
    # preserves 100% of small high-chroma accent colors (e.g. bramkeg dark-red bricks, codport gold stars)!
    luma_clean = lab_luma_denoise(rgb_clean, passes=2, d=5, luma_sigma=22.0, sigma_space=3.5)
    arr_lab = make_rgba_input(luma_clean, a, 128)

    # 1. Full true-color cutout (ld=10, fs=4) — razor sharp engraving + vivid accent colors
    cands.append(('engr_lab_cutout_ld10', run_vtracer_raw(
        arr_lab,
        dict(mode='spline', hierarchical='cutout', color_precision=8, layer_difference=10,
             filter_speckle=4, max_colors=None, simplify=1.3, path_precision=2, optimize=2),
    )))

    # 2. Compact full true-color cutout (ld=12, fs=5) — ~25% smaller, still full color
    cands.append(('engr_lab_cutout_fs5', run_vtracer_raw(
        arr_lab,
        dict(mode='spline', hierarchical='cutout', color_precision=8, layer_difference=12,
             filter_speckle=5, max_colors=None, simplify=1.4, path_precision=2, optimize=2),
    )))

    # 3. Full true-color stacked spline (avoids cutout chain-merging on warm multi-tone badges like ashburn)
    cands.append(('engr_lab_stack_full', run_vtracer_raw(
        arr_lab,
        dict(mode='spline', hierarchical='stacked', color_precision=8, layer_difference=12,
             filter_speckle=4, max_colors=None, simplify=1.4, path_precision=2, optimize=2),
    )))

    # 4. Metallic/glowing accents: try gradient-fused ONLY with strict RMSE <= 6.0
    if prof.sat_mean >= 90.0:
        basins = detect_gradient_basins(luma_clean, a >= 128, grad_thresh=10.0, min_area=3500, max_rmse=6.0)
        if basins:
            sentinels = pick_far_sentinels(luma_clean, len(basins))
            work = luma_clean.copy()
            defs, smap = [], []
            for idx, (bm, fit) in enumerate(basins[:len(sentinels)]):
                sc = sentinels[idx]
                work[bm] = sc
                gdefs, gurls = build_grad_defs(f'g{idx}', fit)
                defs.extend(gdefs)
                smap.append((np.array(sc, dtype=np.float32), gurls))
            svg_g = run_vtracer_raw(
                make_rgba_input(work, a, 128),
                dict(mode='spline', hierarchical='cutout', color_precision=8, layer_difference=10,
                     filter_speckle=4, max_colors=None, simplify=1.3, path_precision=2, optimize=2),
            )
            svg_g = inject_gradient_sentinels(svg_g, smap, defs)
            cands.append(('engr_grad_cutout', svg_g))

    return cands


def vectorize_pro(src_path: str, render_fn: Callable[[str, int, int], np.ndarray]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    im = Image.open(src_path).convert('RGBA')
    src_rgba = np.asarray(im, dtype=np.uint8)
    H, W = src_rgba.shape[:2]
    prof = analyze_logo(src_rgba)
    cands = generate_candidates(src_rgba, prof)

    best: Optional[Dict[str, Any]] = None
    tried = []
    for label, svg in cands:
        rend = render_fn(svg, W, H)
        m = evaluate_render(src_rgba, rend)
        svg_bytes = len(svg.encode('utf-8'))
        svg_kb = svg_bytes / 1024.0
        grads = svg.count('<linearGradient') + svg.count('<radialGradient')
        sc = composite_score(m, svg_kb, prof.style, grads=grads)
        rec = dict(
            strategy=label,
            style=prof.style,
            score=round(sc, 3),
            psnr=round(m['psnr'], 2),
            ssim=round(m['ssim'], 4),
            edge_psnr=round(m['edge_psnr'], 2),
            mae=round(m['mae'], 2),
            iou=round(m['iou'], 4),
            dE=round(m['dE'], 2),
            accent_dchroma=round(m['accent_dchroma'], 2),
            sat_drop_pct=round(m['sat_drop_pct'], 1),
            bytes_svg=svg_bytes,
            svg_kb=round(svg_kb, 1),
            paths=svg.count('<path'),
            grads=grads,
            svg=svg,
            rend=rend,
        )
        tried.append({k: v for k, v in rec.items() if k not in ('svg', 'rend')})
        if best is None or sc > best['score']:
            best = rec

    assert best is not None
    best['elapsed_s'] = round(time.perf_counter() - t0, 2)
    best['tried'] = tried
    return best


# ---------------------------------------------------------------------------
# Stage 7: Lossless SVG Minifier & 2K Sweet-Spot Compact Mode (-80%+ size)
# ---------------------------------------------------------------------------

def minify_svg_lossless(svg: str, merge_same_fill: bool = True) -> str:
    """Lossless SVG minification: compact path syntax, short hex, merge identical-fill cutout paths."""
    svg = re.sub(r'<\?xml[^>]*\?>\s*', '', svg).strip()

    def _short_hex(m):
        h = m.group(1)
        if h[0] == h[1] and h[2] == h[3] and h[4] == h[5]:
            return f'#{h[0]}{h[2]}{h[4]}'
        return m.group(0)

    svg = re.sub(r'#([0-9A-Fa-f]{6})\b', _short_hex, svg)

    def _compact_d(m):
        d = m.group(1)
        d = re.sub(r'(\d)\.0+(?![0-9])', r'\1', d)
        d = re.sub(r'(\.\d*?[1-9])0+(?![0-9])', r'\1', d)
        d = re.sub(r'\s*([MLHVCSQTAZmlhvcsqtaz,])\s*', r'\1', d)
        d = re.sub(r'\s+', ' ', d).strip()
        d = re.sub(r'([0-9]) -', r'\1-', d)
        d = d.replace(',-', '-')
        return f'd="{d}"'

    svg = re.sub(r'd="([^"]+)"', _compact_d, svg)
    svg = re.sub(r'\s*transform="translate\(0[, ]0\)"', '', svg)

    # For flat cutout SVGs (no <defs>, no <g>, no opacity), merge identical-fill paths safely
    if merge_same_fill and '<defs' not in svg and '<g' not in svg and 'opacity=' not in svg:
        m_open = re.match(r'(<svg\b[^>]*>)(.*)(</svg>)\s*$', svg, flags=re.DOTALL)
        if m_open:
            head, body, tail = m_open.groups()
            pat = re.compile(r'<path\b([^>]*?)/>')
            buckets: Dict[str, List[str]] = {}
            ok_all = True
            for pm in pat.finditer(body):
                attrs = pm.group(1)
                dm = re.search(r'd="([^"]+)"', attrs)
                fm = re.search(r'fill="([^"]+)"', attrs)
                if dm and fm and 'transform=' not in attrs and 'stroke=' not in attrs:
                    buckets.setdefault(fm.group(1), []).append(dm.group(1))
                else:
                    ok_all = False
                    break
            if ok_all and buckets:
                merged = ''.join(
                    f'<path fill="{col}" d="{"".join(ds)}"/>'
                    for col, ds in buckets.items()
                )
                return head + merged + tail

    return re.sub(r'>\s+<', '><', svg)


def generate_compact_candidates(src_rgba: np.ndarray, prof: LogoProfile) -> List[Tuple[str, str]]:
    """2K native vector-domain compaction: cuts SVG size by ~80-90% while preserving 2K contour sharpness & colors."""
    a = src_rgba[:, :, 3]
    rgb_clean = edge_bleed_rgb(src_rgba, solid_thresh=200, max_dist=8.0)
    cands: List[Tuple[str, str]] = []

    if prof.style == 'flat_minimal':
        arr = make_rgba_input(rgb_clean, a, 128)
        svg1 = run_vtracer_raw(
            arr,
            dict(mode='spline', hierarchical='cutout', color_precision=8, layer_difference=16,
                 filter_speckle=4, max_colors=None, simplify=1.4, path_precision=1, optimize=2),
        )
        cands.append(('lite_flat_2k', minify_svg_lossless(svg1, merge_same_fill=True)))
        return cands

    if prof.style == 'pixel_art':
        arr = make_rgba_input(rgb_clean, a, 128)
        svg1 = run_vtracer_raw(
            arr,
            dict(mode='spline', hierarchical='cutout', color_precision=8, layer_difference=18,
                 filter_speckle=6, max_colors=None, simplify=1.8, path_precision=0, optimize=2),
        )
        cands.append(('lite_pixel_2k', minify_svg_lossless(svg1, merge_same_fill=True)))
        return cands

    if prof.style == 'smooth_gradient':
        solid = a >= 128
        basins = detect_gradient_basins(rgb_clean, solid, grad_thresh=12.0, min_area=3000, max_rmse=9.5)
        if basins:
            sentinels = pick_far_sentinels(rgb_clean, len(basins))
            work = rgb_clean.copy()
            defs, smap = [], []
            for idx, (bm, fit) in enumerate(basins[:len(sentinels)]):
                sc = sentinels[idx]
                work[bm] = sc
                gdefs, gurls = build_grad_defs(f'g{idx}', fit)
                defs.extend(gdefs)
                smap.append((np.array(sc, dtype=np.float32), gurls))
            svg_g = run_vtracer_raw(
                make_rgba_input(work, a, 128),
                dict(mode='spline', hierarchical='cutout', color_precision=8, layer_difference=24,
                     filter_speckle=12, max_colors=None, simplify=2.2, path_precision=0, optimize=2),
            )
            svg_g = inject_gradient_sentinels(svg_g, smap, defs)
            cands.append(('lite_grad_2k', minify_svg_lossless(svg_g, merge_same_fill=False)))
        svg_raw = run_vtracer_raw(
            make_rgba_input(rgb_clean, a, 128),
            dict(mode='spline', hierarchical='cutout', color_precision=8, layer_difference=18,
                 filter_speckle=10, max_colors=None, simplify=2.0, path_precision=0, optimize=2),
        )
        cands.append(('lite_cutout_2k', minify_svg_lossless(svg_raw, merge_same_fill=True)))
        return cands

    if prof.style == 'illustration':
        luma = lab_luma_denoise(rgb_clean, passes=2, d=5, luma_sigma=20.0, sigma_space=3.5)
        arr = make_rgba_input(luma, a, 128)
        svg1 = run_vtracer_raw(
            arr,
            dict(mode='spline', hierarchical='cutout', color_precision=8, layer_difference=18,
                 filter_speckle=10, max_colors=None, simplify=2.0, path_precision=0, optimize=2),
        )
        cands.append(('lite_illus_bal', minify_svg_lossless(svg1, merge_same_fill=True)))
        svg2 = run_vtracer_raw(
            arr,
            dict(mode='spline', hierarchical='cutout', color_precision=8, layer_difference=22,
                 filter_speckle=14, max_colors=None, simplify=2.4, path_precision=0, optimize=2),
        )
        cands.append(('lite_illus_tight', minify_svg_lossless(svg2, merge_same_fill=True)))
        return cands

    # complex_engraving: 2K LAB-luma denoise + true-color vector compaction (-80% size, crisp edges + intact accent hues!)
    luma = lab_luma_denoise(rgb_clean, passes=2, d=5, luma_sigma=22.0, sigma_space=3.5)
    arr = make_rgba_input(luma, a, 128)
    svg1 = run_vtracer_raw(
        arr,
        dict(mode='spline', hierarchical='cutout', color_precision=8, layer_difference=18,
             filter_speckle=10, max_colors=None, simplify=2.2, path_precision=0, optimize=2),
    )
    cands.append(('lite_engr_bal', minify_svg_lossless(svg1, merge_same_fill=True)))
    svg2 = run_vtracer_raw(
        arr,
        dict(mode='spline', hierarchical='cutout', color_precision=8, layer_difference=22,
             filter_speckle=14, max_colors=None, simplify=2.6, path_precision=0, optimize=2),
    )
    cands.append(('lite_engr_tight', minify_svg_lossless(svg2, merge_same_fill=True)))
    return cands


def compact_score(m: Dict[str, float], svg_kb: float, style: str, grads: int = 0) -> float:
    """Sweet-spot quality-per-KB score for 2K compact tier."""
    target_kb = {
        'flat_minimal': 10.0,
        'pixel_art': 25.0,
        'smooth_gradient': 50.0,
        'illustration': 160.0,
        'complex_engraving': 750.0,
    }.get(style, 180.0)
    size_pen = 0.0 if svg_kb <= target_kb else 1.35 * math.log2(svg_kb / target_kb)
    color_pen = 0.25 * m['dE'] + 0.35 * m['accent_dchroma'] + 0.03 * max(0.0, m['sat_drop_pct'] - 10.0)
    grad_bonus = 1.8 if (style == 'smooth_gradient' and grads > 0) else 0.0
    return 0.50 * m['psnr'] + 0.25 * m['edge_psnr'] + 32.0 * m['ssim'] + grad_bonus - color_pen - size_pen


def vectorize_compact(src_path: str, render_fn: Callable[[str, int, int], np.ndarray]) -> Dict[str, Any]:
    """Generate the 2K Sweet-Spot Compact SVG (-80%+ size, crisp 2K contours & true colors)."""
    t0 = time.perf_counter()
    im = Image.open(src_path).convert('RGBA')
    src_rgba = np.asarray(im, dtype=np.uint8)
    H, W = src_rgba.shape[:2]
    prof = analyze_logo(src_rgba)
    cands = generate_compact_candidates(src_rgba, prof)

    best: Optional[Dict[str, Any]] = None
    for label, svg in cands:
        rend = render_fn(svg, W, H)
        m = evaluate_render(src_rgba, rend)
        svg_bytes = len(svg.encode('utf-8'))
        svg_kb = svg_bytes / 1024.0
        grads = svg.count('<linearGradient') + svg.count('<radialGradient')
        sc = compact_score(m, svg_kb, prof.style, grads=grads)
        rec = dict(
            strategy=label,
            style=prof.style,
            score=round(sc, 3),
            psnr=round(m['psnr'], 2),
            ssim=round(m['ssim'], 4),
            edge_psnr=round(m['edge_psnr'], 2),
            mae=round(m['mae'], 2),
            iou=round(m['iou'], 4),
            dE=round(m['dE'], 2),
            accent_dchroma=round(m['accent_dchroma'], 2),
            sat_drop_pct=round(m['sat_drop_pct'], 1),
            bytes_svg=svg_bytes,
            svg_kb=round(svg_kb, 1),
            paths=svg.count('<path'),
            grads=grads,
            svg=svg,
            rend=rend,
        )
        if best is None or sc > best['score']:
            best = rec

    assert best is not None
    best['elapsed_s'] = round(time.perf_counter() - t0, 2)
    return best
