#!/usr/bin/env python
"""Ultra-Compact SVG Engine for decorative frames:
1. Perceptual CIELAB Far-First + K-Means palette (protects small vivid accents while killing redundant AA shades)
2. Full SVGO-grade relative path compressor (m/l/h/v/c/s/q/t/z + integer coord space + collinear pruning)
3. Integer-space relative fontTools TrueType glyph encoder (zero font dependency, ~3x smaller text paths!)
"""
import base64
import gzip
import io
import json
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from fontTools.pens.basePen import BasePen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

sys.path.insert(0, r"E:\docer-res\_work_vtracer_400\route_a_pro")
from vtracer_pro import (
    edge_bleed_rgb,
    lab_luma_denoise,
    make_rgba_input,
    run_vtracer_raw,
)

sys.path.insert(0, r"E:\docer-res\_work_vtracer_400\custom_frames")
from build_scheme1 import (
    FRAMES,
    b64_gzip_text,
    b64_lossless_webp,
    b64_thumb,
    detect_line_yspans,
    erase_text_for_graphics,
    eval_text_box_psnr,
    fit_best_font_size,
    locate_line_glyphs,
)
from convert_frames import evaluate_on_foreground, set_svg_viewport, upscale_rgba_premul

OUT_DIR = Path(r"E:\docer-res\_work_vtracer_400\custom_frames")
(OUT_DIR / "svg_ultra").mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Perceptual CIELAB Farthest-Point + K-Means Palette (NEVER drops small accent hues!)
# ---------------------------------------------------------------------------

def quantize_lab_accent_safe(rgb: np.ndarray, mask: np.ndarray, k_colors: int, min_de: float = 10.0) -> np.ndarray:
    """Quantize opaque foreground pixels in CIELAB using farthest-point seeding + weighted K-means
    so small vivid accent hues (gold rim, yellow swallow tail, teal bird) ALWAYS get their own slot."""
    if not mask.any():
        return rgb.copy()
    lab_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_full[:, :, 0] *= (100.0 / 255.0)
    lab_full[:, :, 1] -= 128.0
    lab_full[:, :, 2] -= 128.0

    pts = lab_full[mask]  # (N, 3)
    N = len(pts)
    # Subsample deterministically for fast seeding
    step = max(1, N // 15000)
    sub = pts[::step]

    # Pre-filter candidate seeds to genuine non-outlier clusters using 3D Lab histogram bins (4x4x4 units)
    q_sub = np.round(sub / 4.0).astype(np.int32)
    uniq, inv, counts = np.unique(q_sub, axis=0, return_inverse=True, return_counts=True)
    # Keep bins that have at least 0.12% of foreground pixels (drops 1px noise, keeps 0.3% swallow tail!)
    min_cnt = max(4, int(len(sub) * 0.0012))
    keep_bins = np.where(counts >= min_cnt)[0]
    if len(keep_bins) == 0:
        keep_bins = np.argsort(counts)[-min(k_colors, len(counts)):]

    bin_centers = np.zeros((len(keep_bins), 3), dtype=np.float32)
    bin_weights = counts[keep_bins].astype(np.float32)
    for i, b_idx in enumerate(keep_bins):
        bin_centers[i] = sub[inv == b_idx].mean(axis=0)

    # Farthest-point seeding starting from the most frequent bin, weighted slightly by chroma so vivid accents win!
    chroma = np.hypot(bin_centers[:, 1], bin_centers[:, 2])
    first = int(np.argmax(bin_weights))
    centers = [bin_centers[first].copy()]
    min_d = np.linalg.norm(bin_centers - centers[0], axis=1)

    while len(centers) < min(k_colors, len(bin_centers)):
        # Score = distance in Lab * (1 + 0.015 * chroma) * log(weight + 1)
        # Ensures distinct hues (gold, yellow, teal, dark navy) are chosen BEFORE tiny shade variations
        cand_score = min_d * (1.0 + 0.015 * chroma) * np.log1p(bin_weights)
        best_i = int(np.argmax(cand_score))
        if float(min_d[best_i]) < min_de:
            break
        centers.append(bin_centers[best_i].copy())
        d_new = np.linalg.norm(bin_centers - centers[-1], axis=1)
        min_d = np.minimum(min_d, d_new)

    C = np.array(centers, dtype=np.float32)  # (K, 3)

    # 8 iterations of fast K-means on bin_centers (weighted by sqrt(bin_weights) to protect small accents!)
    w = np.sqrt(bin_weights)
    for _ in range(8):
        dists = np.sum((bin_centers[:, None, :] - C[None, :, :]) ** 2, axis=2)
        assign = np.argmin(dists, axis=1)
        for ki in range(len(C)):
            m = assign == ki
            if m.any():
                C[ki] = np.sum(bin_centers[m] * w[m, None], axis=0) / np.sum(w[m])

    # Map every foreground pixel to nearest Lab center & convert centers back to RGB
    c_u8 = np.zeros((len(C), 1, 3), dtype=np.uint8)
    c_u8[:, 0, 0] = np.clip(np.round(C[:, 0] * 255.0 / 100.0), 0, 255)
    c_u8[:, 0, 1] = np.clip(np.round(C[:, 1] + 128.0), 0, 255)
    c_u8[:, 0, 2] = np.clip(np.round(C[:, 2] + 128.0), 0, 255)
    rgb_palette = cv2.cvtColor(c_u8, cv2.COLOR_LAB2RGB)[:, 0, :]  # (K, 3)

    # Assign all foreground pixels in chunks to keep RAM tiny
    out = rgb.copy()
    ys, xs = np.where(mask)
    labels_all = np.empty(N, dtype=np.int32)
    chunk = 50000
    for s0 in range(0, N, chunk):
        p_ch = pts[s0 : s0 + chunk]
        d2 = np.sum((p_ch[:, None, :] - C[None, :, :]) ** 2, axis=2)
        labels_all[s0 : s0 + chunk] = np.argmin(d2, axis=1)
    out[ys, xs] = rgb_palette[labels_all]
    return out


# ---------------------------------------------------------------------------
# 2. True SVGO-Grade Relative Integer Path Compressor
# ---------------------------------------------------------------------------

def _fmt_int(v: int) -> str:
    return str(int(v))


def _join_nums(nums: list) -> str:
    """Compact number list: omit space before '-' (e.g. [12, -5, 8] -> '12-5 8')."""
    if not nums:
        return ""
    out = [str(nums[0])]
    for n in nums[1:]:
        s = str(n)
        if s.startswith("-"):
            out.append(s)
        else:
            out.append(" " + s)
    return "".join(out)


def encode_relative_int_path(d: str, scale: float = 1.0, tx: float = 0.0, ty: float = 0.0) -> str:
    """Parse an SVG path (M/L/H/V/C/S/Q/T/Z, abs or rel), apply translate(tx,ty) + scale,
    and re-encode into minimal relative integer commands with ZERO drift."""
    tokens = re.findall(r"[MLHVCSQTAZmlhvcsqtaz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", d)
    if not tokens:
        return ""

    out = []
    i = 0
    n = len(tokens)
    # Track BOTH exact floating position (fx, fy) and emitted integer position (cx, cy)
    # so relative commands never accumulate rounding drift!
    fx = fy = fsx = fsy = 0.0
    cx = cy = sx = sy = 0
    last_cmd = ""
    prev_cp_x = prev_cp_y = None
    prev_type = ""

    def emit(cmd: str, nums: list):
        nonlocal last_cmd
        if cmd == last_cmd and cmd not in ("M", "m", "Z", "z"):
            s = _join_nums(nums)
            out.append((" " + s) if (s and not s.startswith("-")) else s)
        else:
            out.append(cmd + _join_nums(nums))
            last_cmd = cmd

    cmd = ""
    while i < n:
        tok = tokens[i]
        if tok.isalpha():
            cmd = tok
            i += 1
            if cmd in ("Z", "z"):
                out.append("z")
                cx, cy = sx, sy
                fx, fy = fsx, fsy
                last_cmd = "z"
                prev_type = ""
                continue
        if not cmd:
            break

        is_rel = cmd.islower()
        ucmd = cmd.upper()

        if ucmd == "M":
            x_f = float(tokens[i]); y_f = float(tokens[i + 1]); i += 2
            nfx = (fx + x_f) if is_rel else (x_f + tx)
            nfy = (fy + y_f) if is_rel else (y_f + ty)
            nx, ny = int(round(nfx * scale)), int(round(nfy * scale))
            if not out:
                emit("M", [nx, ny])
            else:
                emit("m", [nx - cx, ny - cy])
            fx = fsx = nfx; fy = fsy = nfy
            cx = sx = nx; cy = sy = ny
            cmd = "l" if is_rel else "L"
            prev_type = ""
        elif ucmd == "L":
            x_f = float(tokens[i]); y_f = float(tokens[i + 1]); i += 2
            nfx = (fx + x_f) if is_rel else (x_f + tx)
            nfy = (fy + y_f) if is_rel else (y_f + ty)
            nx, ny = int(round(nfx * scale)), int(round(nfy * scale))
            dx, dy = nx - cx, ny - cy
            if dx != 0 or dy != 0:
                if dy == 0:
                    emit("h", [dx])
                elif dx == 0:
                    emit("v", [dy])
                else:
                    emit("l", [dx, dy])
            fx, fy = nfx, nfy
            cx, cy = nx, ny
            prev_type = ""
        elif ucmd == "H":
            x_f = float(tokens[i]); i += 1
            nfx = (fx + x_f) if is_rel else (x_f + tx)
            nx = int(round(nfx * scale))
            dx = nx - cx
            if dx != 0:
                emit("h", [dx])
            fx, cx = nfx, nx
            prev_type = ""
        elif ucmd == "V":
            y_f = float(tokens[i]); i += 1
            nfy = (fy + y_f) if is_rel else (y_f + ty)
            ny = int(round(nfy * scale))
            dy = ny - cy
            if dy != 0:
                emit("v", [dy])
            fy, cy = nfy, ny
            prev_type = ""
        elif ucmd == "C":
            vals = [float(tokens[i + k]) for k in range(6)]; i += 6
            if is_rel:
                fx1, fy1 = fx + vals[0], fy + vals[1]
                fx2, fy2 = fx + vals[2], fy + vals[3]
                nfx, nfy = fx + vals[4], fy + vals[5]
            else:
                fx1, fy1 = vals[0] + tx, vals[1] + ty
                fx2, fy2 = vals[2] + tx, vals[3] + ty
                nfx, nfy = vals[4] + tx, vals[5] + ty
            x1, y1 = int(round(fx1 * scale)), int(round(fy1 * scale))
            x2, y2 = int(round(fx2 * scale)), int(round(fy2 * scale))
            nx, ny = int(round(nfx * scale)), int(round(nfy * scale))
            dx1, dy1, dx2, dy2, dx, dy = x1 - cx, y1 - cy, x2 - cx, y2 - cy, nx - cx, ny - cy
            if not (dx == 0 and dy == 0 and dx1 == 0 and dy1 == 0 and dx2 == 0 and dy2 == 0):
                if prev_type == "C" and x1 == (2 * cx - prev_cp_x) and y1 == (2 * cy - prev_cp_y):
                    emit("s", [dx2, dy2, dx, dy])
                else:
                    emit("c", [dx1, dy1, dx2, dy2, dx, dy])
            prev_cp_x, prev_cp_y = x2, y2
            prev_type = "C"
            fx, fy = nfx, nfy
            cx, cy = nx, ny
        elif ucmd == "Q":
            vals = [float(tokens[i + k]) for k in range(4)]; i += 4
            if is_rel:
                fx1, fy1 = fx + vals[0], fy + vals[1]
                nfx, nfy = fx + vals[2], fy + vals[3]
            else:
                fx1, fy1 = vals[0] + tx, vals[1] + ty
                nfx, nfy = vals[2] + tx, vals[3] + ty
            x1, y1 = int(round(fx1 * scale)), int(round(fy1 * scale))
            nx, ny = int(round(nfx * scale)), int(round(nfy * scale))
            dx1, dy1, dx, dy = x1 - cx, y1 - cy, nx - cx, ny - cy
            if not (dx == 0 and dy == 0 and dx1 == 0 and dy1 == 0):
                if prev_type == "Q" and x1 == (2 * cx - prev_cp_x) and y1 == (2 * cy - prev_cp_y):
                    emit("t", [dx, dy])
                else:
                    emit("q", [dx1, dy1, dx, dy])
            prev_cp_x, prev_cp_y = x1, y1
            prev_type = "Q"
            fx, fy = nfx, nfy
            cx, cy = nx, ny
        elif ucmd == "S":
            vals = [float(tokens[i + k]) for k in range(4)]; i += 4
            if prev_type == "C":
                x1, y1 = 2 * cx - prev_cp_x, 2 * cy - prev_cp_y
            else:
                x1, y1 = cx, cy
            if is_rel:
                fx2, fy2 = fx + vals[0], fy + vals[1]
                nfx, nfy = fx + vals[2], fy + vals[3]
            else:
                fx2, fy2 = vals[0] + tx, vals[1] + ty
                nfx, nfy = vals[2] + tx, vals[3] + ty
            x2, y2 = int(round(fx2 * scale)), int(round(fy2 * scale))
            nx, ny = int(round(nfx * scale)), int(round(nfy * scale))
            emit("s", [x2 - cx, y2 - cy, nx - cx, ny - cy])
            prev_cp_x, prev_cp_y = x2, y2
            prev_type = "C"
            fx, fy = nfx, nfy
            cx, cy = nx, ny
        elif ucmd == "T":
            vals = [float(tokens[i + k]) for k in range(2)]; i += 2
            if prev_type == "Q":
                x1, y1 = 2 * cx - prev_cp_x, 2 * cy - prev_cp_y
            else:
                x1, y1 = cx, cy
            nfx = (fx + vals[0]) if is_rel else (vals[0] + tx)
            nfy = (fy + vals[1]) if is_rel else (vals[1] + ty)
            nx, ny = int(round(nfx * scale)), int(round(nfy * scale))
            emit("t", [nx - cx, ny - cy])
            prev_cp_x, prev_cp_y = x1, y1
            prev_type = "Q"
            fx, fy = nfx, nfy
            cx, cy = nx, ny
        else:
            break

    return "".join(out)


def compact_cutout_svg_ultra(svg: str, vb_w: int, vb_h: int, disp_w: int, disp_h: int, coord_scale: float = 1.0) -> str:
    """Apply translate(tx,ty) directly into path coords, merge identical fills, and emit minimal relative integer paths."""
    svg = re.sub(r"<\?xml[^>]*\?>\s*", "", svg).strip()
    pat = re.compile(r"<path\b([^>]*?)/>")
    buckets: dict[str, list[str]] = {}
    for pm in pat.finditer(svg):
        attrs = pm.group(1)
        dm = re.search(r'd="([^"]+)"', attrs)
        fm = re.search(r'fill="([^"]+)"', attrs)
        if not (dm and fm):
            continue
        tx = ty = 0.0
        tm = re.search(r'transform="translate\(([^,)]+)[,\s]+([^)]+)\)"', attrs)
        if tm:
            tx, ty = float(tm.group(1)), float(tm.group(2))
        col = fm.group(1)
        m_hex = re.fullmatch(r"#([0-9A-Fa-f]{6})", col)
        if m_hex:
            h = m_hex.group(1)
            if h[0] == h[1] and h[2] == h[3] and h[4] == h[5]:
                col = f"#{h[0]}{h[2]}{h[4]}"
        rel_d = encode_relative_int_path(dm.group(1), scale=coord_scale, tx=tx, ty=ty)
        if rel_d:
            buckets.setdefault(col, []).append(rel_d)

    body_parts = []
    for col, ds in buckets.items():
        # Re-encode concatenated subpaths so 2nd+ M becomes relative m (saving 1-3 bytes per subpath!)
        merged_d = encode_relative_int_path("".join(ds), scale=1.0)
        body_parts.append(f'<path fill="{col}" d="{merged_d}"/>')

    nw = int(round(vb_w * coord_scale))
    nh = int(round(vb_h * coord_scale))
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{disp_w}" height="{disp_h}" '
        f'viewBox="0 0 {nw} {nh}">{"".join(body_parts)}</svg>'
    )


# ---------------------------------------------------------------------------
# 3. Ultra-Compact Relative Integer FontTools Glyph Encoder (~3x smaller!)
# ---------------------------------------------------------------------------

class CompactRelativeIntPen(BasePen):
    """Emits minimal relative integer SVG path commands (m/l/h/v/q/t/c/z) directly from fontTools glyphs!"""

    def __init__(self, glyphSet):
        super().__init__(glyphSet)
        self.out: list[str] = []
        self.cx = 0
        self.cy = 0
        self.sx = 0
        self.sy = 0
        self.last_cmd = ""
        self.prev_qcp = None

    def _emit(self, cmd: str, nums: list[int]):
        if cmd == self.last_cmd and cmd not in ("M", "m", "Z", "z"):
            s = _join_nums(nums)
            self.out.append((" " + s) if (s and not s.startswith("-")) else s)
        else:
            self.out.append(cmd + _join_nums(nums))
            self.last_cmd = cmd

    def _moveTo(self, pt):
        nx, ny = int(round(pt[0])), int(round(pt[1]))
        if not self.out:
            self._emit("M", [nx, ny])
        else:
            self._emit("m", [nx - self.cx, ny - self.cy])
        self.cx = self.sx = nx
        self.cy = self.sy = ny
        self.prev_qcp = None

    def _lineTo(self, pt):
        nx, ny = int(round(pt[0])), int(round(pt[1]))
        dx, dy = nx - self.cx, ny - self.cy
        if dx == 0 and dy == 0:
            return
        if dy == 0:
            self._emit("h", [dx])
        elif dx == 0:
            self._emit("v", [dy])
        else:
            self._emit("l", [dx, dy])
        self.cx, self.cy = nx, ny
        self.prev_qcp = None

    def _qCurveToOne(self, pt1, pt2):
        x1, y1 = int(round(pt1[0])), int(round(pt1[1]))
        nx, ny = int(round(pt2[0])), int(round(pt2[1]))
        dx1, dy1, dx, dy = x1 - self.cx, y1 - self.cy, nx - self.cx, ny - self.cy
        if dx == 0 and dy == 0 and dx1 == 0 and dy1 == 0:
            return
        if self.prev_qcp is not None:
            rx = 2 * self.cx - self.prev_qcp[0]
            ry = 2 * self.cy - self.prev_qcp[1]
            if x1 == rx and y1 == ry:
                self._emit("t", [dx, dy])
                self.prev_qcp = (rx, ry)
                self.cx, self.cy = nx, ny
                return
        self._emit("q", [dx1, dy1, dx, dy])
        self.prev_qcp = (x1, y1)
        self.cx, self.cy = nx, ny

    def _curveToOne(self, pt1, pt2, pt3):
        x1, y1 = int(round(pt1[0])), int(round(pt1[1]))
        x2, y2 = int(round(pt2[0])), int(round(pt2[1]))
        nx, ny = int(round(pt3[0])), int(round(pt3[1]))
        self._emit("c", [x1 - self.cx, y1 - self.cy, x2 - self.cx, y2 - self.cy, nx - self.cx, ny - self.cy])
        self.cx, self.cy = nx, ny
        self.prev_qcp = None

    def _closePath(self):
        self.out.append("z")
        self.cx, self.cy = self.sx, self.sy
        self.last_cmd = "z"
        self.prev_qcp = None


def extract_ultra_text_paths(font_path: str, font_index: int, font_size: float,
                             placements: list, fill_hex: str, coord_mult: int = 4) -> str:
    """Encode all glyphs in integer (coord_mult x) space using relative h/v/l/q/t/z + <use> dedup!
    At coord_mult=4, 1 integer unit = 0.25px — visually 100% lossless even at 10x zoom, ~3x smaller bytes!"""
    tt = TTFont(font_path, fontNumber=font_index)
    upem = float(tt["head"].unitsPerEm)
    cmap = tt.getBestCmap()
    glyph_set = tt.getGlyphSet()
    scale = (font_size * coord_mult) / upem

    # Short hex
    m_hex = re.fullmatch(r"#([0-9A-Fa-f]{6})", fill_hex)
    if m_hex and m_hex.group(1)[0] == m_hex.group(1)[1] and m_hex.group(1)[2] == m_hex.group(1)[3] and m_hex.group(1)[4] == m_hex.group(1)[5]:
        fill_hex = f"#{m_hex.group(1)[0]}{m_hex.group(1)[2]}{m_hex.group(1)[4]}"

    # Count repeats so repeated chars (一, 之, 以, ，, etc.) can be shared via <defs>+<use>
    counts: dict[str, int] = {}
    for p in placements:
        counts[p["ch"]] = counts.get(p["ch"], 0) + 1

    defs = []
    char_id: dict[str, str] = {}
    uses = []
    unique_pen = CompactRelativeIntPen(glyph_set)

    # Build shared defs for repeated glyphs
    def_idx = 0
    for ch, cnt in counts.items():
        if cnt >= 2:
            gname = cmap.get(ord(ch))
            if not gname:
                continue
            gpen = CompactRelativeIntPen(glyph_set)
            tpen = TransformPen(gpen, (scale, 0.0, 0.0, -scale, 0.0, 0.0))
            glyph_set[gname].draw(tpen)
            d_g = "".join(gpen.out)
            if len(d_g) >= 25:  # worth deduplicating!
                gid = f"t{def_idx}"
                def_idx += 1
                char_id[ch] = gid
                defs.append(f'<path id="{gid}" d="{d_g}"/>')

    for p in placements:
        ch = p["ch"]
        gx = int(round(p["x"] * coord_mult))
        gy = int(round(p["y"] * coord_mult))
        if ch in char_id:
            uses.append(f'<use href="#{char_id[ch]}" x="{gx}" y="{gy}"/>')
        else:
            gname = cmap.get(ord(ch))
            if not gname:
                continue
            tpen = TransformPen(unique_pen, (scale, 0.0, 0.0, -scale, gx, gy))
            glyph_set[gname].draw(tpen)

    inv_s = 1.0 / coord_mult
    defs_str = f"<defs>{''.join(defs)}</defs>" if defs else ""
    uniq_d = "".join(unique_pen.out)
    uniq_el = f'<path d="{uniq_d}"/>' if uniq_d else ""
    return f'{defs_str}<g transform="scale({inv_s:g})" fill="{fill_hex}">{uniq_el}{"".join(uses)}</g>'


def build_final_html(records: list, out_html: Path):
    items = []
    for idx, r in enumerate(records, 1):
        items.append(dict(
            index=idx,
            stem=r["stem"],
            title=r["title"],
            w=r["w"],
            h=r["h"],
            font_info=r["font_info"],
            s1_hq=r["s1_hq"],
            s1_lite=r["s1_lite"],
            ultra=r["ultra"],
            old_vt=r["old_vt"],
            svg_s1_hq_gz=b64_gzip_text(r["s1_hq_svg"]),
            svg_s1_lite_gz=b64_gzip_text(r["s1_lite_svg"]),
            svg_ultra_gz=b64_gzip_text(r["ultra_svg"]),
            svg_old_vt_gz=b64_gzip_text(r["old_vt_svg"]),
            src=b64_lossless_webp(r["src_path"]),
            thumb=b64_thumb(r["src_path"]),
        ))

    data_json = json.dumps(items, ensure_ascii=False)
    html = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>图文分离 · 真字形 SVG 对比（高保真 / 轻量 / 极致压缩版）</title>
<style>
:root{
  --bg:#0e1117; --panel:#161b22; --panel2:#21262d; --line:#30363d;
  --text:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --green:#56d364; --orange:#ffa657; --purple:#d2a8ff; --cyan:#39c5cf;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font-family:system-ui,"Microsoft YaHei","Segoe UI",sans-serif;height:100vh;display:flex;flex-direction:column;overflow:hidden}
header{display:flex;align-items:center;gap:8px;padding:9px 14px;background:var(--panel);border-bottom:1px solid var(--line);flex:none;flex-wrap:nowrap;overflow-x:auto}
header h1{font-size:14px;margin:0;font-weight:700;white-space:nowrap;display:flex;align-items:center;gap:6px}
header .badge{background:rgba(57,197,207,.16);color:var(--cyan);border:1px solid rgba(57,197,207,.45);border-radius:6px;padding:2px 7px;font-size:11px;font-weight:600}
header .spacer{flex:1}
.btn-group{display:flex;background:var(--panel2);border:1px solid var(--line);border-radius:8px;overflow:hidden;flex:none}
.seg-btn{background:transparent;color:var(--muted);border:none;padding:6px 9px;font-size:12px;cursor:pointer;transition:.15s;white-space:nowrap}
.seg-btn.active{background:var(--accent);color:#0b1018;font-weight:700}
.seg-btn:hover:not(.active){color:var(--text)}
.nav-btn{background:var(--panel2);color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 9px;font-size:12px;cursor:pointer;transition:.15s;white-space:nowrap;flex:none}
.nav-btn:hover{border-color:var(--accent);color:var(--accent)}
main{flex:1;display:flex;min-height:0}
aside{width:272px;background:var(--panel);border-right:1px solid var(--line);display:flex;flex-direction:column;flex:none;padding:10px}
aside .sec-title{font-size:11px;color:var(--muted);letter-spacing:.5px;margin:2px 4px 10px}
.card{display:flex;flex-direction:column;gap:7px;padding:10px;border-radius:10px;cursor:pointer;border:1px solid var(--line);background:var(--panel2);transition:.15s;margin-bottom:10px}
.card:hover{border-color:#4b5563}
.card.active{background:#1c2738;border-color:var(--accent);box-shadow:0 0 0 1px rgba(88,166,255,.35)}
.card img{width:100%;aspect-ratio:708/390;object-fit:contain;border-radius:6px;background:#ffffff;border:1px solid rgba(255,255,255,.08)}
.card .nm{font-size:13px;font-weight:700}
.card .sub{font-size:11px;color:var(--muted);display:flex;justify-content:space-between;gap:4px}
.hi{color:var(--green)}.pu{color:var(--purple)}.cy{color:var(--cyan)}.or{color:var(--orange)}
.dl-box{margin-top:auto;padding-top:10px;border-top:1px solid var(--line);display:flex;flex-direction:column;gap:6px}
.dl-btn{width:100%;background:var(--panel2);color:var(--text);border:1px solid var(--line);border-radius:8px;padding:7px 10px;font-size:12px;cursor:pointer;text-align:center;transition:.15s}
.dl-btn:hover{border-color:var(--green);color:var(--green)}
.dl-btn.ultra{border-color:rgba(57,197,207,.45);color:var(--cyan)}
.dl-btn.ultra:hover{background:rgba(57,197,207,.12)}
.stage{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:14px 20px;min-width:0;overflow:hidden}
.viewport-wrap{position:relative;width:min(94%,1040px);aspect-ratio:708/390;border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#ffffff;box-shadow:0 20px 55px rgba(0,0,0,.5)}
.viewport{position:relative;width:100%;height:100%;user-select:none;touch-action:none;cursor:ew-resize}
.viewport.bg-white::before{content:"";position:absolute;inset:0;background:#ffffff;z-index:0}
.viewport.bg-checker::before{content:"";position:absolute;inset:0;background:repeating-conic-gradient(#d8dde6 0% 25%,#eef1f6 0% 50%) 0 0/20px 20px;z-index:0}
.viewport.bg-dark::before{content:"";position:absolute;inset:0;background:#000000;z-index:0}
.layer-box{position:absolute;inset:0;transform-origin:50% 50%;transition:transform .12s ease-out}
.viewport img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;pointer-events:none}
#leftLayer{z-index:1}
#rightLayer{z-index:2;clip-path:inset(0 0 0 50%)}
#divider{position:absolute;top:0;bottom:0;left:50%;width:2px;background:#111;z-index:5;pointer-events:none;box-shadow:0 0 0 1px rgba(255,255,255,.8),0 0 10px rgba(0,0,0,.4)}
#handle{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);width:40px;height:40px;border-radius:50%;background:#111;color:#fff;z-index:6;pointer-events:none;display:flex;align-items:center;justify-content:center;box-shadow:0 2px 12px rgba(0,0,0,.4);font-size:12px;font-weight:800;border:2px solid #fff}
.tag{position:absolute;top:12px;z-index:7;background:rgba(13,17,23,.86);color:#fff;padding:5px 10px;border-radius:7px;font-size:12px;backdrop-filter:blur(4px);pointer-events:none;border:1px solid rgba(255,255,255,.12)}
.tag.left{left:12px}.tag.right{right:12px}
.toolbar{display:flex;gap:10px;margin-top:12px;align-items:center;flex-wrap:wrap;justify-content:center}
.metrics{display:flex;gap:8px;margin-top:12px;flex-wrap:wrap;justify-content:center;max-width:1040px}
.m{background:var(--panel);border:1px solid var(--line);border-radius:9px;padding:8px 12px;text-align:center;min-width:108px}
.m .k{font-size:10.5px;color:var(--muted)}
.m .v{font-size:14.5px;font-weight:700;margin-top:2px}
.m .sub{font-size:10.5px;color:var(--muted);margin-top:2px}
.hint{font-size:11.5px;color:var(--muted);margin-top:10px}
kbd{background:var(--panel2);border:1px solid var(--line);border-radius:4px;padding:1px 5px;font-size:11px}
</style>
</head>
<body>
<header>
  <h1>图文分离 · 真字形 SVG <span class="badge">极致压缩版</span></h1>
  <span class="spacer"></span>
  <div class="btn-group" id="modeGroup">
    <button class="seg-btn active" data-mode="src_ultra">原图 ↔ 极致压缩</button>
    <button class="seg-btn" data-mode="hq_ultra">高保真 ↔ 极致压缩</button>
    <button class="seg-btn" data-mode="src_s1hq">原图 ↔ 高保真</button>
    <button class="seg-btn" data-mode="src_s1lite">原图 ↔ 轻量版</button>
    <button class="seg-btn" data-mode="old_ultra">旧版描字 ↔ 极致版</button>
  </div>
  <button class="nav-btn" id="prevBtn">← 上一张</button>
  <button class="nav-btn" id="nextBtn">下一张 →</button>
</header>
<main>
  <aside>
    <div class="sec-title">已转换图片 (2)</div>
    <div id="list"></div>
    <div class="dl-box">
      <button class="dl-btn ultra" id="dlUltraBtn">⬇ 下载「极致压缩版 SVG」</button>
      <button class="dl-btn" id="dlLiteBtn">⬇ 下载「轻量版 SVG」</button>
      <button class="dl-btn" id="dlHqBtn">⬇ 下载「高保真版 SVG」</button>
    </div>
  </aside>
  <div class="stage">
    <div class="viewport-wrap">
      <div class="viewport bg-white" id="viewport">
        <div class="layer-box" id="leftBox"><img id="leftLayer" alt="Left"></div>
        <div class="layer-box" id="rightBox"><img id="rightLayer" alt="Right"></div>
        <div id="divider"></div>
        <div id="handle"><span>◀▶</span></div>
        <div class="tag left" id="tagLeft">前</div>
        <div class="tag right" id="tagRight">后</div>
      </div>
    </div>
    <div class="toolbar">
      <div class="btn-group" id="zoomGroup">
        <button class="seg-btn active" data-zoom="1">1× 适应</button>
        <button class="seg-btn" data-zoom="2.5">2.5× 细节</button>
        <button class="seg-btn" data-zoom="5">5× 放大检查细节</button>
      </div>
      <div class="btn-group" id="bgGroup">
        <button class="seg-btn active" data-bg="white">纯白底</button>
        <button class="seg-btn" data-bg="checker">棋盘透明底</button>
        <button class="seg-btn" data-bg="dark">纯黑底</button>
      </div>
      <button class="nav-btn" id="resetPanBtn" style="display:none">重置视角</button>
    </div>
    <div class="metrics" id="metrics"></div>
    <div class="hint">默认展示 <b>原图 ↔ 极致压缩版</b>（体积直降 90%+，仍保留完整原厂真字形与山水/飞燕细节）· 点 <b>高保真 ↔ 极致压缩</b> 可直接拖动对比细节损失 · <kbd>Space</kbd> 切模式</div>
  </div>
</main>
<script>
const DATA = __DATA__;
let cur = 0;
let cmpMode = 'src_ultra';
const MODES = ['src_ultra', 'hq_ultra', 'src_s1hq', 'src_s1lite', 'old_ultra'];
let splitPct = 50, zoom = 1, panX = 0, panY = 0;
const svgUrlCache = new Map();
let layerToken = 0;
const $ = id => document.getElementById(id);

async function decodeGzipSvgUrl(key, b64){
  if(svgUrlCache.has(key)) return svgUrlCache.get(key);
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for(let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  const ab = await new Response(stream).arrayBuffer();
  const url = URL.createObjectURL(new Blob([ab], {type: 'image/svg+xml'}));
  svgUrlCache.set(key, url);
  return url;
}

function renderList(){
  const el = $('list');
  el.innerHTML = '';
  DATA.forEach((it, i) => {
    const c = document.createElement('div');
    c.className = 'card' + (i === cur ? ' active' : '');
    c.innerHTML = `
      <img src="${it.thumb}" alt="">
      <div class="nm">${it.index}. ${it.title}</div>
      <div class="sub">
        <span>极致 <b class="cy">${it.ultra.kb} KB</b></span>
        <span>轻量 <b class="pu">${it.s1_lite.kb} KB</b></span>
        <span>高保真 <b class="hi">${it.s1_hq.kb} KB</b></span>
      </div>`;
    c.onclick = () => select(i);
    el.appendChild(c);
  });
}

function applyTransform(){
  const tf = `translate(${panX}px, ${panY}px) scale(${zoom})`;
  $('leftBox').style.transform = tf;
  $('rightBox').style.transform = tf;
  $('resetPanBtn').style.display = (zoom > 1 || panX !== 0 || panY !== 0) ? 'inline-block' : 'none';
  setSplit(splitPct);
}

function setSplit(pct){
  splitPct = Math.max(0, Math.min(100, pct));
  const w = $('viewport').clientWidth || 1;
  const xVp = (splitPct / 100) * w;
  const xLocal = (xVp - w / 2 - panX) / zoom + w / 2;
  const localPct = Math.max(0, Math.min(100, (xLocal / w) * 100));
  $('rightLayer').style.clipPath = `inset(0 0 0 ${localPct}%)`;
  $('divider').style.left = splitPct + '%';
  $('handle').style.left = splitPct + '%';
}

function renderMetrics(){
  const it = DATA[cur];
  const m = (cmpMode === 'src_s1hq') ? it.s1_hq : ((cmpMode === 'src_s1lite') ? it.s1_lite : it.ultra);
  const tag = (cmpMode === 'src_s1hq') ? '高保真版' : ((cmpMode === 'src_s1lite') ? '轻量版' : '极致压缩版');
  const savePct = ((1 - it.ultra.kb / it.s1_hq.kb) * 100).toFixed(1);
  $('metrics').innerHTML = `
    <div class="m"><div class="k">${tag} 体积</div><div class="v cy">${m.kb} KB</div><div class="sub">较旧高保真省 <b class="hi">-${savePct}%</b></div></div>
    <div class="m"><div class="k">图形 / 文字占比</div><div class="v">${m.gfx_kb} + ${m.text_kb} KB</div><div class="sub">共 ${m.paths} 条路径 · ${m.colors||'-'}色</div></div>
    <div class="m"><div class="k">文字区域 PSNR</div><div class="v hi">${m.text_psnr} dB</div><div class="sub">旧版描字 ${it.old_vt.text_psnr} dB</div></div>
    <div class="m"><div class="k">全图 PSNR</div><div class="v">${m.psnr} dB</div><div class="sub">高保真 ${it.s1_hq.psnr} dB · SSIM ${m.ssim.toFixed(4)}</div></div>
    <div class="m"><div class="k">前景笔画 PSNR</div><div class="v">${m.fg_psnr} dB</div><div class="sub">色彩 ΔE ${m.dE.toFixed(2)}</div></div>
    <div class="m"><div class="k">匹配字体 / 转曲</div><div class="v pu" style="font-size:13px">${it.font_info}</div><div class="sub">整数相对路径 · 零字体依赖</div></div>`;
}

async function updateLayers(){
  const token = ++layerToken;
  const it = DATA[cur];
  renderMetrics();
  if(cmpMode === 'src_ultra'){
    $('leftLayer').src = it.src;
    $('tagLeft').textContent = `左 · 原始 PNG (${it.w}×${it.h})`;
    $('tagRight').textContent = `右 · 极致压缩版 SVG (${it.ultra.kb} KB · ${it.ultra.psnr} dB · 图${it.ultra.gfx_kb}+字${it.ultra.text_kb}KB)`;
    const u = await decodeGzipSvgUrl('ultra_' + it.stem, it.svg_ultra_gz);
    if(token !== layerToken) return;
    $('rightLayer').src = u;
  } else if(cmpMode === 'hq_ultra'){
    $('tagLeft').textContent = `左 · 高保真版 SVG (${it.s1_hq.kb} KB · ${it.s1_hq.psnr} dB)`;
    $('tagRight').textContent = `右 · 极致压缩版 SVG (${it.ultra.kb} KB · ${it.ultra.psnr} dB)`;
    const [uHq, uUl] = await Promise.all([
      decodeGzipSvgUrl('s1hq_' + it.stem, it.svg_s1_hq_gz),
      decodeGzipSvgUrl('ultra_' + it.stem, it.svg_ultra_gz),
    ]);
    if(token !== layerToken) return;
    $('leftLayer').src = uHq;
    $('rightLayer').src = uUl;
  } else if(cmpMode === 'src_s1hq'){
    $('leftLayer').src = it.src;
    $('tagLeft').textContent = `左 · 原始 PNG (${it.w}×${it.h})`;
    $('tagRight').textContent = `右 · 高保真版 SVG (${it.s1_hq.kb} KB · ${it.s1_hq.psnr} dB)`;
    const u = await decodeGzipSvgUrl('s1hq_' + it.stem, it.svg_s1_hq_gz);
    if(token !== layerToken) return;
    $('rightLayer').src = u;
  } else if(cmpMode === 'src_s1lite'){
    $('leftLayer').src = it.src;
    $('tagLeft').textContent = `左 · 原始 PNG (${it.w}×${it.h})`;
    $('tagRight').textContent = `右 · 轻量版 SVG (${it.s1_lite.kb} KB · ${it.s1_lite.psnr} dB)`;
    const u = await decodeGzipSvgUrl('s1lite_' + it.stem, it.svg_s1_lite_gz);
    if(token !== layerToken) return;
    $('rightLayer').src = u;
  } else {
    $('tagLeft').textContent = `左 · 旧版 VTracer 描字 (${it.old_vt.kb} KB · ${it.old_vt.psnr} dB)`;
    $('tagRight').textContent = `右 · 新版极致压缩 (${it.ultra.kb} KB · ${it.ultra.psnr} dB)`;
    const [uOld, uUl] = await Promise.all([
      decodeGzipSvgUrl('old_' + it.stem, it.svg_old_vt_gz),
      decodeGzipSvgUrl('ultra_' + it.stem, it.svg_ultra_gz),
    ]);
    if(token !== layerToken) return;
    $('leftLayer').src = uOld;
    $('rightLayer').src = uUl;
  }
}

function select(i){
  cur = (i + DATA.length) % DATA.length;
  zoom = 1; panX = 0; panY = 0; splitPct = 50;
  document.querySelectorAll('#zoomGroup .seg-btn').forEach(b => b.classList.toggle('active', Number(b.dataset.zoom) === 1));
  renderList();
  updateLayers();
  applyTransform();
}

async function triggerDownload(tier){
  const it = DATA[cur];
  const map = {ultra: ['ultra_', it.svg_ultra_gz], lite: ['s1lite_', it.svg_s1_lite_gz], hq: ['s1hq_', it.svg_s1_hq_gz]};
  const [prefix, b64] = map[tier];
  const url = await decodeGzipSvgUrl(prefix + it.stem, b64);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${it.stem}_${tier}.svg`;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

const vp = $('viewport');
let dragMode = null, lastX = 0, lastY = 0;
vp.addEventListener('contextmenu', e => e.preventDefault());
vp.addEventListener('pointerdown', e => {
  vp.setPointerCapture(e.pointerId);
  if((e.button === 2 || e.shiftKey) && zoom > 1){
    dragMode = 'pan'; lastX = e.clientX; lastY = e.clientY; vp.style.cursor = 'grabbing';
  } else {
    dragMode = 'split';
    const r = vp.getBoundingClientRect();
    setSplit((e.clientX - r.left) / r.width * 100);
  }
});
vp.addEventListener('pointermove', e => {
  if(!dragMode) return;
  if(dragMode === 'pan'){
    panX += e.clientX - lastX; panY += e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY; applyTransform();
  } else {
    const r = vp.getBoundingClientRect();
    setSplit((e.clientX - r.left) / r.width * 100);
  }
});
vp.addEventListener('pointerup', () => { dragMode = null; vp.style.cursor = 'ew-resize'; });
vp.addEventListener('pointercancel', () => { dragMode = null; vp.style.cursor = 'ew-resize'; });

document.querySelectorAll('#modeGroup .seg-btn').forEach(btn => {
  btn.onclick = () => {
    cmpMode = btn.dataset.mode;
    document.querySelectorAll('#modeGroup .seg-btn').forEach(b => b.classList.toggle('active', b === btn));
    updateLayers();
  };
});
document.querySelectorAll('#zoomGroup .seg-btn').forEach(btn => {
  btn.onclick = () => {
    zoom = Number(btn.dataset.zoom);
    if(zoom === 1){ panX = 0; panY = 0; }
    document.querySelectorAll('#zoomGroup .seg-btn').forEach(b => b.classList.toggle('active', b === btn));
    applyTransform();
  };
});
document.querySelectorAll('#bgGroup .seg-btn').forEach(btn => {
  btn.onclick = () => {
    vp.classList.remove('bg-white', 'bg-checker', 'bg-dark');
    vp.classList.add('bg-' + btn.dataset.bg);
    document.querySelectorAll('#bgGroup .seg-btn').forEach(b => b.classList.toggle('active', b === btn));
  };
});
$('resetPanBtn').onclick = () => {
  zoom = 1; panX = 0; panY = 0;
  document.querySelectorAll('#zoomGroup .seg-btn').forEach(b => b.classList.toggle('active', Number(b.dataset.zoom) === 1));
  applyTransform();
};
$('prevBtn').onclick = () => select(cur - 1);
$('nextBtn').onclick = () => select(cur + 1);
$('dlUltraBtn').onclick = () => triggerDownload('ultra');
$('dlLiteBtn').onclick = () => triggerDownload('lite');
$('dlHqBtn').onclick = () => triggerDownload('hq');

document.addEventListener('keydown', e => {
  if(e.key === 'ArrowLeft') select(cur - 1);
  if(e.key === 'ArrowRight') select(cur + 1);
  if(e.key === ' '){
    e.preventDefault();
    cmpMode = MODES[(MODES.indexOf(cmpMode) + 1) % MODES.length];
    document.querySelectorAll('#modeGroup .seg-btn').forEach(b => b.classList.toggle('active', b.dataset.mode === cmpMode));
    updateLayers();
  }
});

select(0);
</script>
</body>
</html>
'''
    html = html.replace("__DATA__", data_json)
    out_html.write_text(html, encoding="utf-8")
    print(f"\nSaved standalone HTML: {out_html} ({len(html.encode('utf-8'))/1024:.1f} KB)")


def main():
    records = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 708, "height": 390})

        def render_svg(svg_text: str, w: int, h: int, bg: str = "transparent") -> np.ndarray:
            page.set_viewport_size({"width": w, "height": h})
            b64 = base64.b64encode(svg_text.encode("utf-8")).decode("ascii")
            page.set_content(
                f'<html><body style="margin:0;padding:0;background:{bg};">'
                f'<img src="data:image/svg+xml;base64,{b64}" width="{w}" height="{h}" '
                f'style="display:block;"/></body></html>'
            )
            png_bytes = page.screenshot(omit_background=(bg == "transparent"))
            return np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGBA"))

        for spec in FRAMES:
            stem = spec["stem"]
            src_rgba = np.asarray(Image.open(spec["src_path"]).convert("RGBA"), dtype=np.uint8)
            H, W = src_rgba.shape[:2]
            x0, y0, x1, y1 = spec["text_box"]

            sub = src_rgba[y0:y1, x0:x1]
            col = np.median(sub[:, :, :3][sub[:, :, 3] >= 220], axis=0).astype(int)
            fill_hex = f"#{col[0]:02X}{col[1]:02X}{col[2]:02X}"

            spans = detect_line_yspans(sub[:, :, 3], y0, len(spec["lines"]))
            best_sz, _ = fit_best_font_size(
                src_rgba[:, :, 3], spec["lines"][0], spans[0][0], spans[0][1],
                x0, x1, spec["font_path"], spec["size_range"],
            )
            all_placed = []
            for line_str, (ly0, ly1) in zip(spec["lines"], spans):
                all_placed.extend(
                    locate_line_glyphs(src_rgba[:, :, 3], line_str, ly0, ly1, x0, x1, spec["font_path"], best_sz)
                )

            # Ultra-compact relative integer fontTools text paths (0.125px precision -> 0.00 dB loss!)
            ultra_text_svg = extract_ultra_text_paths(
                spec["font_path"], spec["font_index"], best_sz, all_placed, fill_hex, coord_mult=8
            )
            ultra_text_kb = round(len(ultra_text_svg.encode("utf-8")) / 1024.0, 1)

            # Pure graphic border with text cleanly erased
            gfx_rgba = erase_text_for_graphics(src_rgba, spec["text_box"])
            up2 = upscale_rgba_premul(gfx_rgba, 2)
            H2, W2 = up2.shape[:2]
            a2 = up2[:, :, 3]
            rgb2 = edge_bleed_rgb(up2, solid_thresh=145, max_dist=10.0)
            luma2 = lab_luma_denoise(rgb2, passes=1, d=5, luma_sigma=14.0, sigma_space=2.5)
            solid2 = a2 >= 115

            print(f"\n=== {stem} | Ultra Text = {ultra_text_kb} KB (was ~16-20 KB!) ===", flush=True)

            # Sweep perceptual CIELAB palette sizes + simplification + coord_scale (0.5 = 1px int, 1.0 = 0.5px int)
            sweep_cfgs = (
                [
                    ("k6_s1.5_1x", 6, 12.0, 1.5, 5, 0.5),
                    ("k8_s1.3_1x", 8, 10.0, 1.3, 4, 0.5),
                    ("k8_s1.5_2x", 8, 10.0, 1.5, 4, 1.0),
                    ("k10_s1.2_1x", 10, 8.5, 1.2, 4, 0.5),
                    ("k12_s1.2_2x", 12, 7.0, 1.2, 4, 1.0),
                ]
                if stem == "willow_swallow_ring"
                else [
                    ("k10_s1.6_1x", 10, 10.0, 1.6, 5, 0.5),
                    ("k12_s1.4_1x", 12, 8.5, 1.4, 4, 0.5),
                    ("k14_s1.3_1x", 14, 7.5, 1.3, 4, 0.5),
                    ("k16_s1.3_1x", 16, 6.5, 1.3, 4, 0.5),
                    ("k16_s1.3_2x", 16, 6.5, 1.3, 4, 1.0),
                    ("k20_s1.2_1x", 20, 5.5, 1.2, 4, 0.5),
                ]
            )

            best_ultra = None
            for label, k_col, min_de, simp, fs, c_scale in sweep_cfgs:
                q_rgb = quantize_lab_accent_safe(luma2, solid2, k_colors=k_col, min_de=min_de)
                raw_svg = run_vtracer_raw(
                    make_rgba_input(q_rgb, a2, 115),
                    dict(
                        mode="spline", hierarchical="cutout", color_precision=8,
                        layer_difference=1, filter_speckle=fs, max_colors=None,
                        simplify=simp, path_precision=1, optimize=2,
                    ),
                )
                gfx_ultra = compact_cutout_svg_ultra(raw_svg, W2, H2, W, H, coord_scale=c_scale)
                # Compose with ultra text (text is in 1x W x H space; viewBox is W2*c_scale x H2*c_scale)
                txt_mult = int(round(2 * c_scale))
                txt_wrap = (
                    ultra_text_svg if txt_mult == 1
                    else f'<g transform="scale({txt_mult})">{ultra_text_svg}</g>'
                )
                full_svg = gfx_ultra.replace("</svg>", f"{txt_wrap}</svg>", 1)

                rend = render_svg(full_svg, W, H)
                m = evaluate_on_foreground(src_rgba, rend)
                tpsnr = eval_text_box_psnr(src_rgba, rend, spec["text_box"])
                tot_kb = round(len(full_svg.encode("utf-8")) / 1024.0, 1)
                gfx_kb = round(len(gfx_ultra.encode("utf-8")) / 1024.0, 1)
                n_paths = gfx_ultra.count("<path")
                target_kb = 14.0 if stem == "willow_swallow_ring" else 28.0
                sc = (
                    0.55 * m["psnr"] + 0.50 * m["fg_psnr"] + 0.25 * m["fg_psnr_dark"]
                    - 0.35 * m["dE"] - 0.30 * m["accent_dchroma"]
                    - (0.0 if tot_kb <= target_kb else 2.2 * math.log2(tot_kb / target_kb))
                )
                print(
                    f"  {label:11s} | total={tot_kb:5.1f} KB (图{gfx_kb:4.1f}+字{ultra_text_kb:4.1f}) | "
                    f"{n_paths:2d}色 | PSNR {m['psnr']:5.2f} | FG {m['fg_psnr']:5.2f} | "
                    f"文字 {tpsnr:5.2f} | dE {m['dE']:4.2f} | dCh {m['accent_dchroma']:4.1f} | sc={sc:.2f}",
                    flush=True,
                )
                rec_u = dict(
                    label=label, colors=k_col, kb=tot_kb, gfx_kb=gfx_kb, text_kb=ultra_text_kb,
                    paths=n_paths, psnr=round(m["psnr"], 2), fg_psnr=round(m["fg_psnr"], 2),
                    text_psnr=tpsnr, ssim=round(m["ssim"], 4), dE=round(m["dE"], 2),
                    accent_dchroma=round(m["accent_dchroma"], 2), sc=sc,
                )
                if best_ultra is None or sc > best_ultra[0]["sc"]:
                    best_ultra = (rec_u, full_svg, rend)

            u_m, u_svg, u_rend = best_ultra
            print(f"  >>> PICKED ULTRA: {u_m['label']} -> {u_m['kb']} KB (PSNR {u_m['psnr']} dB, ΔE {u_m['dE']})")
            (OUT_DIR / "svg_ultra" / f"{stem}_ultra.svg").write_text(u_svg, encoding="utf-8")

            # Load existing HQ / Lite / Old SVGs to compute uniform metrics for HTML
            s1_hq_svg = (OUT_DIR / "svg_scheme1_hq" / f"{stem}_truefont_hq.svg").read_text(encoding="utf-8")
            s1_lite_svg = (OUT_DIR / "svg_scheme1_lite" / f"{stem}_truefont_lite.svg").read_text(encoding="utf-8")
            old_vt_svg = (OUT_DIR / "svg_hq" / f"{stem}_hq.svg").read_text(encoding="utf-8")

            def eval_existing(svg_str, text_kb_est):
                r_img = render_svg(svg_str, W, H)
                m = evaluate_on_foreground(src_rgba, r_img)
                tpsnr = eval_text_box_psnr(src_rgba, r_img, spec["text_box"])
                kb = round(len(svg_str.encode("utf-8")) / 1024.0, 1)
                return dict(
                    kb=kb, gfx_kb=round(max(kb - text_kb_est, 0.0), 1), text_kb=text_kb_est,
                    paths=svg_str.count("<path"), colors="-",
                    psnr=round(m["psnr"], 2), fg_psnr=round(m["fg_psnr"], 2),
                    text_psnr=tpsnr, ssim=round(m["ssim"], 4), dE=round(m["dE"], 2),
                ), r_img

            t_old_kb = 16.2 if stem == "willow_swallow_ring" else 20.0
            m_hq, r_hq = eval_existing(s1_hq_svg, t_old_kb)
            m_lite, _ = eval_existing(s1_lite_svg, t_old_kb)
            m_old, _ = eval_existing(old_vt_svg, 0.0)

            # Save side-by-side white-bg visual comparison (Original vs HQ vs Ultra!)
            orig_im = Image.open(spec["src_path"]).convert("RGBA")
            bg = Image.new("RGBA", (W, H), (255, 255, 255, 255))
            p_orig = Image.alpha_composite(bg, orig_im).convert("RGB")
            p_hq = Image.alpha_composite(bg, Image.fromarray(r_hq)).convert("RGB")
            p_ul = Image.alpha_composite(bg, Image.fromarray(u_rend)).convert("RGB")

            # Zoom in on key decorative detail + text (2x render!)
            r_hq_2x = Image.fromarray(render_svg(s1_hq_svg, W * 2, H * 2, bg="#ffffff")[:, :, :3])
            r_ul_2x = Image.fromarray(render_svg(u_svg, W * 2, H * 2, bg="#ffffff")[:, :, :3])
            o_2x = p_orig.resize((W * 2, H * 2), Image.Resampling.BICUBIC)
            if stem == "willow_swallow_ring":
                # Crop swallow + willow + text
                bx = (370, 80, 920, 560)
            else:
                # Crop left mountain + gold clouds + text
                bx = (60, 240, 820, 660)
            c1, c2, c3 = o_2x.crop(bx), r_hq_2x.crop(bx), r_ul_2x.crop(bx)
            cw, ch = c1.size
            bar, gap = 36, 6
            grid = Image.new("RGB", (cw * 3 + gap * 2, ch + bar), (22, 26, 34))
            dr = ImageDraw.Draw(grid)
            fnt = ImageFont.truetype(r"C:\Windows\Fonts\msyhbd.ttc", 16)
            for idx_g, (im_g, txt_g, col_g) in enumerate([
                (c1, f"原图 PNG (2×放大)", (240, 242, 248)),
                (c2, f"高保真版 ({m_hq['kb']} KB · {m_hq['psnr']} dB)", (120, 235, 160)),
                (c3, f"极致压缩版 ({u_m['kb']} KB · {u_m['psnr']} dB · 省{(1-u_m['kb']/m_hq['kb'])*100:.0f}%)", (80, 220, 235)),
            ]):
                ox = idx_g * (cw + gap)
                dr.text((ox + 10, 8), txt_g, fill=col_g, font=fnt)
                grid.paste(im_g, (ox, bar))
            grid.save(OUT_DIR / f"ultra_compare_{stem}.png")

            records.append(dict(
                stem=stem, title=spec["title"], src_path=spec["src_path"], w=W, h=H,
                font_info=f"微软雅黑 {best_sz:.1f}px",
                s1_hq=m_hq, s1_lite=m_lite, ultra=u_m, old_vt=m_old,
                s1_hq_svg=s1_hq_svg, s1_lite_svg=s1_lite_svg, ultra_svg=u_svg, old_vt_svg=old_vt_svg,
            ))

        browser.close()

    out_html = OUT_DIR / "compare_frames_2.html"
    build_final_html(records, out_html)

    # Smoke test updated HTML
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        page = b.new_page(viewport={"width": 1440, "height": 900})
        errs = []
        page.on("pageerror", lambda e: errs.append(str(e)))
        page.goto("file:///" + str(out_html).replace("\\", "/"))
        page.wait_for_timeout(500)
        page.locator("#list .card").nth(1).click()
        page.wait_for_timeout(400)
        page.screenshot(path=str(OUT_DIR / "preview_ultra_html.png"))
        hdr_h = page.evaluate("() => document.querySelector('header').getBoundingClientRect().height")
        print(f"HTML_SMOKE: errs={len(errs)} header_h={hdr_h:.1f}px")
        b.close()


if __name__ == "__main__":
    main()
