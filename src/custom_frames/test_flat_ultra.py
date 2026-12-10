#!/usr/bin/env python
"""Test Flat-Bezier Collapse (c->h/v/l, q->h/v/l, smooth c->s) + Render Visual Inspection Grid."""
import base64
import gzip
import io
import math
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from fontTools.pens.basePen import BasePen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

sys.path.insert(0, r"E:\docer-res\_work_vtracer_400\route_a_pro")
from vtracer_pro import edge_bleed_rgb, lab_luma_denoise, make_rgba_input, run_vtracer_raw

sys.path.insert(0, r"E:\docer-res\_work_vtracer_400\custom_frames")
from build_scheme1 import (
    FRAMES,
    detect_line_yspans,
    erase_text_for_graphics,
    eval_text_box_psnr,
    fit_best_font_size,
    locate_line_glyphs,
)
from convert_frames import evaluate_on_foreground, upscale_rgba_premul

OUT_DIR = Path(r"E:\docer-res\_work_vtracer_400\custom_frames")


def _join_nums(nums: list[int]) -> str:
    if not nums:
        return ""
    out = [str(nums[0])]
    for n in nums[1:]:
        s = str(n)
        out.append(s if s.startswith("-") else (" " + s))
    return "".join(out)


def _point_line_dist(px: float, py: float, x0: float, y0: float, x1: float, y1: float) -> float:
    dx, dy = x1 - x0, y1 - y0
    l2 = dx * dx + dy * dy
    if l2 < 1e-9:
        return math.hypot(px - x0, py - y0)
    t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / l2))
    return math.hypot(px - (x0 + t * dx), py - (y0 + t * dy))


def encode_ultra_int_path(
    d: str, scale: float = 1.0, tx: float = 0.0, ty: float = 0.0,
    flat_tol: float = 0.75, smooth_tol: int = 1
) -> str:
    """SVGO+ path compressor:
    - Exact float cursor tracking (zero cumulative drift)
    - Relative integer commands (m/l/h/v/c/s/q/t/z)
    - Flat cubic/quadratic Bézier -> h/v/l when control points deviate <= flat_tol from chord
    - Smooth cubic/quadratic reflection -> s/t when within smooth_tol integer units
    - Consecutive h+h or v+v merging!
    """
    tokens = re.findall(r"[MLHVCSQTAZmlhvcsqtaz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", d)
    if not tokens:
        return ""

    # Collect normalized operations first so we can merge consecutive h+h, v+v, and collinear l+l!
    ops: list[tuple[str, list[int]]] = []
    i, n = 0, len(tokens)
    fx = fy = fsx = fsy = 0.0
    cx = cy = sx = sy = 0
    prev_cp_x = prev_cp_y = 0
    prev_type = ""

    def push_line(nx: int, ny: int):
        nonlocal cx, cy, prev_type
        dx, dy = nx - cx, ny - cy
        if dx == 0 and dy == 0:
            return
        if dy == 0:
            if ops and ops[-1][0] == "h":
                ops[-1][1][0] += dx
                if ops[-1][1][0] == 0:
                    ops.pop()
            else:
                ops.append(("h", [dx]))
        elif dx == 0:
            if ops and ops[-1][0] == "v":
                ops[-1][1][0] += dy
                if ops[-1][1][0] == 0:
                    ops.pop()
            else:
                ops.append(("v", [dy]))
        else:
            ops.append(("l", [dx, dy]))
        cx, cy = nx, ny
        prev_type = ""

    cmd = ""
    while i < n:
        tok = tokens[i]
        if tok.isalpha():
            cmd = tok
            i += 1
            if cmd in ("Z", "z"):
                ops.append(("z", []))
                cx, cy = sx, sy
                fx, fy = fsx, fsy
                prev_type = ""
                continue
        if not cmd:
            break
        is_rel = cmd.islower()
        ucmd = cmd.upper()

        if ucmd == "M":
            x_f, y_f = float(tokens[i]), float(tokens[i + 1]); i += 2
            nfx = (fx + x_f) if is_rel else (x_f + tx)
            nfy = (fy + y_f) if is_rel else (y_f + ty)
            nx, ny = int(round(nfx * scale)), int(round(nfy * scale))
            if not ops:
                ops.append(("M", [nx, ny]))
            else:
                ops.append(("m", [nx - cx, ny - cy]))
            fx = fsx = nfx; fy = fsy = nfy
            cx = sx = nx; cy = sy = ny
            cmd = "l" if is_rel else "L"
            prev_type = ""
        elif ucmd == "L":
            x_f, y_f = float(tokens[i]), float(tokens[i + 1]); i += 2
            nfx = (fx + x_f) if is_rel else (x_f + tx)
            nfy = (fy + y_f) if is_rel else (y_f + ty)
            push_line(int(round(nfx * scale)), int(round(nfy * scale)))
            fx, fy = nfx, nfy
        elif ucmd == "H":
            x_f = float(tokens[i]); i += 1
            nfx = (fx + x_f) if is_rel else (x_f + tx)
            push_line(int(round(nfx * scale)), cy)
            fx = nfx
        elif ucmd == "V":
            y_f = float(tokens[i]); i += 1
            nfy = (fy + y_f) if is_rel else (y_f + ty)
            push_line(cx, int(round(nfy * scale)))
            fy = nfy
        elif ucmd == "C":
            vals = [float(tokens[i + k]) for k in range(6)]; i += 6
            if is_rel:
                fx1, fy1, fx2, fy2, nfx, nfy = fx + vals[0], fy + vals[1], fx + vals[2], fy + vals[3], fx + vals[4], fy + vals[5]
            else:
                fx1, fy1, fx2, fy2, nfx, nfy = vals[0] + tx, vals[1] + ty, vals[2] + tx, vals[3] + ty, vals[4] + tx, vals[5] + ty
            x1, y1 = int(round(fx1 * scale)), int(round(fy1 * scale))
            x2, y2 = int(round(fx2 * scale)), int(round(fy2 * scale))
            nx, ny = int(round(nfx * scale)), int(round(nfy * scale))
            # Check flatness: if both control points lie within flat_tol of chord -> collapse to h/v/l!
            d1 = _point_line_dist(x1, y1, cx, cy, nx, ny)
            d2 = _point_line_dist(x2, y2, cx, cy, nx, ny)
            if max(d1, d2) <= flat_tol:
                push_line(nx, ny)
            else:
                dx1, dy1, dx2, dy2, dx, dy = x1 - cx, y1 - cy, x2 - cx, y2 - cy, nx - cx, ny - cy
                if prev_type == "C" and abs(x1 - (2 * cx - prev_cp_x)) <= smooth_tol and abs(y1 - (2 * cy - prev_cp_y)) <= smooth_tol:
                    ops.append(("s", [dx2, dy2, dx, dy]))
                else:
                    ops.append(("c", [dx1, dy1, dx2, dy2, dx, dy]))
                prev_cp_x, prev_cp_y = x2, y2
                prev_type = "C"
                cx, cy = nx, ny
            fx, fy = nfx, nfy
        elif ucmd == "S":
            vals = [float(tokens[i + k]) for k in range(4)]; i += 4
            x1, y1 = (2 * cx - prev_cp_x, 2 * cy - prev_cp_y) if prev_type == "C" else (cx, cy)
            if is_rel:
                fx2, fy2, nfx, nfy = fx + vals[0], fy + vals[1], fx + vals[2], fy + vals[3]
            else:
                fx2, fy2, nfx, nfy = vals[0] + tx, vals[1] + ty, vals[2] + tx, vals[3] + ty
            x2, y2 = int(round(fx2 * scale)), int(round(fy2 * scale))
            nx, ny = int(round(nfx * scale)), int(round(nfy * scale))
            d1 = _point_line_dist(x1, y1, cx, cy, nx, ny)
            d2 = _point_line_dist(x2, y2, cx, cy, nx, ny)
            if max(d1, d2) <= flat_tol:
                push_line(nx, ny)
            else:
                ops.append(("s", [x2 - cx, y2 - cy, nx - cx, ny - cy]))
                prev_cp_x, prev_cp_y = x2, y2
                prev_type = "C"
                cx, cy = nx, ny
            fx, fy = nfx, nfy
        elif ucmd == "Q":
            vals = [float(tokens[i + k]) for k in range(4)]; i += 4
            if is_rel:
                fx1, fy1, nfx, nfy = fx + vals[0], fy + vals[1], fx + vals[2], fy + vals[3]
            else:
                fx1, fy1, nfx, nfy = vals[0] + tx, vals[1] + ty, vals[2] + tx, vals[3] + ty
            x1, y1 = int(round(fx1 * scale)), int(round(fy1 * scale))
            nx, ny = int(round(nfx * scale)), int(round(nfy * scale))
            if _point_line_dist(x1, y1, cx, cy, nx, ny) <= flat_tol:
                push_line(nx, ny)
            else:
                dx1, dy1, dx, dy = x1 - cx, y1 - cy, nx - cx, ny - cy
                if prev_type == "Q" and abs(x1 - (2 * cx - prev_cp_x)) <= smooth_tol and abs(y1 - (2 * cy - prev_cp_y)) <= smooth_tol:
                    ops.append(("t", [dx, dy]))
                    prev_cp_x, prev_cp_y = 2 * cx - prev_cp_x, 2 * cy - prev_cp_y
                else:
                    ops.append(("q", [dx1, dy1, dx, dy]))
                    prev_cp_x, prev_cp_y = x1, y1
                prev_type = "Q"
                cx, cy = nx, ny
            fx, fy = nfx, nfy
        elif ucmd == "T":
            vals = [float(tokens[i + k]) for k in range(2)]; i += 2
            x1, y1 = (2 * cx - prev_cp_x, 2 * cy - prev_cp_y) if prev_type == "Q" else (cx, cy)
            nfx = (fx + vals[0]) if is_rel else (vals[0] + tx)
            nfy = (fy + vals[1]) if is_rel else (vals[1] + ty)
            nx, ny = int(round(nfx * scale)), int(round(nfy * scale))
            ops.append(("t", [nx - cx, ny - cy]))
            prev_cp_x, prev_cp_y = x1, y1
            prev_type = "Q"
            cx, cy = nx, ny
            fx, fy = nfx, nfy
        else:
            break

    # Serialize ops compactly (omit repeated command letters!)
    out = []
    last_cmd = ""
    for c, nums in ops:
        if c == "z":
            out.append("z")
            last_cmd = "z"
        elif c == last_cmd and c not in ("M", "m"):
            s = _join_nums(nums)
            out.append((" " + s) if (s and not s.startswith("-")) else s)
        else:
            out.append(c + _join_nums(nums))
            last_cmd = c
    return "".join(out)


class UltraTextPen(BasePen):
    """Relative integer fontTools pen with flat-quad -> h/v/l collapse + consecutive h/v merge!"""

    def __init__(self, glyphSet, flat_tol: float = 0.65):
        super().__init__(glyphSet)
        self.flat_tol = flat_tol
        self.ops: list[tuple[str, list[int]]] = []
        self.cx = self.cy = self.sx = self.sy = 0
        self.prev_qcp = None

    def _push_line(self, nx: int, ny: int):
        dx, dy = nx - self.cx, ny - self.cy
        if dx == 0 and dy == 0:
            return
        if dy == 0:
            if self.ops and self.ops[-1][0] == "h":
                self.ops[-1][1][0] += dx
                if self.ops[-1][1][0] == 0:
                    self.ops.pop()
            else:
                self.ops.append(("h", [dx]))
        elif dx == 0:
            if self.ops and self.ops[-1][0] == "v":
                self.ops[-1][1][0] += dy
                if self.ops[-1][1][0] == 0:
                    self.ops.pop()
            else:
                self.ops.append(("v", [dy]))
        else:
            self.ops.append(("l", [dx, dy]))
        self.cx, self.cy = nx, ny
        self.prev_qcp = None

    def _moveTo(self, pt):
        nx, ny = int(round(pt[0])), int(round(pt[1]))
        if not self.ops:
            self.ops.append(("M", [nx, ny]))
        else:
            self.ops.append(("m", [nx - self.cx, ny - self.cy]))
        self.cx = self.sx = nx
        self.cy = self.sy = ny
        self.prev_qcp = None

    def _lineTo(self, pt):
        self._push_line(int(round(pt[0])), int(round(pt[1])))

    def _qCurveToOne(self, pt1, pt2):
        x1, y1 = int(round(pt1[0])), int(round(pt1[1]))
        nx, ny = int(round(pt2[0])), int(round(pt2[1]))
        if _point_line_dist(x1, y1, self.cx, self.cy, nx, ny) <= self.flat_tol:
            self._push_line(nx, ny)
            return
        dx1, dy1, dx, dy = x1 - self.cx, y1 - self.cy, nx - self.cx, ny - self.cy
        if self.prev_qcp is not None:
            rx = 2 * self.cx - self.prev_qcp[0]
            ry = 2 * self.cy - self.prev_qcp[1]
            if abs(x1 - rx) <= 1 and abs(y1 - ry) <= 1:
                self.ops.append(("t", [dx, dy]))
                self.prev_qcp = (rx, ry)
                self.cx, self.cy = nx, ny
                return
        self.ops.append(("q", [dx1, dy1, dx, dy]))
        self.prev_qcp = (x1, y1)
        self.cx, self.cy = nx, ny

    def _curveToOne(self, pt1, pt2, pt3):
        x1, y1 = int(round(pt1[0])), int(round(pt1[1]))
        x2, y2 = int(round(pt2[0])), int(round(pt2[1]))
        nx, ny = int(round(pt3[0])), int(round(pt3[1]))
        self.ops.append(("c", [x1 - self.cx, y1 - self.cy, x2 - self.cx, y2 - self.cy, nx - self.cx, ny - self.cy]))
        self.cx, self.cy = nx, ny
        self.prev_qcp = None

    def _closePath(self):
        self.ops.append(("z", []))
        self.cx, self.cy = self.sx, self.sy
        self.prev_qcp = None

    def to_d(self) -> str:
        out = []
        last_cmd = ""
        for c, nums in self.ops:
            if c == "z":
                out.append("z"); last_cmd = "z"
            elif c == last_cmd and c not in ("M", "m"):
                s = _join_nums(nums)
                out.append((" " + s) if (s and not s.startswith("-")) else s)
            else:
                out.append(c + _join_nums(nums)); last_cmd = c
        return "".join(out)


def build_ultra_text(font_path: str, font_index: int, font_size: float,
                     placements: list, fill_hex: str, coord_mult: int = 4, flat_tol: float = 0.65) -> str:
    tt = TTFont(font_path, fontNumber=font_index)
    upem = float(tt["head"].unitsPerEm)
    cmap = tt.getBestCmap()
    glyph_set = tt.getGlyphSet()
    scale = (font_size * coord_mult) / upem

    m_hex = re.fullmatch(r"#([0-9A-Fa-f]{6})", fill_hex)
    if m_hex and m_hex.group(1)[0] == m_hex.group(1)[1] and m_hex.group(1)[2] == m_hex.group(1)[3] and m_hex.group(1)[4] == m_hex.group(1)[5]:
        fill_hex = f"#{m_hex.group(1)[0]}{m_hex.group(1)[2]}{m_hex.group(1)[4]}"

    counts: dict[str, int] = {}
    for p in placements:
        counts[p["ch"]] = counts.get(p["ch"], 0) + 1

    defs, uses, char_id = [], [], {}
    def_idx = 0
    for ch, cnt in counts.items():
        if cnt >= 2:
            gname = cmap.get(ord(ch))
            if not gname:
                continue
            gpen = UltraTextPen(glyph_set, flat_tol=flat_tol)
            glyph_set[gname].draw(TransformPen(gpen, (scale, 0.0, 0.0, -scale, 0.0, 0.0)))
            dg = gpen.to_d()
            if len(dg) >= 24:
                gid = f"t{def_idx}"; def_idx += 1
                char_id[ch] = gid
                defs.append(f'<path id="{gid}" d="{dg}"/>')

    upen = UltraTextPen(glyph_set, flat_tol=flat_tol)
    for p in placements:
        ch = p["ch"]
        gx, gy = int(round(p["x"] * coord_mult)), int(round(p["y"] * coord_mult))
        if ch in char_id:
            uses.append(f'<use href="#{char_id[ch]}" x="{gx}" y="{gy}"/>')
        else:
            gname = cmap.get(ord(ch))
            if gname:
                glyph_set[gname].draw(TransformPen(upen, (scale, 0.0, 0.0, -scale, gx, gy)))

    inv_s = 1.0 / coord_mult
    defs_str = f"<defs>{''.join(defs)}</defs>" if defs else ""
    ud = upen.to_d()
    uel = f'<path d="{ud}"/>' if ud else ""
    return f'{defs_str}<g transform="scale({inv_s:g})" fill="{fill_hex}">{uel}{"".join(uses)}</g>'


def _hex_to_rgb(hx: str) -> tuple[int, int, int]:
    h = hx.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _short_hex(r: int, g: int, b: int) -> str:
    hx = f"#{r:02X}{g:02X}{b:02X}"
    if hx[1] == hx[2] and hx[3] == hx[4] and hx[5] == hx[6]:
        return f"#{hx[1]}{hx[3]}{hx[5]}"
    return hx


def compress_gfx_ultra(
    raw_svg: str, vb_w: int, vb_h: int, disp_w: int, disp_h: int,
    coord_scale: float = 1.0, merge_de_thresh: float = 5.0,
    flat_tol: float = 0.85, smooth_tol: int = 1,
) -> tuple[str, int]:
    root = ET.fromstring(raw_svg)
    items = []  # [rgb, d_rel, len_proxy]

    def walk(node, inherited_fill: str, itx: float, ity: float):
        tag = node.tag.split("}")[-1]
        cur_fill = node.attrib.get("fill", inherited_fill)
        tx, ty = itx, ity
        tf = node.attrib.get("transform", "")
        if tf:
            tm = re.search(r"translate\(([^,)\s]+)(?:[,\s]+([^)]+))?\)", tf)
            if tm:
                tx += float(tm.group(1))
                ty += float(tm.group(2)) if tm.group(2) is not None else 0.0
        if tag == "path":
            raw_d = node.attrib.get("d", "")
            if raw_d and cur_fill != "none":
                rel_d = encode_ultra_int_path(raw_d, scale=coord_scale, tx=tx, ty=ty, flat_tol=flat_tol, smooth_tol=smooth_tol)
                if rel_d and len(rel_d) >= 4:
                    items.append([_hex_to_rgb(cur_fill), rel_d, len(rel_d)])
        for child in node:
            walk(child, cur_fill, tx, ty)

    walk(root, "#000000", 0.0, 0.0)

    if merge_de_thresh > 0 and len(items) > 1:
        uniq = {}
        for rgb, _, weight in items:
            uniq[rgb] = uniq.get(rgb, 0) + weight
        sorted_cols = sorted(uniq.keys(), key=lambda c: -uniq[c])
        arr = np.array(sorted_cols, dtype=np.uint8).reshape(-1, 1, 3)
        labs = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
        labs[:, 0] *= 100.0 / 255.0; labs[:, 1] -= 128.0; labs[:, 2] -= 128.0
        reps, mapping = [], {}
        for col, lab in zip(sorted_cols, labs):
            matched = None
            for r_col, r_lab in reps:
                if float(np.linalg.norm(lab - r_lab)) <= merge_de_thresh:
                    matched = r_col; break
            if matched is None:
                reps.append((col, lab)); mapping[col] = col
            else:
                mapping[col] = matched
        for it in items:
            it[0] = mapping[it[0]]

    buckets: dict[tuple[int, int, int], list[str]] = {}
    for rgb, d, _ in items:
        buckets.setdefault(rgb, []).append(d)
    body = []
    for rgb, ds in buckets.items():
        merged = encode_ultra_int_path("".join(ds), scale=1.0, flat_tol=0.0, smooth_tol=0)
        body.append(f'<path fill="{_short_hex(*rgb)}" d="{merged}"/>')
    nw, nh = int(round(vb_w * coord_scale)), int(round(vb_h * coord_scale))
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{disp_w}" height="{disp_h}" '
        f'viewBox="0 0 {nw} {nh}">{"".join(body)}</svg>'
    ), len(body)


def main():
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 708, "height": 390})

        def render(svg_s: str, w: int, h: int, bg: str = "transparent") -> np.ndarray:
            pg.set_viewport_size({"width": w, "height": h})
            b64 = base64.b64encode(svg_s.encode("utf-8")).decode("ascii")
            pg.set_content(
                f'<html><body style="margin:0;background:{bg};">'
                f'<img src="data:image/svg+xml;base64,{b64}" width="{w}" height="{h}" style="display:block;"/>'
                f'</body></html>'
            )
            return np.asarray(Image.open(io.BytesIO(pg.screenshot(omit_background=(bg == "transparent")))).convert("RGBA"))

        for spec in FRAMES:
            stem = spec["stem"]
            src = np.asarray(Image.open(spec["src_path"]).convert("RGBA"), dtype=np.uint8)
            H, W = src.shape[:2]
            x0, y0, x1, y1 = spec["text_box"]
            spans = detect_line_yspans(src[y0:y1, x0:x1, 3], y0, len(spec["lines"]))
            sz, _ = fit_best_font_size(src[:, :, 3], spec["lines"][0], spans[0][0], spans[0][1], x0, x1, spec["font_path"], spec["size_range"])
            pl = []
            for ls, (ly0, ly1) in zip(spec["lines"], spans):
                pl.extend(locate_line_glyphs(src[:, :, 3], ls, ly0, ly1, x0, x1, spec["font_path"], sz))

            # Compare ultra text tolerances
            txt_a = build_ultra_text(spec["font_path"], spec["font_index"], sz, pl, "#000000", coord_mult=4, flat_tol=0.55)
            txt_b = build_ultra_text(spec["font_path"], spec["font_index"], sz, pl, "#000000", coord_mult=3, flat_tol=0.65)
            print(f"\n=== {stem} | txt(cm4)={len(txt_a)/1024:.2f}KB, txt(cm3)={len(txt_b)/1024:.2f}KB ===")

            gfx = erase_text_for_graphics(src, spec["text_box"])
            up2 = upscale_rgba_premul(gfx, 2)
            H2, W2 = up2.shape[:2]
            a2 = up2[:, :, 3]
            rgb2 = edge_bleed_rgb(up2, solid_thresh=145, max_dist=10.0)
            luma2 = lab_luma_denoise(rgb2, passes=1, d=5, luma_sigma=14.0, sigma_space=2.5)
            luma2_s = lab_luma_denoise(rgb2, passes=2, d=7, luma_sigma=18.0, sigma_space=3.0)

            cands = (
                [
                    ("U1_detail_ld24", luma2, 6, 24, 6, 1.5, 4.5, 0.85, txt_a),
                    ("U2_sweet_ld30", luma2, 5, 30, 7, 1.8, 5.5, 1.0, txt_a),
                    ("U3_tight_ld36", luma2_s, 5, 36, 8, 2.0, 6.5, 1.2, txt_b),
                ]
                if stem == "willow_swallow_ring"
                else [
                    ("U1_detail_ld24", luma2, 6, 24, 6, 1.5, 4.5, 0.85, txt_a),
                    ("U2_sweet_ld30", luma2, 5, 30, 7, 1.8, 5.5, 1.0, txt_a),
                    ("U3_tight_ld38", luma2_s, 5, 38, 9, 2.1, 6.5, 1.2, txt_b),
                ]
            )

            rendered_strips = []
            for name, irgb, cp, ld, fs, simp, mde, ftol, tsvg in cands:
                raw = run_vtracer_raw(
                    make_rgba_input(irgb, a2, 115),
                    dict(mode="spline", hierarchical="cutout", color_precision=cp, layer_difference=ld,
                         filter_speckle=fs, max_colors=None, simplify=simp, path_precision=1, optimize=2),
                )
                gfx_svg, n_p = compress_gfx_ultra(raw, W2, H2, W, H, coord_scale=1.0, merge_de_thresh=mde, flat_tol=ftol, smooth_tol=1)
                full_svg = gfx_svg.replace("</svg>", f'<g transform="scale(2)">{tsvg}</g></svg>', 1)
                r = render(full_svg, W, H)
                m = evaluate_on_foreground(src, r)
                tpsnr = eval_text_box_psnr(src, r, spec["text_box"])
                tot_b = len(full_svg.encode())
                gfx_b = len(gfx_svg.encode())
                gz_b = len(gzip.compress(full_svg.encode(), compresslevel=9))
                print(
                    f"  {name:15s} | tot={tot_b/1024:5.1f}KB (图{gfx_b/1024:4.1f}+字{(tot_b-gfx_b)/1024:3.1f}) "
                    f"gz={gz_b/1024:4.1f}KB | {n_p:3d}p | PSNR {m['psnr']:5.2f} | FG {m['fg_psnr']:5.2f} | "
                    f"文字 {tpsnr:5.2f} | dE {m['dE']:4.2f} | dCh {m['accent_dchroma']:4.1f}"
                )
                r2x = Image.fromarray(render(full_svg, W * 2, H * 2, bg="#ffffff")[:, :, :3])
                rendered_strips.append((name, tot_b / 1024.0, m["psnr"], m["dE"], r2x))

            # Render 4-up visual inspection grid (Original vs U1 vs U2 vs U3) at 2x magnification!
            orig_rgb = Image.alpha_composite(
                Image.new("RGBA", (W, H), (255, 255, 255, 255)),
                Image.open(spec["src_path"]).convert("RGBA"),
            ).convert("RGB").resize((W * 2, H * 2), Image.Resampling.BICUBIC)
            bx = (350, 70, 950, 580) if stem == "willow_swallow_ring" else (50, 220, 810, 680)
            crops = [("原图 PNG (2×)", orig_rgb.crop(bx), (240, 244, 250))]
            for name, kb, psnr, de, r2x in rendered_strips:
                crops.append((f"{name}: {kb:.1f}KB · {psnr:.2f}dB · ΔE{de:.1f}", r2x.crop(bx), (95, 225, 240)))

            cw, ch = crops[0][1].size
            bar, gap = 36, 6
            grid = Image.new("RGB", (cw * len(crops) + gap * (len(crops) - 1), ch + bar), (22, 26, 34))
            dr = ImageDraw.Draw(grid)
            fnt = ImageFont.truetype(r"C:\Windows\Fonts\msyhbd.ttc", 14)
            for idx, (lbl, im, col) in enumerate(crops):
                ox = idx * (cw + gap)
                dr.text((ox + 8, 9), lbl, fill=col, font=fnt)
                grid.paste(im, (ox, bar))
            grid.save(OUT_DIR / f"inspect_ultra_cands_{stem}.png")

        b.close()


if __name__ == "__main__":
    main()
