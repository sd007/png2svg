#!/usr/bin/env python
"""Generate interactive drag-to-compare HTML for the 20-logo VTracer 1.0 Pro benchmark."""
import base64
import gzip
import io
import json
import os

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
SRC_DIR = r'E:\docer-res\国际版AI素材库-logo-入库版\LogoPNG'
METRICS_PATH = os.path.join(HERE, 'metrics.json')
OUT_HTML = os.path.join(HERE, 'compare_tool_pro20.html')


def b64_file(path: str, mime: str) -> str:
    with open(path, 'rb') as fh:
        return f'data:{mime};base64,' + base64.b64encode(fh.read()).decode('ascii')


def b64_gzip_file(path: str) -> str:
    with open(path, 'rb') as fh:
        raw = fh.read()
    gz = gzip.compress(raw, compresslevel=9)
    return base64.b64encode(gz).decode('ascii')


def b64_lossless_webp(png_path: str) -> str:
    buf = io.BytesIO()
    with Image.open(png_path) as im:
        im.convert('RGBA').save(buf, format='WEBP', lossless=True, method=4)
    return 'data:image/webp;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def b64_thumb(thumb_path: str, fallback_png: str) -> str:
    if os.path.exists(thumb_path):
        return b64_file(thumb_path, 'image/png')
    buf = io.BytesIO()
    with Image.open(fallback_png) as im:
        im.convert('RGBA').thumbnail((128, 128), Image.Resampling.LANCZOS)
        im.save(buf, format='PNG', optimize=True)
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def main():
    data = json.load(open(METRICS_PATH, encoding='utf-8'))
    summary = data['summary']
    rows = data['results']

    items = []
    for r in rows:
        stem = r['stem']
        pro_svg_path = os.path.join(HERE, 'svg', stem + '.svg')
        lite_svg_path = os.path.join(HERE, 'svg_lite', stem + '.svg')
        old_svg_path = os.path.join(WORK, 'svg', stem + '.svg')
        thumb_path = os.path.join(WORK, 'thumbs', stem + '.png')
        src_png_path = os.path.join(SRC_DIR, r['name'])
        if not os.path.exists(src_png_path):
            src_png_path = os.path.join(WORK, 'source', r['name'])

        item = dict(
            index=r['index'],
            name=r['name'],
            stem=stem,
            tier=r['tier'],
            style=r['style'],
            strategy=r['strategy'],
            psnr=r['psnr'],
            old_psnr=r['old_psnr'],
            delta_psnr=r['delta_psnr'],
            ssim=r['ssim'],
            old_ssim=r['old_ssim'],
            delta_ssim=r['delta_ssim'],
            edge_psnr=r['edge_psnr'],
            old_edge_psnr=r['old_edge_psnr'],
            delta_edge=r['delta_edge'],
            mae=r['mae'],
            old_mae=r['old_mae'],
            dE=r.get('dE', 0.0),
            old_dE=r.get('old_dE', 0.0),
            accent_dchroma=r.get('accent_dchroma', 0.0),
            sat_drop_pct=r.get('sat_drop_pct', 0.0),
            iou=r['iou'],
            old_iou=r['old_iou'],
            svg_kb=r['svg_kb'],
            old_kb=r['old_kb'],
            paths=r['paths'],
            old_paths=r['old_paths'],
            grads=r['grads'],
            elapsed_s=r['elapsed_s'],
            # 2K Sweet-Spot Compact Tier
            lite_strategy=r.get('lite_strategy', ''),
            lite_psnr=r.get('lite_psnr', 0.0),
            lite_ssim=r.get('lite_ssim', 0.0),
            lite_edge_psnr=r.get('lite_edge_psnr', 0.0),
            lite_mae=r.get('lite_mae', 0.0),
            lite_iou=r.get('lite_iou', 0.0),
            lite_dE=r.get('lite_dE', 0.0),
            lite_accent_dchroma=r.get('lite_accent_dchroma', 0.0),
            lite_kb=r.get('lite_kb', 0.0),
            lite_paths=r.get('lite_paths', 0),
            lite_grads=r.get('lite_grads', 0),
            lite_save_pct=r.get('lite_save_pct', 0.0),
            svg_gz=b64_gzip_file(pro_svg_path),
            lite_svg_gz=b64_gzip_file(lite_svg_path),
            old_svg_gz=b64_gzip_file(old_svg_path),
            thumb=b64_thumb(thumb_path, src_png_path),
            src=b64_lossless_webp(src_png_path),
        )
        items.append(item)

    data_json = json.dumps(items, ensure_ascii=False)
    tiers = ['全部'] + list(dict.fromkeys(r['tier'] for r in rows))
    tiers_json = json.dumps(tiers, ensure_ascii=False)

    stat = (
        f'20张 · 高保真 {summary["psnr_mean"]}dB ({summary["svg_kb_mean"]}KB) · '
        f'轻量版 {summary.get("lite_psnr_mean",0)}dB ({summary.get("lite_kb_mean",0)}KB, -{summary.get("lite_save_pct_mean",0)}%)'
    )

    html_txt = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>VTracer 1.0 Pro（路线A）20张多风格测试对比 · 拖动查看差异</title>
<style>
:root{
  --bg:#0f1115; --panel:#181b22; --panel2:#22262f; --line:#333946;
  --text:#e8eaed; --muted:#9aa0ab; --accent:#5b8cff; --green:#6fcf97; --orange:#ff8a5b; --purple:#bb86fc;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font-family:system-ui,"Microsoft YaHei","Segoe UI",sans-serif;height:100vh;display:flex;flex-direction:column;overflow:hidden}
header{display:flex;align-items:center;gap:10px;padding:9px 14px;background:var(--panel);border-bottom:1px solid var(--line);flex:none;flex-wrap:nowrap;overflow-x:auto}
header h1{font-size:14px;margin:0;font-weight:700;white-space:nowrap;display:flex;align-items:center;gap:6px}
header .badge{background:rgba(91,140,255,.18);color:var(--accent);border:1px solid rgba(91,140,255,.4);border-radius:6px;padding:2px 6px;font-size:11px;font-weight:600}
header .stat{font-size:11.5px;color:var(--muted);white-space:nowrap}
header .spacer{flex:1;min-width:8px}
.btn-group{display:flex;background:var(--panel2);border:1px solid var(--line);border-radius:8px;overflow:hidden;flex:none}
.seg-btn{background:transparent;color:var(--muted);border:none;padding:5px 10px;font-size:12px;cursor:pointer;transition:.15s;white-space:nowrap}
.seg-btn.active{background:var(--accent);color:#fff;font-weight:600}
.seg-btn:hover:not(.active){color:var(--text)}
.nav-btn{background:var(--panel2);color:var(--text);border:1px solid var(--line);border-radius:8px;padding:5px 9px;font-size:12px;cursor:pointer;transition:.15s;white-space:nowrap;flex:none}
.nav-btn:hover:not(:disabled){border-color:var(--accent);color:var(--accent)}
.idx{font-size:13px;color:var(--muted);min-width:68px;text-align:center}
.idx b{color:var(--text);font-size:15px}
main{flex:1;display:flex;min-height:0}
/* sidebar */
aside{width:280px;background:var(--panel);border-right:1px solid var(--line);display:flex;flex-direction:column;flex:none}
aside .top{padding:10px 12px;border-bottom:1px solid var(--line);display:flex;flex-direction:column;gap:8px}
aside input{width:100%;background:var(--panel2);border:1px solid var(--line);color:var(--text);border-radius:8px;padding:7px 10px;font-size:12px;outline:none}
aside input:focus{border-color:var(--accent)}
.tiers{display:flex;flex-wrap:wrap;gap:5px}
.tier-pill{background:var(--panel2);border:1px solid var(--line);color:var(--muted);border-radius:999px;padding:3px 8px;font-size:11px;cursor:pointer;transition:.12s}
.tier-pill.active{background:rgba(91,140,255,.22);border-color:var(--accent);color:#fff}
aside .list{overflow-y:auto;flex:1;padding:6px}
.item{display:flex;align-items:center;gap:9px;padding:7px 8px;border-radius:8px;cursor:pointer;border:1px solid transparent;transition:.12s;margin-bottom:2px}
.item:hover{background:var(--panel2)}
.item.active{background:#23304a;border-color:var(--accent)}
.item img{width:40px;height:40px;border-radius:6px;flex:none;background:#fff;object-fit:contain}
.item .info{min-width:0;flex:1}
.item .row1{display:flex;align-items:center;justify-content:space-between;gap:6px}
.item .nm{font-size:12px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.item .tbadge{font-size:10px;padding:1px 5px;border-radius:4px;background:rgba(255,255,255,.07);color:var(--muted);flex:none}
.item .ps{font-size:11px;color:var(--muted);margin-top:2px;display:flex;gap:6px;align-items:center}
.hi{color:var(--green)}.lo{color:var(--orange)}.pu{color:var(--purple)}
/* stage */
.stage{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:14px 18px;min-width:0;overflow:hidden}
.viewport-wrap{position:relative;width:min(68vh,840px);aspect-ratio:1/1;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:#1a1d24;box-shadow:0 18px 50px rgba(0,0,0,.45)}
.viewport{position:relative;width:100%;height:100%;user-select:none;touch-action:none;cursor:ew-resize}
.viewport::before{content:"";position:absolute;inset:0;
  background:repeating-conic-gradient(#2a2e37 0% 25%,#20242c 0% 50%) 0 0/24px 24px;z-index:0}
.viewport.bg-white::before{background:#ffffff}
.viewport.bg-dark::before{background:#12141a}
.layer-box{position:absolute;inset:0;transform-origin:50% 50%;transition:transform .12s ease-out}
.viewport img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;pointer-events:none}
#leftLayer{z-index:1}
#rightLayer{z-index:2;clip-path:inset(0 0 0 50%)}
#divider{position:absolute;top:0;bottom:0;left:50%;width:2px;background:#fff;z-index:5;pointer-events:none;
  box-shadow:0 0 0 1px rgba(0,0,0,.35),0 0 12px rgba(0,0,0,.5)}
#handle{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);width:42px;height:42px;border-radius:50%;
  background:#fff;color:#111;z-index:6;pointer-events:none;display:flex;align-items:center;justify-content:center;
  box-shadow:0 2px 12px rgba(0,0,0,.45);font-size:13px;font-weight:700;letter-spacing:1px}
.tag{position:absolute;top:12px;z-index:7;background:rgba(18,20,26,.82);color:#fff;padding:5px 10px;border-radius:7px;font-size:12px;backdrop-filter:blur(4px);pointer-events:none;border:1px solid rgba(255,255,255,.1)}
.tag.left{left:12px}.tag.right{right:12px}
.toolbar{display:flex;gap:8px;margin-top:10px;align-items:center;flex-wrap:wrap;justify-content:center}
.metrics{display:flex;gap:8px;margin-top:10px;flex-wrap:wrap;justify-content:center;max-width:960px}
.m{background:var(--panel);border:1px solid var(--line);border-radius:9px;padding:7px 12px;text-align:center;min-width:94px}
.m .k{font-size:10px;color:var(--muted)}
.m .v{font-size:14px;font-weight:700;margin-top:2px}
.m .sub{font-size:10px;color:var(--muted);margin-top:1px}
.hint{font-size:11px;color:var(--muted);margin-top:8px}
kbd{background:var(--panel2);border:1px solid var(--line);border-radius:4px;padding:1px 5px;font-size:11px}
</style>
</head>
<body>
<header>
  <h1>VTracer 1.0 Pro <span class="badge">路线 A · 20张评测</span></h1>
  <span class="stat">__STATS__</span>
  <span class="spacer"></span>
  <div class="btn-group" id="modeGroup">
    <button class="seg-btn active" data-mode="src_hq">原图 ↔ 高保真</button>
    <button class="seg-btn" data-mode="src_lite">原图 ↔ 轻量版</button>
    <button class="seg-btn" data-mode="hq_lite">高保真 ↔ 轻量版</button>
    <button class="seg-btn" data-mode="old_hq">旧版 ↔ 高保真</button>
  </div>
  <button class="nav-btn" id="prevBtn">← 上一张</button>
  <span class="idx"><b id="curIdx">1</b> / <span id="total">20</span></span>
  <button class="nav-btn" id="nextBtn">下一张 →</button>
</header>
<main>
  <aside>
    <div class="top">
      <input id="search" placeholder="搜索名称 / 策略..." autocomplete="off">
      <div class="tiers" id="tiers"></div>
    </div>
    <div class="list" id="list"></div>
  </aside>
  <div class="stage">
    <div class="viewport-wrap">
      <div class="viewport" id="viewport">
        <div class="layer-box" id="leftBox"><img id="leftLayer" alt="Left"></div>
        <div class="layer-box" id="rightBox"><img id="rightLayer" alt="Right"></div>
        <div id="divider"></div>
        <div id="handle"><span>◀▶</span></div>
        <div class="tag left" id="tagLeft">前 · 原始 PNG</div>
        <div class="tag right" id="tagRight">后 · VTracer 1.0 Pro SVG</div>
      </div>
    </div>
    <div class="toolbar">
      <div class="btn-group" id="zoomGroup">
        <button class="seg-btn active" data-zoom="1">1× 适应</button>
        <button class="seg-btn" data-zoom="2">2× 细节</button>
        <button class="seg-btn" data-zoom="3.5">3.5× 像素级</button>
      </div>
      <div class="btn-group" id="bgGroup">
        <button class="seg-btn active" data-bg="checker">棋盘透明底</button>
        <button class="seg-btn" data-bg="white">纯白底</button>
        <button class="seg-btn" data-bg="dark">深黑底</button>
      </div>
      <button class="nav-btn" id="resetPanBtn" style="display:none">重置视角</button>
    </div>
    <div class="metrics" id="metrics"></div>
    <div class="hint">拖动中间手柄对比差异 · 放大后按住 <kbd>Shift</kbd>+拖动（或右键拖动）可平移观察任意局部 · 键盘 <kbd>←</kbd> <kbd>→</kbd> 切图 · <kbd>Space</kbd> 切换原图/旧版对照</div>
  </div>
</main>
<script>
const DATA = __DATA__;
const TIERS = __TIERS__;
let cur = 0;
let cmpMode = 'src_hq'; // 'src_hq' | 'src_lite' | 'hq_lite' | 'old_hq'
const MODES = ['src_hq', 'src_lite', 'hq_lite', 'old_hq'];
let activeTier = '全部';
let splitPct = 50;
let zoom = 1;
let panX = 0, panY = 0;

const $ = id => document.getElementById(id);
const listEl = $('list');
const tiersEl = $('tiers');

function psnrCls(p){ return p >= 30 ? 'hi' : (p < 22 ? 'lo' : ''); }
function deltaFmt(d, digits=2){
  const s = (d > 0 ? '+' : '') + Number(d).toFixed(digits);
  const c = d > 0.01 ? 'hi' : (d < -0.01 ? 'lo' : '');
  return `<span class="${c}">${s}</span>`;
}

function renderTiers(){
  tiersEl.innerHTML = '';
  TIERS.forEach(t => {
    const b = document.createElement('button');
    b.className = 'tier-pill' + (t === activeTier ? ' active' : '');
    b.textContent = t;
    b.onclick = () => { activeTier = t; renderTiers(); renderList($('search').value); };
    tiersEl.appendChild(b);
  });
}

function renderList(filter){
  const q = (filter || '').trim().toLowerCase();
  listEl.innerHTML = '';
  DATA.forEach((it, i) => {
    if(activeTier !== '全部' && it.tier !== activeTier) return;
    if(q && !it.stem.toLowerCase().includes(q) && !it.strategy.toLowerCase().includes(q) && !it.tier.includes(q)) return;
    const el = document.createElement('div');
    el.className = 'item' + (i === cur ? ' active' : '');
    const gradTag = it.grads > 0 ? `<span class="pu">✦渐变×${it.grads}</span>` : '';
    el.innerHTML = `
      <img src="${it.thumb}" alt="">
      <div class="info">
        <div class="row1"><div class="nm">${it.index}. ${it.stem}</div><span class="tbadge">${it.tier}</span></div>
        <div class="ps"><span class="${psnrCls(it.psnr)}">${it.psnr} dB</span><span>(${deltaFmt(it.delta_psnr)})</span>${gradTag}</div>
      </div>`;
    el.onclick = () => select(i);
    listEl.appendChild(el);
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
  // Convert viewport-space splitPct to layer-box local coordinates so divider stays aligned even when zoomed/panned!
  const vp = $('viewport');
  const w = vp.clientWidth || 1;
  const xVp = (splitPct / 100) * w;
  const xLocal = (xVp - w / 2 - panX) / zoom + w / 2;
  const localPct = Math.max(0, Math.min(100, (xLocal / w) * 100));
  $('rightLayer').style.clipPath = `inset(0 0 0 ${localPct}%)`;
  $('divider').style.left = splitPct + '%';
  $('handle').style.left = splitPct + '%';
}

const svgUrlCache = new Map();
let layerToken = 0;

async function decodeGzipSvgUrl(cacheKey, b64){
  if(svgUrlCache.has(cacheKey)) return svgUrlCache.get(cacheKey);
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for(let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const ds = new DecompressionStream('gzip');
  const stream = new Blob([bytes]).stream().pipeThrough(ds);
  const ab = await new Response(stream).arrayBuffer();
  const url = URL.createObjectURL(new Blob([ab], {type: 'image/svg+xml'}));
  svgUrlCache.set(cacheKey, url);
  return url;
}

function renderMetrics(){
  const it = DATA[cur];
  const isLite = (cmpMode === 'src_lite' || cmpMode === 'hq_lite');
  if(isLite){
    const dPsnr = it.lite_psnr - it.psnr;
    const dEdge = it.lite_edge_psnr - it.edge_psnr;
    $('metrics').innerHTML = `
      <div class="m"><div class="k">轻量版体积 (省空间)</div><div class="v hi">${it.lite_kb} KB</div><div class="sub">高保真 ${it.svg_kb} KB (-${it.lite_save_pct}%)</div></div>
      <div class="m"><div class="k">轻量版 PSNR</div><div class="v ${psnrCls(it.lite_psnr)}">${it.lite_psnr} dB</div><div class="sub">高保真 ${it.psnr} (${deltaFmt(dPsnr)})</div></div>
      <div class="m"><div class="k">边缘保真 Edge</div><div class="v">${it.lite_edge_psnr} dB</div><div class="sub">高保真 ${it.edge_psnr} (${deltaFmt(dEdge)})</div></div>
      <div class="m"><div class="k">结构相似 SSIM</div><div class="v">${it.lite_ssim.toFixed(4)}</div><div class="sub">高保真 ${it.ssim.toFixed(4)}</div></div>
      <div class="m"><div class="k">色彩色差 ΔE</div><div class="v ${it.lite_dE<=5?'hi':''}">${it.lite_dE.toFixed(2)}</div><div class="sub">高保真 ${it.dE.toFixed(2)} · 彩度偏 ${it.lite_accent_dchroma.toFixed(1)}</div></div>
      <div class="m"><div class="k">轮廓 IoU</div><div class="v">${it.lite_iou.toFixed(4)}</div><div class="sub">MAE ${it.lite_mae} (高保真 ${it.mae})</div></div>
      <div class="m"><div class="k">合并路径 / 真渐变</div><div class="v">${it.lite_paths} / <span class="${it.lite_grads>0?'pu':''}">${it.lite_grads}</span></div><div class="sub">高保真 ${it.paths} 路径</div></div>
      <div class="m"><div class="k">轻量版策略</div><div class="v" style="font-size:12px">${it.lite_strategy}</div><div class="sub">${it.tier} · 2K矢量精简</div></div>`;
  } else {
    $('metrics').innerHTML = `
      <div class="m"><div class="k">PSNR (较旧版)</div><div class="v ${psnrCls(it.psnr)}">${it.psnr} dB</div><div class="sub">旧 ${it.old_psnr} (${deltaFmt(it.delta_psnr)})</div></div>
      <div class="m"><div class="k">边缘保真 Edge</div><div class="v">${it.edge_psnr} dB</div><div class="sub">旧 ${it.old_edge_psnr} (${deltaFmt(it.delta_edge)})</div></div>
      <div class="m"><div class="k">结构相似 SSIM</div><div class="v">${it.ssim.toFixed(4)}</div><div class="sub">旧 ${it.old_ssim.toFixed(4)} (${deltaFmt(it.delta_ssim,4)})</div></div>
      <div class="m"><div class="k">色彩色差 ΔE</div><div class="v ${it.dE<=5?'hi':''}">${it.dE.toFixed(2)}</div><div class="sub">旧 ${it.old_dE.toFixed(2)} · 彩度偏 ${it.accent_dchroma.toFixed(1)}</div></div>
      <div class="m"><div class="k">轮廓 IoU</div><div class="v">${it.iou.toFixed(4)}</div><div class="sub">MAE ${it.mae} (旧 ${it.old_mae})</div></div>
      <div class="m"><div class="k">SVG 体积 (可压至)</div><div class="v">${it.svg_kb} KB</div><div class="sub hi">轻量 ${it.lite_kb} KB (-${it.lite_save_pct}%)</div></div>
      <div class="m"><div class="k">路径 / 真渐变</div><div class="v">${it.paths} / <span class="${it.grads>0?'pu':''}">${it.grads}</span></div><div class="sub">轻量 ${it.lite_paths} 路径</div></div>
      <div class="m"><div class="k">自动路由策略</div><div class="v" style="font-size:12px">${it.strategy}</div><div class="sub">${it.tier} · ${it.elapsed_s}s</div></div>`;
  }
}

async function updateLayers(){
  const token = ++layerToken;
  const it = DATA[cur];
  renderMetrics();
  if(cmpMode === 'src_hq'){
    $('leftLayer').src = it.src;
    $('tagLeft').textContent = `前 · 原始 2K PNG · ${it.name}`;
    $('tagRight').textContent = `后 · 高保真 SVG (${it.psnr} dB · ${it.svg_kb} KB${it.grads>0?' · 真渐变':''})`;
    const proUrl = await decodeGzipSvgUrl('pro_' + it.stem, it.svg_gz);
    if(token !== layerToken) return;
    $('rightLayer').src = proUrl;
  } else if(cmpMode === 'src_lite'){
    $('leftLayer').src = it.src;
    $('tagLeft').textContent = `前 · 原始 2K PNG · ${it.name}`;
    $('tagRight').textContent = `后 · 轻量甜点 SVG (${it.lite_psnr} dB · ${it.lite_kb} KB · -${it.lite_save_pct}%)`;
    const liteUrl = await decodeGzipSvgUrl('lite_' + it.stem, it.lite_svg_gz);
    if(token !== layerToken) return;
    $('rightLayer').src = liteUrl;
  } else if(cmpMode === 'hq_lite'){
    $('tagLeft').textContent = `左 · 高保真 SVG (${it.psnr} dB · ${it.svg_kb} KB)`;
    $('tagRight').textContent = `右 · 轻量甜点 SVG (${it.lite_psnr} dB · ${it.lite_kb} KB · -${it.lite_save_pct}%)`;
    const [proUrl, liteUrl] = await Promise.all([
      decodeGzipSvgUrl('pro_' + it.stem, it.svg_gz),
      decodeGzipSvgUrl('lite_' + it.stem, it.lite_svg_gz),
    ]);
    if(token !== layerToken) return;
    $('leftLayer').src = proUrl;
    $('rightLayer').src = liteUrl;
  } else {
    $('tagLeft').textContent = `左 · 旧版优化 SVG (${it.old_psnr} dB · ${it.old_kb} KB)`;
    $('tagRight').textContent = `右 · 高保真 SVG (${it.psnr} dB · ${it.svg_kb} KB)`;
    const [oldUrl, proUrl] = await Promise.all([
      decodeGzipSvgUrl('old_' + it.stem, it.old_svg_gz),
      decodeGzipSvgUrl('pro_' + it.stem, it.svg_gz),
    ]);
    if(token !== layerToken) return;
    $('leftLayer').src = oldUrl;
    $('rightLayer').src = proUrl;
  }
}

function select(i){
  cur = (i + DATA.length) % DATA.length;
  $('curIdx').textContent = cur + 1;
  zoom = 1; panX = 0; panY = 0; splitPct = 50;
  document.querySelectorAll('#zoomGroup .seg-btn').forEach(b => b.classList.toggle('active', Number(b.dataset.zoom) === 1));
  updateLayers();
  applyTransform();
  renderList($('search').value);
  const active = listEl.querySelector('.item.active');
  if(active) active.scrollIntoView({block:'nearest'});
}

// Drag divider OR Shift/Right-click pan when zoomed
const vp = $('viewport');
let dragMode = null; // 'split' | 'pan'
let lastX = 0, lastY = 0;

vp.addEventListener('contextmenu', e => e.preventDefault());
vp.addEventListener('pointerdown', e => {
  vp.setPointerCapture(e.pointerId);
  if((e.button === 2 || e.shiftKey) && zoom > 1){
    dragMode = 'pan';
    lastX = e.clientX; lastY = e.clientY;
    vp.style.cursor = 'grabbing';
  } else {
    dragMode = 'split';
    const r = vp.getBoundingClientRect();
    setSplit((e.clientX - r.left) / r.width * 100);
  }
});
vp.addEventListener('pointermove', e => {
  if(!dragMode) return;
  if(dragMode === 'pan'){
    panX += e.clientX - lastX;
    panY += e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    applyTransform();
  } else {
    const r = vp.getBoundingClientRect();
    setSplit((e.clientX - r.left) / r.width * 100);
  }
});
vp.addEventListener('pointerup', () => { dragMode = null; vp.style.cursor = 'ew-resize'; });
vp.addEventListener('pointercancel', () => { dragMode = null; vp.style.cursor = 'ew-resize'; });

// Controls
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
    vp.classList.remove('bg-white', 'bg-dark');
    if(btn.dataset.bg === 'white') vp.classList.add('bg-white');
    if(btn.dataset.bg === 'dark') vp.classList.add('bg-dark');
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
$('search').oninput = e => renderList(e.target.value);

document.addEventListener('keydown', e => {
  if(e.target.tagName === 'INPUT') return;
  if(e.key === 'ArrowLeft') select(cur - 1);
  if(e.key === 'ArrowRight') select(cur + 1);
  if(e.key === ' '){
    e.preventDefault();
    cmpMode = MODES[(MODES.indexOf(cmpMode) + 1) % MODES.length];
    document.querySelectorAll('#modeGroup .seg-btn').forEach(b => b.classList.toggle('active', b.dataset.mode === cmpMode));
    updateLayers();
  }
});

$('total').textContent = DATA.length;
renderTiers();
select(0);
</script>
</body>
</html>
'''

    html_txt = (
        html_txt
        .replace('__DATA__', data_json)
        .replace('__TIERS__', tiers_json)
        .replace('__STATS__', stat)
    )
    with open(OUT_HTML, 'w', encoding='utf-8') as fh:
        fh.write(html_txt)
    print(f'Saved {OUT_HTML} ({len(html_txt.encode("utf-8"))/1024/1024:.2f} MB)')


if __name__ == '__main__':
    main()
