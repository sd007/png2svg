#!/usr/bin/env python
"""Generate the interactive drag-to-compare frontend (single HTML file)."""
import os, csv, json, html, base64

WORK = r'E:/docer-res/_work_vtracer_400'
MANIFEST = os.path.join(WORK, 'manifest.csv')
REPORT = os.path.join(WORK, 'report.json')
OUT = os.path.join(WORK, 'compare_tool.html')

with open(MANIFEST, encoding='utf-8-sig') as fh:
    rows = list(csv.DictReader(fh))
with open(REPORT, encoding='utf-8') as fh:
    summary = json.load(fh)['summary']

# only successful rows
rows = [r for r in rows if str(r.get('ok')) == 'True']
# JS data: embed each SVG as a self-contained data URI so it renders regardless
# of the static server's MIME configuration (Python http.server sends image/svg,
# which Chromium refuses to paint; data:image/svg+xml;base64 works everywhere).
items = []
for r in rows:
    svg_path = os.path.join(WORK, 'svg', r['stem'] + '.svg')
    with open(svg_path, 'rb') as fh:
        b64 = base64.b64encode(fh.read()).decode('ascii')
    items.append(dict(name=r['name'], stem=r['stem'], psnr=r['psnr'], mae=r['mae'],
                      iou=r['iou'], size=r['bytes_svg'], paths=r['paths'],
                      strategy=r.get('strategy',''), delta=r.get('delta',0),
                      psnr_v1=r.get('psnr_v1',''),
                      svg='data:image/svg+xml;base64,' + b64))
data_json = json.dumps(items, ensure_ascii=False)

html_txt = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>vtracer 逐张对比 · 拖动查看差异</title>
<style>
:root{
  --bg:#0f1115; --panel:#181b22; --panel2:#22262f; --line:#333946;
  --text:#e8eaed; --muted:#9aa0ab; --accent:#5b8cff; --accent2:#ff8a5b;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font-family:system-ui,"Microsoft YaHei","Segoe UI",sans-serif;height:100vh;display:flex;flex-direction:column;overflow:hidden}
header{display:flex;align-items:center;gap:14px;padding:12px 18px;background:var(--panel);border-bottom:1px solid var(--line);flex:none}
header h1{font-size:16px;margin:0;font-weight:600;white-space:nowrap}
header .stat{font-size:12px;color:var(--muted)}
header .spacer{flex:1}
.nav-btn{background:var(--panel2);color:var(--text);border:1px solid var(--line);border-radius:8px;padding:7px 12px;font-size:13px;cursor:pointer;transition:.15s}
.nav-btn:hover:not(:disabled){border-color:var(--accent);color:var(--accent)}
.nav-btn:disabled{opacity:.35;cursor:not-allowed}
.idx{font-size:13px;color:var(--muted);min-width:90px;text-align:center}
.idx b{color:var(--text);font-size:15px}
main{flex:1;display:flex;min-height:0}
/* sidebar */
aside{width:248px;background:var(--panel);border-right:1px solid var(--line);display:flex;flex-direction:column;flex:none}
aside .top{padding:12px;border-bottom:1px solid var(--line)}
aside input{width:100%;background:var(--panel2);border:1px solid var(--line);color:var(--text);border-radius:8px;padding:8px 10px;font-size:13px;outline:none}
aside input:focus{border-color:var(--accent)}
aside .list{overflow-y:auto;flex:1;padding:6px}
.item{display:flex;align-items:center;gap:9px;padding:6px;border-radius:8px;cursor:pointer;border:1px solid transparent;transition:.12s}
.item:hover{background:var(--panel2)}
.item.active{background:#23304a;border-color:var(--accent)}
.item img{width:38px;height:38px;border-radius:6px;flex:none;image-rendering:auto;background:#fff}
.item .info{min-width:0;flex:1}
.item .nm{font-size:12px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.item .ps{font-size:11px;color:var(--muted)}
.ps.hi{color:#6fcf97}.ps.lo{color:#ff8a5b}
/* stage */
.stage{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:16px;min-width:0}
.viewport{position:relative;width:min(72vh,900px);aspect-ratio:1/1;user-select:none;touch-action:none;cursor:ew-resize;
  border:1px solid var(--line);border-radius:10px;overflow:hidden;background:#1a1d24;
  box-shadow:0 18px 50px rgba(0,0,0,.45)}
.viewport img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;pointer-events:none}
/* checkerboard behind images to show transparency */
.viewport::before{content:"";position:absolute;inset:0;
  background:repeating-conic-gradient(#2a2e37 0% 25%,#20242c 0% 50%) 0 0/24px 24px;z-index:0}
#pngLayer{z-index:1}
#svgLayer{z-index:2;clip-path:inset(0 0 0 50%)}
#divider{position:absolute;top:0;bottom:0;left:50%;width:2px;background:#fff;z-index:5;pointer-events:none;
  box-shadow:0 0 0 1px rgba(0,0,0,.35),0 0 12px rgba(0,0,0,.5)}
#handle{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);width:44px;height:44px;border-radius:50%;
  background:#fff;color:#111;z-index:6;pointer-events:none;display:flex;align-items:center;justify-content:center;
  box-shadow:0 2px 12px rgba(0,0,0,.4);font-size:18px;font-weight:700;letter-spacing:-2px}
.tag{position:absolute;top:14px;z-index:7;background:rgba(20,22,28,.78);color:#fff;padding:5px 10px;border-radius:7px;font-size:12px;backdrop-filter:blur(4px);pointer-events:none}
.tag.left{left:14px}.tag.right{right:14px}
.metrics{display:flex;gap:10px;margin-top:14px;flex-wrap:wrap;justify-content:center}
.m{background:var(--panel);border:1px solid var(--line);border-radius:9px;padding:8px 14px;text-align:center;min-width:96px}
.m .k{font-size:11px;color:var(--muted)}
.m .v{font-size:15px;font-weight:600;margin-top:2px}
.hint{font-size:11px;color:var(--muted);margin-top:10px}
kbd{background:var(--panel2);border:1px solid var(--line);border-radius:4px;padding:1px 5px;font-size:11px}
</style>
</head>
<body>
<header>
  <h1>vtracer 逐张对比</h1>
  <span class="stat">__STATS__</span>
  <span class="spacer"></span>
  <button class="nav-btn" id="prevBtn">← 上一张</button>
  <span class="idx"><b id="curIdx">1</b> / <span id="total">104</span></span>
  <button class="nav-btn" id="nextBtn">下一张 →</button>
</header>
<main>
  <aside>
    <div class="top"><input id="search" placeholder="搜索名称 / 按 PSNR 排序见下方" autocomplete="off"></div>
    <div class="list" id="list"></div>
  </aside>
  <div class="stage">
    <div class="viewport" id="viewport">
      <img id="svgLayer" alt="SVG">
      <img id="pngLayer" alt="PNG">
      <div id="divider"></div>
      <div id="handle"><span>‹›</span></div>
      <div class="tag left" id="tagLeft">前 · 原始 PNG</div>
      <div class="tag right" id="tagRight">后 · SVG (2048)</div>
    </div>
    <div class="metrics" id="metrics"></div>
    <div class="hint">拖动中间的圆形手柄查看差异 · 键盘 <kbd>←</kbd> <kbd>→</kbd> 切换 · 点击左侧列表跳转</div>
  </div>
</main>
<script>
const DATA = __DATA__;
let cur = 0;
const $ = id => document.getElementById(id);
const listEl = $('list');

function cls(psnr){ return psnr>=30?'hi':(psnr<22?'lo':''); }

function renderList(filter){
  const q = (filter||'').trim().toLowerCase();
  listEl.innerHTML = '';
  DATA.forEach((it,i)=>{
    if(q && !it.stem.toLowerCase().includes(q)) return;
    const el = document.createElement('div');
    el.className = 'item' + (i===cur?' active':'');
    el.innerHTML = `<img src="thumbs/${it.stem}.png" alt=""><div class="info"><div class="nm">${it.stem}</div><div class="ps ${cls(it.psnr)}">PSNR ${it.psnr} dB</div></div>`;
    el.onclick = ()=>{ select(i); };
    listEl.appendChild(el);
  });
}

function select(i){
  cur = (i + DATA.length) % DATA.length;
  const it = DATA[cur];
  $('svgLayer').src = it.svg;
  $('pngLayer').src = 'source/' + it.name;
  $('curIdx').textContent = cur + 1;
  $('tagLeft').textContent = '前 · 原始 PNG · ' + it.name;
  $('tagRight').textContent = '后 · SVG (2048×2048)';
  $('metrics').innerHTML = `
    <div class="m"><div class="k">PSNR</div><div class="v" style="color:${it.psnr>=30?'#6fcf97':(it.psnr<22?'#ff8a5b':'#e8eaed')}">${it.psnr} dB</div></div>
    <div class="m"><div class="k">较 v1 提升</div><div class="v" style="color:${it.delta>0?'#6fcf97':it.delta<0?'#ff8a5b':'#e8eaed'}">${it.delta>0?'+':''}${it.delta} dB</div></div>
    <div class="m"><div class="k">MAE</div><div class="v">${it.mae}</div></div>
    <div class="m"><div class="k">轮廓 IoU</div><div class="v">${it.iou}</div></div>
    <div class="m"><div class="k">SVG 体积</div><div class="v">${(it.size/1024).toFixed(1)} KB</div></div>
    <div class="m"><div class="k">路径数</div><div class="v">${it.paths}</div></div>
    <div class="m"><div class="k">采用策略</div><div class="v" style="font-size:12px">${it.strategy}</div></div>`;
  // reset divider
  setSplit(50);
  // highlight active item
  [...listEl.children].forEach((c,k)=>{ /* filtered index mapping handled below */ });
  renderList($('search').value);
  const active = listEl.querySelector('.item.active');
  if(active) active.scrollIntoView({block:'nearest'});
}

function setSplit(pct){
  pct = Math.max(0, Math.min(100, pct));
  $('svgLayer').style.clipPath = `inset(0 0 0 ${pct}%)`;
  $('divider').style.left = pct + '%';
  $('handle').style.left = pct + '%';
}

const vp = $('viewport');
let dragging = false;
function onMove(e){
  if(!dragging) return;
  const r = vp.getBoundingClientRect();
  const x = (e.touches ? e.touches[0].clientX : e.clientX) - r.left;
  setSplit(x / r.width * 100);
}
vp.addEventListener('pointerdown', e=>{ dragging=true; vp.setPointerCapture(e.pointerId); onMove(e); });
vp.addEventListener('pointermove', onMove);
vp.addEventListener('pointerup', ()=>dragging=false);
vp.addEventListener('pointercancel', ()=>dragging=false);

$('prevBtn').onclick = ()=>select(cur-1);
$('nextBtn').onclick = ()=>select(cur+1);
$('search').oninput = e=>renderList(e.target.value);
document.addEventListener('keydown', e=>{
  if(e.target.tagName==='INPUT') return;
  if(e.key==='ArrowLeft') select(cur-1);
  if(e.key==='ArrowRight') select(cur+1);
});

$('total').textContent = DATA.length;
renderList('');
select(0);
</script>
</body>
</html>
'''

stat = (f'{summary["total"]} 张 · 成功 {summary["success"]} · '
        f'SVG 2048×2048 · 透明底 · PSNR 均值 {summary["psnr_mean"]} dB')
html_txt = html_txt.replace('__DATA__', data_json).replace('__STATS__', stat)
with open(OUT, 'w', encoding='utf-8') as fh:
    fh.write(html_txt)
print('saved', OUT, 'size', len(html_txt))
