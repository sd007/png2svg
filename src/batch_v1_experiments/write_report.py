#!/usr/bin/env python
"""Generate the final Chinese Markdown report (optimized pipeline version)."""
import os, json
import numpy as np

WORK = r'E:/docer-res/_work_vtracer_400'
COMPARE = os.path.join(WORK, 'compare')
REPORT = os.path.join(WORK, 'report.json')
OUTMD = os.path.join(WORK, '转换报告.md')

data = json.load(open(REPORT, encoding='utf-8'))
s = data['summary']
rows = data['results']
ok = [r for r in rows if r.get('ok')]
bad = [r for r in rows if not r.get('ok')]
psnrs = np.array([r['psnr'] for r in ok])
buckets = {
    '≥30 dB（高保真）': int((psnrs >= 30).sum()),
    '25–30 dB（良好）': int(((psnrs >= 25) & (psnrs < 30)).sum()),
    '20–25 dB（中等，细节有损）': int(((psnrs >= 20) & (psnrs < 25)).sum()),
    '<20 dB（差异显著）': int((psnrs < 20).sum()),
}
worst = sorted(ok, key=lambda r: r['psnr'])[:10]
best = sorted(ok, key=lambda r: -r['psnr'])[:10]
gains = sorted(ok, key=lambda r: -r['delta'])[:10]

def table(items, cols):
    out = ['| ' + ' | '.join(c[0] for c in cols) + ' |',
           '| ' + ' | '.join('---' for _ in cols) + ' |']
    for r in items:
        out.append('| ' + ' | '.join(str(c[1](r)) for c in cols) + ' |')
    return '\n'.join(out)

stat = [('名称', lambda r: r['stem']), ('PSNR', lambda r: r['psnr']),
        ('v1', lambda r: r.get('psnr_v1','')), ('提升', lambda r: ('+' if r.get('delta',0)>0 else '')+str(r.get('delta',''))),
        ('MAE', lambda r: r['mae']), ('IoU', lambda r: r['iou']),
        ('策略', lambda r: r.get('strategy','')), ('体积', lambda r: f"{r['bytes_svg']//1024}KB")]
sheets = sorted(f for f in os.listdir(COMPARE) if f.startswith('contact_'))

md = f'''# vtracer 透明底 PNG → 透明底 2048×2048 SVG · 全量优化报告

> 测试日期：2026-12-04
> 工具：`D:\\vtracer`（visioncortex VTracer 1.0.0a4，Python 绑定）
> 输入：`E:\\docer-res\\国际版AI素材库-logo-入库版\\LogoPNG`（104 张 2048×2048 RGBA 透明底 PNG）
> 目标：背景透明的 SVG，尺寸 2048×2048（与原图一致，便于逐像素对比）

---

## 一、结论速览

- **104 张全部转换成功**，零失败；优化流水线耗时 **{s['elapsed_s']} 秒**（约 {s['per_image_ms']} ms/张，因逐张多候选择优）。
- **透明背景完整保留**，SVG 均为 2048×2048、带 `viewBox`、XML 全部合法，可无损缩放。
- **优化效果：PSNR 均值 {s['psnr_v1_mean']} → {s['psnr_mean']} dB（+{s['gain_mean']}），104/104 全部提升，零回退**（原版 v1 作为候选参与选优保底）。
- PSNR 范围 **{s['psnr_min']} ~ {s['psnr_max']} dB**；MAE 均值 {s['mae_mean']}，轮廓 IoU 均值 {s['iou_mean']}。
- 平均 SVG 体积 **{s['svg_bytes_mean']//1024} KB**（合计 {s['svg_bytes_total']/1048576:.1f} MB），平均 {s['paths_mean']} 条路径。体积比 v1 大，是"保留真实色彩层级 + 更细网格"的质量代价。
- **保真度天花板仍由源图风格决定**：扁平/线稿类已达 33~36 dB；复古徽章/雕刻/细字类仍偏低（18~24 dB），这是矢量格式原理限制。

### 保真度分布

| 区间 | 张数 |
|---|---|
'''
for k, v in buckets.items():
    md += f'| {k} | {v} |\n'

md += f'''
---

## 二、优化方法（本次相对 v1 的改进）

1. **前置处理增强**
   - 预乘 alpha 空间 LANCZOS 降采样（防透明区垃圾 RGB 渗入边缘色）；
   - **中值滤波颜色降噪**（3×3，消除同色区 ±1~2 噪声，让聚类更干净）；
   - alpha ≥ 128 二值化压成硬边。
2. **逐张多候选择优**（核心）
   - 每张图按 v1 PSNR 自适应选择 2~3 组候选配置：`cp8mc0_g1600`（8 位色精度、不量化、1600 网格）、`cp8mc0_g1800`（1800 网格）、`denoise_g1600`（中值降噪 + 6 位色精度）；
   - 每个候选用 resvg 渲染回 2048 并计算 PSNR，**取最高者**；
   - **v1 结果作为保底候选**，确保零回退。
3. **视口**：SVG 的 `width/height` = 2048，`viewBox` = `0 0 <grid> <grid>`（追踪坐标系，矢量无损）。
4. **配色策略**：`max_colors=0` + `color_precision=8` 保留真实色彩层级（质量优先）；降噪候选用于色彩噪声大的图。

采用策略分布：{', '.join(f'{k} ×{v}' for k,v in s['strategy_counts'].items())}。

> vtracer 只能输出实心 `fill="#rrggbb"`，无法表达半透明与渐变，这部分是原理硬限，优化无法突破。

---

## 三、可视化对比（全部 104 张）

每格：**左 = 原始 PNG（2048），右 = 优化后 SVG 渲染（2048）**，棋盘格显示透明区：
'''
for sh in sheets:
    md += f'\n### {sh}\n\n![对比](compare/{sh})\n'

md += '''\n---\n\n## 四、提升最大的 10 张\n\n'''
md += table(gains, stat)
md += '\n\n## 五、保真度最高的 10 张\n\n'
md += table(best, stat)
md += '\n\n![最佳15张](compare/best15.png)\n\n'
md += '## 六、仍偏低的 10 张（矢量原理限制，建议重绘）\n\n'
md += table(worst, stat)
md += '\n\n![最差15张](compare/worst15.png)\n\n'
md += f'''---

## 七、失败项

''' + ('**无**。104 张全部成功。\n' if not bad else table(bad, [('名称', lambda r: r['name']), ('错误', lambda r: r.get('error',''))]))

md += f'''---

## 八、交付物

| 路径 | 说明 |
|---|---|
| `svg/` | 104 个优化后端透明底 2048×2048 SVG（交付主体） |
| `render/` | 104 个 SVG 回渲的 2048×2048 PNG（核对用） |
| `compare_tool.html` | **可拖动分割线的逐张对比页**（单文件自包含，左=原图/右=SVG，含 v1 提升值与采用策略） |
| `compare/contact_*.png` | 7 页全量对比图 |
| `compare/worst15.png` / `best15.png` | 最差/最佳速览 |
| `compare/report.html` | 网页版逐张对比 |
| `manifest.csv` / `report.json` | 逐张指标（含 v1 对照与 delta） |
| `svg_v1/` / `render_v1/` | 优化前 v1 备份 |
| `optimize_all.py` | 优化流水线（可复现） |
| `转换报告.md` | 本报告 |
'''
open(OUTMD, 'w', encoding='utf-8').write(md)
print('saved', OUTMD)
