#!/usr/bin/env python
"""Set every delivered SVG's width/height to 2048 (viewBox stays 0 0 1200 1200)."""
import glob, os, re, json

SVG_DIR = r'E:/docer-res/_work_vtracer_400/svg'
REPORT = r'E:/docer-res/_work_vtracer_400/report.json'

changed = 0
for p in sorted(glob.glob(os.path.join(SVG_DIR, '*.svg'))):
    s = open(p, encoding='utf-8').read()
    m = re.search(r'<svg\b[^>]*>', s)
    tag = m.group(0)
    new = re.sub(r'\bwidth="[^"]+"', 'width="2048"', tag, count=1)
    new = re.sub(r'\bheight="[^"]+"', 'height="2048"', new, count=1)
    if new != tag:
        s = s[:m.start()] + new + s[m.end():]
        open(p, 'w', encoding='utf-8').write(s)
        changed += 1

data = json.load(open(REPORT, encoding='utf-8'))
data['summary']['svg_viewport'] = '2048x2048'
json.dump(data, open(REPORT, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
print('updated', changed, 'SVGs to 2048x2048')
