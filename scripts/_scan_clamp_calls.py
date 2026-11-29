import os
import re

root = r"C:\Users\6700XT\.pi\agent\install\releases\1.6.0\node_modules\@earendil-works\pi-coding-agent\dist\bundle\chunks"
for fn in os.listdir(root):
    p = os.path.join(root, fn)
    try:
        s = open(p, encoding="utf-8", errors="replace").read()
    except Exception:
        continue
    for m in re.finditer(r"clampMaxTokensToContext\(", s):
        if m.start() < 3000:
            continue
        print(fn, m.start(), s[max(0, m.start() - 260):m.start() + 240].replace("\n", " ")[:500])
