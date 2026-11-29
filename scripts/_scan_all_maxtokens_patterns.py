import os
import re
from collections import Counter

root = r"C:\Users\6700XT\.pi\agent\install\releases\1.6.0\node_modules\@earendil-works\pi-coding-agent\dist"
pat = re.compile(r"maxTokens\s*:\s*([^,;}\n]{1,60})")
cnt = Counter()
examples = {}
for dp, dn, fn in os.walk(root):
    for f in fn:
        if not f.endswith((".js", ".mjs", ".ts")):
            continue
        p = os.path.join(dp, f)
        try:
            s = open(p, encoding="utf-8", errors="replace").read()
        except Exception:
            continue
        for m in pat.finditer(s):
            v = m.group(1).strip()
            cnt[v] += 1
            examples.setdefault(v, (p, m.start()))
for v, n in cnt.most_common():
    p, pos = examples[v]
    print(f"{n:4d}  {v[:60]:60s}  {os.path.basename(p)}@{pos}")
