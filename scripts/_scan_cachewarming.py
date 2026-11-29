import os
import re

root = r"C:\Users\6700XT\.pi\agent\install\releases\1.6.0\node_modules\@earendil-works\pi-coding-agent\dist\bundle\chunks"
pat = re.compile(
    r"CACHE_WARMING_MINIMUM_EXPECTED_SAVINGS|"
    r"CACHE_WARMING_IDLE_CONTINUATION_PROBABILITY|"
    r"evaluateCacheWarming|getCacheWarmingRequestOptions"
)
for fn in os.listdir(root):
    p = os.path.join(root, fn)
    try:
        s = open(p, encoding="utf-8", errors="replace").read()
    except Exception:
        continue
    for m in pat.finditer(s):
        print(fn, m.start(), s[max(0, m.start() - 140):m.start() + 240].replace("\n", " ")[:380])
