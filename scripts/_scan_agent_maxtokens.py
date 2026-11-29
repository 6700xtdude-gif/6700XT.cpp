import re

p = r"C:\Users\6700XT\.pi\agent\install\releases\1.6.0\node_modules\@earendil-works\pi-coding-agent\dist\bundle\chunks\chunk-KSDI5FD4.js"
s = open(p, encoding="utf-8", errors="replace").read()
for m in re.finditer(r"maxTokens", s):
    c = s[max(0, m.start() - 110):m.start() + 150].replace("\n", " ")
    print(m.start(), c[:260])
