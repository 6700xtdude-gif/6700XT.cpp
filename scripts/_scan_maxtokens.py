import os
import re

root = r"C:\Users\6700XT\.pi\agent\install\releases\1.6.0\node_modules\@earendil-works\pi-coding-agent\dist\bundle\chunks"
for fn in os.listdir(root):
    if "openai-completions" not in fn:
        continue
    p = os.path.join(root, fn)
    s = open(p, encoding="utf-8", errors="replace").read()
    print("FILE", p, "len", len(s))
    for m in re.finditer(r"max_tokens|maxTokens|max_completion_tokens", s):
        print(m.start(), s[max(0, m.start() - 160):m.start() + 200].replace("\n", " ")[:360])
