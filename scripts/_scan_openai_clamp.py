p = r"C:\Users\6700XT\.pi\agent\install\releases\1.6.0\node_modules\@earendil-works\pi-coding-agent\dist\bundle\chunks\openai-completions-4IC6AGTR.js"
s = open(p, encoding="utf-8", errors="replace").read()
import re
for m in re.finditer(r"clampMaxTokensToContext|adjustMaxTokensForThinking|MIN_MAX_TOKENS", s):
    if m.start() < 2000:
        continue
    print(m.start(), s[max(0, m.start() - 240):m.start() + 300].replace("\n", " ")[:540])
