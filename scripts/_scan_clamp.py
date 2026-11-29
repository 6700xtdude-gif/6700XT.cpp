import os
import re

root = r"C:\Users\6700XT\.pi\agent\install\releases\1.6.0\node_modules\@earendil-works\pi-coding-agent\dist"
pat = re.compile(r"clampMaxTokensToContext|answerRoom|AnswerRoom|thinkingBudgetForLevel|clampThinkingBudgetToAnswerRoom")
for dp, dn, fn in os.walk(root):
    for f in fn:
        if not f.endswith((".js", ".mjs")):
            continue
        p = os.path.join(dp, f)
        try:
            s = open(p, encoding="utf-8", errors="replace").read()
        except Exception:
            continue
        for m in pat.finditer(s):
            print(os.path.basename(p), m.start(), s[max(0, m.start() - 200):m.start() + 320].replace("\n", " ")[:520])
