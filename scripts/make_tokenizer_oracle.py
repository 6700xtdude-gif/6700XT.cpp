"""Generate a wider ASCII oracle for the C++ tokenizer port.

Deterministic sample set (seeded). Strings containing newlines or tabs are skipped
because the oracle format is line-based.

    uv run --with tokenizers python scripts/make_tokenizer_oracle.py
"""

from __future__ import annotations

import pathlib
import random

from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
tok = Tokenizer.from_file(str(ROOT / "tokenizer" / "tokenizer.json"))

FIXED = [
    "It's a test, isn't it?",
    "We're sure they've done it.",
    "HE'LL SAY IT'S FINE.",
    "trailing spaces   ",
    "   leading spaces",
    "a  b   c    d",
    "x = (a + b) * c / d - e",
    "SELECT * FROM t WHERE id = 42;",
    '{"key": [1, 2, 3], "n": null}',
    "https://example.com/path?q=1&r=2",
    "The RX 6700 XT has 12 GB VRAM.",
    "pm 2.5 and 3.14 and 100%",
    "...?!",
    "mixed CASE and 123numbers",
    "  def f(x): return x + 1  ",
    "Oklahoma, captain.",
    "a\\b and `code` and ~tilde~",
    "!@#$%^&*()_+-=[]{};':\",./<>?",
]

random.seed(6700)
ALPHABET = (
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    " .,;:!?'\"()[]{}<>+-*/=%$#@&_\\|~^`"
)
rng_samples = []
for _ in range(60):
    n = random.randint(3, 60)
    rng_samples.append("".join(random.choice(ALPHABET) for _ in range(n)))

lines = []
for s in FIXED + rng_samples:
    if not s or "\n" in s or "\t" in s or "\r" in s:
        continue
    ids = tok.encode(s, add_special_tokens=False).ids
    lines.append(s + "\t" + ",".join(map(str, ids)))

out = ROOT / "specs" / "tokenizer_vectors_extra.txt"
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"wrote {len(lines)} vectors -> {out}")
