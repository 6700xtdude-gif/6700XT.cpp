"""Generate a non-ASCII oracle for the tokenizer port.

Covers CJK, Cyrillic, Arabic, Devanagari, accented Latin, combining marks, emoji and
mixed scripts. Line-based, so control characters are skipped.

    uv run --with tokenizers python scripts/make_tokenizer_unicode_oracle.py
"""

from __future__ import annotations

import pathlib

from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
tok = Tokenizer.from_file(str(ROOT / "tokenizer" / "tokenizer.json"))

SAMPLES = [
    "Привет, мир!",
    "你好，世界！",
    "こんにちは世界",
    "안녕하세요 세계",
    "مرحبا بالعالم",
    "नमस्ते दुनिया",
    "Olá, mundo! Ação e coração.",
    "Grüße aus München",
    "e\u0301 combining acute",
    "a\u0308\u0304 stacked marks",
    "日本語のテスト123",
    "emoji 😀🚀 test",
    "Ω≈ç√∫˜µ≤≥÷",
    "Ελληνικά κείμενο",
    "עברית טקסט",
    "ไทย ทดสอบ",
    "Ĳsselmeer ĳsvrouw",
    "Ｆｕｌｌｗｉｄｔｈ　ｔｅｘｔ",
    "mixed 中文 and English 123",
    "Ω 6700 XT — 12 GB",
]

lines = []
for s in SAMPLES:
    if "\n" in s or "\t" in s or "\r" in s:
        continue
    ids = tok.encode(s, add_special_tokens=False).ids
    lines.append(s + "\t" + ",".join(map(str, ids)))

out = ROOT / "specs" / "tokenizer_vectors_unicode.txt"
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"wrote {len(lines)} vectors -> {out}")
