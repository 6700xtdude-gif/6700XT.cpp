#!/usr/bin/env python3
"""Redact personal data from calibration corpora before they go public.

The hot-set calibrators are fed real session text. That text also picked up
Gmail notification snippets, a GitHub sudo code, account email addresses and a
private doc link. Those must never sit in a public repo.

Two input shapes are handled:

  * one prompt per line (specs/hot_calibration/**/prompts_*.txt)
  * a JSON object whose "prompts" value is a string array, possibly with
    Windows backslashes that make the file invalid JSON (reports/*.json)

Line counts and array lengths are preserved so calibration indices stay stable;
only the offending entries are replaced with a placeholder.

Run with --check to exit non-zero when anything still matches, without writing.

Usage:
  uv run python scripts/sanitize_public_artifacts.py [--check] <path> [<path> ...]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

PLACEHOLDER = "[REDACTED personal notification]"

# Case-insensitive substrings that mark an entry as personal / credential data.
MARKERS = (
    "subject:",                      # every mail-derived prompt starts here
    "sudo authentication code",      # one-time GitHub elevation code
    "6700xtdude@gmail.com",          # account address
    "medium daily digest",
    "reclaim.ai",
    "gpu-z",
    "gpuz",
    "antigravity for gmail",
    "docs.google.com/document/d/",   # private shared doc link
    "google play",
    "google pay",
)

# Always scrub these tokens in place, even inside an otherwise keepable entry.
TOKENS = (
    (
        re.compile(r"(sudo authentication code:\s*)\d{6,10}", re.I),
        r"\1[REDACTED]",
    ),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[REDACTED_EMAIL]"),
)


def is_personal(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in MARKERS)


def scrub_tokens(text: str) -> str:
    for pattern, repl in TOKENS:
        text = pattern.sub(repl, text)
    return text


def quote_spans(text: str, start: int) -> list[tuple[int, int, str]]:
    """Return (open_idx, close_idx, raw) for each JSON string starting at `start`."""
    spans: list[tuple[int, int, str]] = []
    i = start
    n = len(text)
    while i < n:
        if text[i] != '"':
            i += 1
            continue
        j = i + 1
        while j < n:
            c = text[j]
            if c == "\\":
                j += 2
                continue
            if c == '"':
                break
            j += 1
        if j >= n:
            break
        spans.append((i, j + 1, text[i : j + 1]))
        i = j + 1
    return spans


def sanitize_txt(text: str) -> tuple[str, int]:
    out: list[str] = []
    hits = 0
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        ending = line[len(body) :]
        if is_personal(body):
            out.append(PLACEHOLDER + ending)
            hits += 1
        elif "@" in body or "sudo authentication code" in body.lower():
            cleaned = scrub_tokens(body)
            if cleaned != body:
                hits += 1
            out.append(cleaned + ending)
        else:
            out.append(line)
    return "".join(out), hits


def sanitize_json(text: str) -> tuple[str, int]:
    key = re.search(r'"prompts"\s*:\s*\[', text)
    if not key:
        return sanitize_unknown(text)
    open_idx = text.index("[", key.start())
    spans = quote_spans(text, open_idx + 1)
    if not spans:
        return text, 0

    out: list[str] = []
    hits = 0
    cursor = 0
    for begin, end, raw in spans:
        out.append(text[cursor:begin])
        if is_personal(raw):
            out.append(f'"{PLACEHOLDER}"')
            hits += 1
        else:
            cleaned = scrub_tokens(raw)
            if cleaned != raw:
                hits += 1
            out.append(cleaned)
        cursor = end
    out.append(text[cursor:])
    return "".join(out), hits


def sanitize_unknown(text: str) -> tuple[str, int]:
    hits = 0
    for pattern, repl in TOKENS:
        text, n = pattern.subn(repl, text)
        hits += n
    return text, hits


def process(path: Path, check: bool) -> bool:
    original = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        cleaned, hits = sanitize_json(original)
    else:
        cleaned, hits = sanitize_txt(original)

    if check:
        remaining = count_hits(original)
        status = "clean" if remaining == 0 else f"{remaining} personal marker(s) remain"
        print(f"{path}: {status}")
        return remaining == 0

    if cleaned != original:
        path.write_text(cleaned, encoding="utf-8", newline="")
        print(f"{path}: redacted {hits} entr{'y' if hits == 1 else 'ies'}")
    else:
        print(f"{path}: nothing to redact")
    return True


def count_hits(text: str) -> int:
    if '"prompts"' in text:
        key = re.search(r'"prompts"\s*:\s*\[', text)
        open_idx = text.index("[", key.start())
        return sum(1 for _, _, raw in quote_spans(text, open_idx + 1) if is_personal(raw))
    return sum(1 for line in text.splitlines() if is_personal(line))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="report only, never write")
    ap.add_argument("paths", nargs="+", type=Path)
    args = ap.parse_args()

    ok = True
    for path in args.paths:
        ok &= process(path, args.check)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
