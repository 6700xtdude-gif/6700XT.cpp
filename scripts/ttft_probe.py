#!/usr/bin/env python3
"""Measure time-to-first-token and decode rate against n22_serve.

Sends the same OpenAI-style streaming request N times and reports timings for
each attempt. The second run is the interesting one: the prompt is identical, so
the server should hit its prefix cache instead of re-prefilling.

ASCII only: this file is read by PowerShell/uv on a native Windows host.

Usage:
  uv run python scripts/ttft_probe.py --runs 2 --max-tokens 32 --chars 3650
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request


def build_prompt(chars: int) -> str:
    # Deterministic filler with punctuation so the tokenizer produces a realistic
    # ratio. The server logs the exact token count.
    unit = (
        "The quick brown fox jumps over the lazy dog. "
        "Residency, attention, and prefill throughput decide whether a 12 GB card "
        "can hold a conversation at a usable pace. "
    )
    body = ""
    while len(body) < chars:
        body += unit
    return body[:chars]


def stream_once(url: str, prompt: str, max_tokens: int) -> dict:
    payload = json.dumps(
        {
            "model": "taylormade-qwen38-flash-next",
            "stream": True,
            "temperature": 0,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": "You are a terse assistant."},
                {"role": "user", "content": prompt},
            ],
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    first_byte = None
    first_content = None
    content_chars = 0
    chunks = 0

    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            if first_byte is None:
                first_byte = time.perf_counter() - t0
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            chunks += 1
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            delta = obj.get("choices", [{}])[0].get("delta", {})
            text = delta.get("content") or ""
            if text:
                if first_content is None:
                    first_content = time.perf_counter() - t0
                content_chars += len(text)

    total = time.perf_counter() - t0
    return {
        "first_byte_s": round(first_byte, 3) if first_byte is not None else None,
        "ttft_s": round(first_content, 3) if first_content is not None else None,
        "total_s": round(total, 3),
        "chunks": chunks,
        "content_chars": content_chars,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8199")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--chars", type=int, default=3650)
    args = ap.parse_args()

    prompt = build_prompt(args.chars)
    print(f"probe: prompt_chars={len(prompt)} max_tokens={args.max_tokens} runs={args.runs}")

    results = []
    for i in range(args.runs):
        r = stream_once(args.url, prompt, args.max_tokens)
        r["run"] = i + 1
        results.append(r)
        print(f"run {i + 1}: {json.dumps(r)}")

    print("summary: " + json.dumps(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
