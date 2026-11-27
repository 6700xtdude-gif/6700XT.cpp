"""Fetch and verify the Qwen3.8-Flash-Next tokenizer used by Taylormade.

The tokenizer is 12.8 MB and is not committed; this script reproduces it and checks
the SHA-256 recorded in test_data/tokenizer_vectors.json.

    uv run --with tokenizers python scripts/fetch_tokenizer.py
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import urllib.request

URL = "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/main/tokenizer.json"
EXPECTED_SHA = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "tokenizer" / "tokenizer.json"
VECTORS = ROOT / "test_data" / "tokenizer_vectors.json"


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if not OUT.exists():
        print(f"downloading {URL}")
        with urllib.request.urlopen(URL, timeout=120) as resp:
            OUT.write_bytes(resp.read())

    blob = OUT.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    print(f"bytes  : {len(blob)}")
    print(f"sha256 : {digest}")
    if digest != EXPECTED_SHA:
        print("SHA mismatch against test_data/tokenizer_vectors.json", file=sys.stderr)
        return 1

    spec = json.loads(blob)
    model = spec.get("model", {})
    print(f"type   : {model.get('type')}  vocab={len(model.get('vocab', {}))}  merges={len(model.get('merges', []))}")
    print("tokenizer OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
