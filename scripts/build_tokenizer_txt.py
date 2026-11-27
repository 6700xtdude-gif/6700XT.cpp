"""Convert tokenizer.json into flat files the C++ engine can load without a JSON parser.

Outputs next to tokenizer.json:
    vocab.txt    <token>\t<id>          one per line
    merges.txt   <left> <right>\t<rank>
    specials.txt <content>\t<id>        added/special tokens

    uv run --no-project python scripts/build_tokenizer_txt.py
"""

from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "tokenizer" / "tokenizer.json"


def main() -> int:
    spec = json.loads(SRC.read_bytes())
    model = spec["model"]

    vocab = model["vocab"]
    (ROOT / "tokenizer" / "vocab.txt").write_text(
        "".join(f"{tok}\t{tid}\n" for tok, tid in vocab.items()), encoding="utf-8"
    )

    lines = []
    for rank, merge in enumerate(model["merges"]):
        pair = merge.split(" ") if isinstance(merge, str) else list(merge)
        if len(pair) != 2:
            raise SystemExit(f"unexpected merge at {rank}: {merge!r}")
        lines.append(f"{pair[0]} {pair[1]}\t{rank}\n")
    (ROOT / "tokenizer" / "merges.txt").write_text("".join(lines), encoding="utf-8")

    specials = [(a["content"], a["id"]) for a in spec.get("added_tokens", [])]
    (ROOT / "tokenizer" / "specials.txt").write_text(
        "".join(f"{c}\t{i}\n" for c, i in specials), encoding="utf-8"
    )

    print(f"vocab  : {len(vocab)}")
    print(f"merges : {len(model['merges'])}")
    print(f"specials: {len(specials)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
