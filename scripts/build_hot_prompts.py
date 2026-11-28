"""Build real-prompt calibration/holdout corpora for expert-routing hot sets.

Sources (read-only):
  * ENDO CORPUS/NORMALIZED/records.jsonl - archived OpenCode/Gemini/Claude sessions.
    User turns are delimited by "--- user [timestamp] ---" markers.
  * pi session JSONL under ~/.pi/agent/sessions - message.role == "user".

Output (written):
  * specs/hot_calibration/prompts_calib.txt   one prompt per line
  * specs/hot_calibration/prompts_holdout.txt
  * specs/hot_calibration/manifest.json       counts, sources, sha256, split rule

The split is deterministic (sha256 bucket, seed 6700), so reruns are reproducible.
Prompts are whitespace-collapsed and capped in character count; the C++ tools cap
token count separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

DEFAULT_RECORDS = Path.home() / ".gemini/antigravity/scratch/endo/CORPUS/NORMALIZED/records.jsonl"
DEFAULT_PI = Path.home() / ".pi/agent/sessions"
OUT_DIR = Path("specs/hot_calibration")

SESSION_SOURCES = {"opencode_session", "gemini_session", "claude_export"}
USER_MARK = re.compile(r"^--- user \[[^\]]*\] ---$")
ANY_MARK = re.compile(r"^--- \w.*---$")
MAX_CHARS = 1200


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def from_records(path: Path, sources: set[str]) -> list[tuple[str, str]]:
    """Returns (source, prompt) pairs from the ENDO normalized records."""
    out: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            src = rec.get("source")
            if src not in sources:
                continue
            content = rec.get("content") or ""
            if src not in SESSION_SOURCES:
                # Prose sources (reddit, gmail, ...) stand in as one prompt each.
                text = clean(content)[:MAX_CHARS]
                if len(text) >= 12:
                    out.append((src, text))
                continue
            lines = content.splitlines()
            i = 0
            while i < len(lines):
                if USER_MARK.match(lines[i].strip()):
                    i += 1
                    block: list[str] = []
                    while i < len(lines) and not ANY_MARK.match(lines[i].strip()):
                        block.append(lines[i])
                        i += 1
                    text = clean(" ".join(block))[:MAX_CHARS]
                    if len(text) >= 12:
                        out.append((src, text))
                else:
                    i += 1
    return out


def from_pi(root: Path) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if not root.exists():
        return out
    for path in sorted(root.rglob("*.jsonl")):
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"role":"user"' not in line and '"role": "user"' not in line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                msg = rec.get("message") or {}
                if msg.get("role") != "user":
                    continue
                content = msg.get("content")
                if isinstance(content, list):
                    text = " ".join(
                        part.get("text", "")
                        for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    )
                else:
                    text = content or ""
                text = clean(text)[:MAX_CHARS]
                if len(text) >= 12:
                    out.append(("pi_session", text))
    return out


def bucket(prompt: str) -> int:
    return int.from_bytes(hashlib.sha256(b"6700" + prompt.encode("utf-8")).digest()[:4], "big")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    ap.add_argument("--pi", type=Path, default=DEFAULT_PI)
    ap.add_argument("--calib", type=int, default=48)
    ap.add_argument("--holdout", type=int, default=16)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--sources", default="opencode_session,gemini_session,claude_export",
                    help="comma-separated ENDO record sources to read")
    ap.add_argument("--no-pi", action="store_true", help="skip pi session JSONL")
    ap.add_argument("--profile", default="local", help="label written into the manifest")
    args = ap.parse_args()

    sources = {s.strip() for s in args.sources.split(",") if s.strip()}
    pairs = from_records(args.records, sources)
    if not args.no_pi:
        pairs += from_pi(args.pi)
    if not pairs:
        print("no prompts found", file=sys.stderr)
        return 1

    # Deduplicate on the cleaned prompt text; keep the first source seen.
    seen: dict[str, str] = {}
    for src, text in pairs:
        if text not in seen:
            seen[text] = src
    unique = [(src, text) for text, src in seen.items()]

    calib: list[tuple[str, str]] = []
    holdout: list[tuple[str, str]] = []
    for src, text in unique:
        (holdout if bucket(text) % 5 == 0 else calib).append((src, text))

    def pick(items: list[tuple[str, str]], limit: int) -> list[tuple[str, str]]:
        # Deterministic order by hash, then take the first `limit`.
        return sorted(items, key=lambda p: bucket(p[1]))[:limit]

    calib = pick(calib, args.calib)
    holdout = pick(holdout, args.holdout)

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "kind": "hot_set_calibration_corpus",
        "profile": args.profile,
        "seed": 6700,
        "read_sources": sorted(sources) + ([] if args.no_pi else ["pi_session"]),
        "split_rule": "sha256('6700'+prompt)[:4] % 5 == 0 -> holdout",
        "sources": {
            "records": str(args.records),
            "pi": str(args.pi),
        },
        "found": {
            "total_pairs": len(pairs),
            "unique": len(unique),
            "calib_pool": len([p for p in unique if bucket(p[1]) % 5 != 0]),
            "holdout_pool": len([p for p in unique if bucket(p[1]) % 5 == 0]),
        },
        "written": {},
    }
    for name, items in (("calib", calib), ("holdout", holdout)):
        path = args.out / f"prompts_{name}.txt"
        body = "\n".join(text for _, text in items) + "\n"
        path.write_text(body, encoding="utf-8", newline="\n")
        by_src: dict[str, int] = {}
        for src, _ in items:
            by_src[src] = by_src.get(src, 0) + 1
        manifest["written"][name] = {
            "file": str(path),
            "count": len(items),
            "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest().upper(),
            "by_source": by_src,
            "chars_median": sorted(len(t) for _, t in items)[len(items) // 2] if items else 0,
        }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
