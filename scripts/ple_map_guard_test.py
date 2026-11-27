"""Negative tests for n22_pack_ple's map guards.

Every one of these must refuse *before* touching tensor bytes. A driver that
silently accepts a gapped or misordered map produces a row store whose row R holds
the wrong embedding, which cannot be detected downstream -- only the guard prevents
it. Run with no shards on disk: anything that gets as far as "shard(s) absent" has
passed the guards it was supposed to pass.

Usage: uv run --no-project python scripts/ple_map_guard_test.py
"""

import json
import os
import subprocess
import sys

EXE = os.path.join("build", "n22_pack_ple.exe")
WORK = os.path.join("test_data", "verify", "ple_map_guards")

BASE = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_%d.weight"


def entry(idx, rows, dim, shard=5, dtype="BF16"):
    return BASE % idx, {
        "shard": "model-%05d-of-00131.safetensors" % shard,
        "dtype": dtype,
        "shape": [rows, dim],
        "data_offsets": [0, rows * dim * (2 if dtype in ("BF16", "F16") else 4)],
    }


def write_map(path, entries):
    obj = {}
    for name, val in entries:
        obj[name] = val
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    return path


def run(map_path, extra):
    out = os.path.join(WORK, "out.pler")
    p = subprocess.run([EXE, map_path, WORK, out] + extra, capture_output=True, text=True)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


CASES = []


def case(name, want_substr, want_code, entries, extra=()):
    CASES.append((name, want_substr, want_code, entries, extra))


# 1. clean map, shards absent -> discovery must succeed and stop at the missing files
case("clean map reaches the shard check", "shard(s) absent", 1,
     [entry(0, 100, 160, 5), entry(1, 100, 160, 6)])

# 2. independent row count disagrees with the selection
case("wrong expected-row count is refused", "expected", 1,
     [entry(0, 100, 160, 5), entry(1, 100, 160, 6)], extra=["--expect-rows", "300"])

# 3. gap in tensor indices
case("index gap is refused", "not contiguous", 1,
     [entry(0, 100, 160, 5), entry(2, 100, 160, 6)])

# 4. width disagreement between tensors
case("width mismatch is refused", "wide", 1,
     [entry(0, 100, 160, 5), entry(1, 100, 128, 6)])

# 5. unsupported dtype
case("F16 is refused", "unsupported", 1, [entry(0, 100, 160, 5, dtype="F16")])

# 6. a slice that does not start at row 0
case("non-prefix slice is refused", "must start at 0", 1,
     [entry(0, 100, 160, 5), entry(1, 100, 160, 6), entry(2, 100, 160, 6)],
     extra=["--tensors", "2-2"])

# 7. slice past the end of the map
case("out-of-range slice is refused", "outside", 1,
     [entry(0, 100, 160, 5), entry(1, 100, 160, 6)], extra=["--tensors", "0-9"])


def main():
    if not os.path.exists(EXE):
        print("FAIL: %s not built" % EXE)
        return 1
    os.makedirs(WORK, exist_ok=True)

    passed = 0
    for i, (name, want, want_code, entries, extra) in enumerate(CASES):
        mp = write_map(os.path.join(WORK, "map_%d.json" % i), entries)
        code, text = run(mp, list(extra))
        hit = want in text
        ok = hit and code == want_code
        if ok:
            passed += 1
        print("[guard] %s %s (exit %d)" % ("ok  " if ok else "FAIL", name, code))
        if not ok:
            print("        wanted %r, exit %d" % (want, want_code))
            for line in text.strip().splitlines()[:4]:
                print("        | " + line)

    print()
    print("[guard] %d/%d guards fire" % (passed, len(CASES)))
    print("[guard] %s" % ("PASS" if passed == len(CASES) else "FAIL"))
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(main())
