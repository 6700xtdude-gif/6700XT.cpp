"""Verify (and optionally repair) a TMFX fixture against the shard it came from.

The Layer 3 fixture held one corrupted expert (`down_proj.207`, 4,090 bytes of a
repeating dword) that went unnoticed because the reader test skipped expert
tensors. This script is the check that would have found it, and the repair that
fixed it, kept in the repo so the result can be re-derived rather than trusted.

Usage:
  uv run --no-project python scripts/verify_tmfx_fixture.py \
      --shard D:\\taylormade_m4\\raw\\model-00082-of-00131.safetensors \
      --fixture test_data/qwen38_m2/layer3_qsa.bin \
      --headers D:\\taylormade_m4\\headers \
      --layer 3 [--repair]

Exit code 0 if every comparable tensor matches (or after a successful repair).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys


def read_tmfx(path):
    entries = []
    with open(path, "rb") as fh:
        if fh.read(4) != b"TMFX":
            raise SystemExit(f"{path}: bad TMFX magic")
        (count,) = struct.unpack("<I", fh.read(4))
        for _ in range(count):
            (nlen,) = struct.unpack("<I", fh.read(4))
            name = fh.read(nlen).decode("utf-8")
            (ndim,) = struct.unpack("<I", fh.read(4))
            shape = list(struct.unpack("<" + "I" * ndim, fh.read(4 * ndim)))
            (nbytes,) = struct.unpack("<I", fh.read(4))
            blob = fh.read(nbytes)
            if len(blob) != nbytes:
                raise SystemExit(f"{path}: truncated tensor {name}")
            entries.append([name, shape, blob])
    return entries


def write_tmfx(path, entries):
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(b"TMFX")
        fh.write(struct.pack("<I", len(entries)))
        for name, shape, blob in entries:
            nb = name.encode("utf-8")
            fh.write(struct.pack("<I", len(nb)))
            fh.write(nb)
            fh.write(struct.pack("<I", len(shape)))
            fh.write(struct.pack("<" + "I" * len(shape), *shape))
            fh.write(struct.pack("<I", len(blob)))
            fh.write(blob)
    os.replace(tmp, path)


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True)
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--headers", required=True, help="directory of shard_NNNNN.json headers")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--repair", action="store_true")
    ap.add_argument("--expect-sha256", default=None, help="expected shard SHA-256 (LFS oid)")
    args = ap.parse_args()

    digest = sha256(args.shard)
    if args.expect_sha256:
        if digest != args.expect_sha256:
            raise SystemExit(f"shard hash {digest} != expected {args.expect_sha256}; refusing")
        print(f"shard sha256 {digest} (verified)")
    else:
        print(f"shard sha256 {digest} (not verified against an expected value)")

    base_name = os.path.basename(args.shard)
    idx = base_name.split("-")[1]
    hdr_path = os.path.join(args.headers, f"shard_{idx}.json")
    hdr = json.load(open(hdr_path, encoding="utf-8"))
    data_start = 8 + hdr["header_bytes"]
    tensors = hdr["tensors"]

    prefix = f"model.language_model.layers.{args.layer}."
    entries = read_tmfx(args.fixture)
    print(f"fixture {args.fixture}: {len(entries)} tensors")

    checked = bad = repaired = 0
    with open(args.shard, "rb") as shard:
        for entry in entries:
            name, shape, blob = entry
            if not name.startswith(prefix):
                continue
            suffix = name[len(prefix):]
            if name in tensors:
                t = tensors[name]
                begin, end = t["data_offsets"]
                shard.seek(data_start + begin)
                truth = shard.read(end - begin)
            else:
                # per-expert oracle tensor against the stacked checkpoint tensor
                dot = suffix.rfind(".")
                if dot < 0 or ".experts." not in suffix:
                    continue
                proj = suffix[:dot]
                expert = int(suffix[dot + 1:])
                st_name = prefix + proj
                if st_name not in tensors:
                    continue
                t = tensors[st_name]
                rows, cols = t["shape"][1], t["shape"][2]
                per = rows * cols * 2  # BF16
                begin = t["data_offsets"][0] + expert * per
                shard.seek(data_start + begin)
                truth = shard.read(per)

            checked += 1
            if truth == blob:
                continue
            diffs = [i for i in range(min(len(truth), len(blob))) if truth[i] != blob[i]]
            first = diffs[0] if diffs else -1
            last = diffs[-1] if diffs else -1
            print(f"  MISMATCH {suffix}: {len(diffs)} differing bytes"
                  f" (first 0x{first:x}, last 0x{last:x})")
            bad += 1
            if args.repair:
                if len(truth) != len(blob):
                    raise SystemExit(f"  cannot repair {suffix}: size {len(blob)} != {len(truth)}")
                entry[2] = truth
                repaired += 1

    print(f"checked {checked} tensors, {bad} mismatched")
    if args.repair and repaired:
        write_tmfx(args.fixture, entries)
        print(f"repaired {repaired} tensor(s) in {args.fixture}")
        return 0
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
