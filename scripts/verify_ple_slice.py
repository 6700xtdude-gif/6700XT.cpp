"""Independent verification of the PLE row store against the raw checkpoint.

The C++ packer verifies its own output by sampling. This checks it from outside:
every byte of every tensor that went into the store is hashed from the source
safetensors and compared with the matching byte range in the store. Full coverage,
no sampling, and a different reader, so a systematic offset or endianness error
cannot agree with itself.

Row addressing is implied rather than asserted separately: the store range for tensor
k is [row_base(k) * row_bytes, +nbytes), and row_base is the sum of preceding tensor
row counts. If any tensor is short, long, or out of order, some range disagrees.

Usage:
  uv run --no-project python scripts/verify_ple_slice.py <map.json> <shards_dir> <store.pler> [--tensors 0-5]
"""

import hashlib
import json
import os
import struct
import sys

CHUNK = 8 << 20


def read_map(map_path):
    with open(map_path, encoding="utf-8") as f:
        return json.load(f)


def payload_start(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return 8 + n


def hash_range(path, offset, length):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(offset)
        left = length
        while left:
            buf = f.read(min(CHUNK, left))
            if not buf:
                raise IOError("short read at offset %d of %s" % (offset, path))
            h.update(buf)
            left -= len(buf)
    return h.hexdigest(), length


def main(argv):
    if len(argv) < 4:
        print(__doc__)
        return 2
    map_path, shards_dir, store_path = argv[1], argv[2], argv[3]
    lo, hi = 0, None
    if "--tensors" in argv:
        r = argv[argv.index("--tensors") + 1]
        lo, hi = (int(x) for x in r.split("-"))

    m = read_map(map_path)
    ng = {}
    for name, info in m.items():
        if "ngram_embedding.shard_" not in name:
            continue
        idx = int(name.split(".shard_")[1].split(".")[0])
        ng[idx] = (name, info)

    indices = sorted(ng)
    if hi is None:
        hi = indices[-1]
    sel = [i for i in indices if lo <= i <= hi]

    # Store header: magic, version, dim, dtype, rows (u64), data_offset (u64)
    with open(store_path, "rb") as f:
        head = f.read(32)
    magic, version, dim, dtype, rows, data_offset = struct.unpack("<IIIIQQ", head)
    if magic != 0x52454C50:
        print("FAIL: bad store magic")
        return 1
    row_bytes = dim * (2 if dtype == 0 else 1)
    store_size = os.path.getsize(store_path)

    expect_rows = sum(ng[i][1]["shape"][0] for i in sel)
    print("store: dim %d dtype %d rows %d data_offset %d (%.2f GB)"
          % (dim, dtype, rows, data_offset, store_size / 1e9))
    print("slice: tensors %d-%d, %d rows expected" % (sel[0], sel[-1], expect_rows))
    if rows != expect_rows:
        print("FAIL: store declares %d rows, slice holds %d" % (rows, expect_rows))
        return 1
    if data_offset + rows * row_bytes != store_size:
        print("FAIL: size mismatch, store should be %d bytes" % (data_offset + rows * row_bytes))
        return 1

    row_base = 0
    bad = 0
    for i in sel:
        name, info = ng[i]
        shard = os.path.join(shards_dir, info["shard"])
        begin, end = info["data_offsets"]
        nbytes = end - begin
        src_off = payload_start(shard) + begin

        want, wn = hash_range(shard, src_off, nbytes)
        got, gn = hash_range(store_path, data_offset + row_base * row_bytes, nbytes)
        ok = want == got and wn == gn == info["shape"][0] * row_bytes
        if not ok:
            bad += 1
        print("[%3d] %s  %s  rows %d  %s" % (
            i, "ok  " if ok else "FAIL", want[:16], info["shape"][0], info["shard"]))
        row_base += info["shape"][0]

    print()
    print("%d/%d tensors hash-identical to the checkpoint" % (len(sel) - bad, len(sel)))
    print("PASS" if bad == 0 else "FAIL")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
