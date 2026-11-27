"""Fetch the three small PLE constant tensors from shard 5 by byte range and
check them against the values derived from the published algorithm.

24 + 128 + 128 bytes of traffic. Nothing else is downloaded.
"""
import json
import math
import struct
import urllib.request

MAP = r"C:\Users\6700XT\.gemini\antigravity\scratch\Taylormade\reports\m4_2_model_map.json"
HDRDIR = r"D:\taylormade_m4\headers"
BASE = "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/main/"
CFG = r"C:\Users\6700XT\AppData\Local\Temp\opencode\config.json"

tmap = json.load(open(MAP, encoding="utf-8"))["tensor_map"]

targets = [
    "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
    "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
    "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
]


def ranged(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}",
                                              "User-Agent": "taylormade-ple"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


stored = {}
for t in targets:
    shard_name = tmap[t]["shard"]
    idx = shard_name.split("-")[1]
    shard = json.load(open(f"{HDRDIR}\\shard_{idx}.json", encoding="utf-8"))
    hlen = shard["header_bytes"]
    info = shard["tensors"][t]
    b, e = info["data_offsets"]
    start = 8 + hlen + b
    raw = ranged(BASE + shard_name, start, start + (e - b) - 1)
    assert len(raw) == e - b, (len(raw), e - b)
    n = len(raw) // 8
    vals = list(struct.unpack(f"<{n}q", raw))
    stored[t.split(".")[-1]] = vals
    print(f"{t.split('.')[-1]:26s} shard {idx} dtype={info['dtype']} shape={info['shape']} -> {vals}")

# ---------------------------------------------------------------- derive
MASK64 = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15
M1 = 0xBF58476D1CE4E5B9
M2 = 0x94D049BB133111EB
PRIME1 = 10007
tc = json.load(open(CFG, encoding="utf-8"))["text_config"]


def splitmix64(v):
    v = (v + GAMMA) & MASK64
    v = ((v ^ (v >> 30)) * M1) & MASK64
    v = ((v ^ (v >> 27)) * M2) & MASK64
    return (v ^ (v >> 31)) & MASK64


def is_prime(v):
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    d = 3
    while d * d <= v:
        if v % d == 0:
            return False
        d += 2
    return True


def nth_prime_after(start, count):
    p = start
    for _ in range(count):
        p += 1
        while not is_prime(p):
            p += 1
    return p


base = tc["ngram_vocab_size_base"]
n_heads = (tc["ngram_size"] - 1) * tc["heads_per_ngram"]
sizes, offsets, total = [], [], 0
for h in range(n_heads):
    s = nth_prime_after(base - 1, h + 1)
    sizes.append(s)
    offsets.append(total)
    total += s

print("\n== vocab sizes ==")
print(f"  derived {sizes}")
print(f"  stored  {stored['ngram_heads_vocab_sizes']}")
print(f"  MATCH   {sizes == stored['ngram_heads_vocab_sizes']}")

print("\n== offsets ==")
print(f"  derived {offsets}")
print(f"  stored  {stored['ngram_heads_offsets']}")
print(f"  MATCH   {offsets == stored['ngram_heads_offsets']}")

# ---------------------------------------------------------------- seed
unigram = tc["vocab_size"]
max_long = (1 << 63) - 1
mult_max = max_long // max(unigram, 1)
half = max(1, mult_max // 2)
want = stored["layer_multipliers"]
hits = []
for seed in range(200000):
    base_seed = seed + PRIME1 * 0
    got = [2 * (splitmix64((base_seed + GAMMA * (i + 1)) & MASK64) % half) + 1 for i in range(3)]
    if got == want:
        hits.append(seed)
        if len(hits) > 3:
            break

print("\n== layer_multipliers ==")
print(f"  stored  {want}")
print(f"  seed search 0..200000 -> {hits if hits else 'no match'}")
if hits:
    print(f"  derived from seed {hits[0]}: "
          f"{[2 * (splitmix64(((hits[0] + GAMMA * (i + 1)) & MASK64)) % half) + 1 for i in range(3)]}")
print(f"\n  half_bound={half:,}  multiplier_max={mult_max:,}")
