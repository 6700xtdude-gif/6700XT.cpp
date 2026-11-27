"""Fetch the (small) PLE weights plus the exact embedding rows a test sequence
needs, build a reference forward pass, and emit a fixture for the C++ test.

Traffic: ~66 MB of weights + 16 rows of 320 B per token. The 102 GB table itself
is never downloaded; only the addressed rows are read, which is also how the
runtime is meant to touch it.
"""
import json
import math
import struct
import urllib.request

import numpy as np

TM = r"C:\Users\6700XT\.gemini\antigravity\scratch\Taylormade"
HDRDIR = r"D:\taylormade_m4\headers"
BASE = "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/main/"
MAP = TM + r"\reports\m4_2_model_map.json"
VEC = TM + r"\specs\ple_index_vectors.json"
OUTDIR = TM + r"\test_data\ple"

tmap = json.load(open(MAP, encoding="utf-8"))["tensor_map"]
vec = json.load(open(VEC, encoding="utf-8"))
cfg = vec

heads = cfg["n_heads"]              # 16
head_dim = 160
hid = 2560
hc = 4
hcH = hid * hc                      # 10240
eps = 1e-6
conv_k = 4
dil = 3
state_len = (conv_k - 1) * dil      # 9

_hdr_cache = {}


def shard_header(name):
    if name not in _hdr_cache:
        idx = name.split("-")[1]
        _hdr_cache[name] = json.load(open(f"{HDRDIR}\\shard_{idx}.json", encoding="utf-8"))
    return _hdr_cache[name]


def fetch_range(shard_name, start, nbytes):
    req = urllib.request.Request(BASE + shard_name,
                                 headers={"Range": f"bytes={start}-{start + nbytes - 1}",
                                          "User-Agent": "taylormade-ple"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = resp.read()
    assert len(data) == nbytes, (len(data), nbytes)
    return data


DT = {"BF16": np.uint16, "F32": np.float32, "I64": np.int64}


def fetch_tensor(name):
    info = tmap[name]
    shard_name = info["shard"]
    hdr = shard_header(shard_name)
    t = hdr["tensors"][name]
    b, e = t["data_offsets"]
    raw = fetch_range(shard_name, 8 + hdr["header_bytes"] + b, e - b)
    if t["dtype"] == "BF16":
        u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).reshape(t["shape"]).copy()
    if t["dtype"] == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(t["shape"]).copy()
    raise SystemExit("unexpected dtype " + t["dtype"])


print("fetching PLE weights ...")
P = "model.language_model.layers.1.ple."
W = {
    "key_proj.weight": fetch_tensor(P + "key_proj.weight"),
    "value_proj.weight": fetch_tensor(P + "value_proj.weight"),
    "norm_key.weight": fetch_tensor(P + "norm_key.weight"),
    "norm_query.weight": fetch_tensor(P + "norm_query.weight"),
    "norm_conv.weight": fetch_tensor(P + "norm_conv.weight"),
    "conv1d.weight": fetch_tensor(P + "conv1d.weight"),
}
for k, v in W.items():
    print(f"  {k:20s} {v.shape} {v.dtype}")

# ---------------------------------------------------------------- test sequence
case = next(c for c in cfg["cases"] if c["name"] == "ascii_sentence")
tokens = case["tokens"]
T = len(tokens)
indices = np.array(case["indices"], dtype=np.int64)     # [T, 16]
print(f"\ntest sequence: {case['name']}  T={T}")

# ---------------------------------------------------------------- gather rows
emb_rows = np.zeros((T, heads, head_dim), dtype=np.float32)
n_requests = 0
for t in range(T):
    for h in range(heads):
        row = int(indices[t, h])
        shard_i = row // 2500012
        off = row % 2500012
        tname = (P + f"ple_embedding.ngram_embedding.shard_{shard_i}.weight")
        shard_name = tmap[tname]["shard"]
        hdr = shard_header(shard_name)
        tt = hdr["tensors"][tname]
        b = tt["data_offsets"][0]
        rowbytes = head_dim * 2
        raw = fetch_range(shard_name, 8 + hdr["header_bytes"] + b + off * rowbytes, rowbytes)
        u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        emb_rows[t, h] = u.view(np.float32)
        n_requests += 1
print(f"gathered {T * heads} rows via {n_requests} range requests ({n_requests * head_dim * 2} bytes)")

embeddings = emb_rows.reshape(T, heads * head_dim)        # [T, 2560]
print(f"embeddings {embeddings.shape}, checksum {embeddings.sum():.6f}")

# ---------------------------------------------------------------- input
rng = np.random.default_rng(6700)
hidden_in = (rng.standard_normal((T, hcH)) * 0.5).astype(np.float32)

# ---------------------------------------------------------------- reference


def grouped_rmsnorm(x, w):
    g = x.reshape(*x.shape[:-1], -1, hid)
    out = g * (1.0 / np.sqrt((g * g).mean(-1, keepdims=True) + eps))
    out = out.reshape(*x.shape[:-1], hcH)
    return out * (1.0 + w)


key = embeddings @ W["key_proj.weight"].T                 # [T, 10240]
key_normed = grouped_rmsnorm(key, W["norm_key.weight"]).reshape(T, hc, hid)
value = embeddings @ W["value_proj.weight"].T             # [T, 2560]
query_normed = grouped_rmsnorm(hidden_in, W["norm_query.weight"]).reshape(T, hc, hid)

gate = (key_normed * query_normed).sum(-1, keepdims=True) / math.sqrt(hid)   # [T,4,1]
gate = np.sqrt(np.abs(gate).clip(1e-6)) * np.sign(gate)
gated_value = (1.0 / (1.0 + np.exp(-gate))) * value[:, None, :]              # [T,4,2560]
gated_flat = gated_value.reshape(T, hcH)
gated_normed = grouped_rmsnorm(gated_flat, W["norm_conv.weight"])

# depthwise dilated conv, kernel 4, dilation 3, left pad 9, then SiLU
cw = W["conv1d.weight"].reshape(hcH, conv_k)             # [10240, 4]
padded = np.concatenate([np.zeros((state_len, hcH), dtype=np.float32), gated_normed], axis=0)
conv_out = np.zeros((T, hcH), dtype=np.float32)
for k in range(conv_k):
    conv_out += padded[k * dil: k * dil + T, :] * cw[:, k][None, :]
conv_out = conv_out * (1.0 / (1.0 + np.exp(-conv_out)))   # SiLU

ple_out = gated_flat + conv_out
hidden_out = hidden_in + ple_out

print(f"\nreference out: sum={ple_out.sum():.6f} absmax={np.abs(ple_out).max():.6f}")
print(f"gate values  : {gate.reshape(T, hc)[0]}")

# ---------------------------------------------------------------- fixture
import os
os.makedirs(OUTDIR, exist_ok=True)
fixture = {
    "embeddings": embeddings,
    "hidden_in": hidden_in,
    "key_proj.weight": W["key_proj.weight"],
    "value_proj.weight": W["value_proj.weight"],
    "norm_key.weight": W["norm_key.weight"],
    "norm_query.weight": W["norm_query.weight"],
    "norm_conv.weight": W["norm_conv.weight"],
    "conv1d.weight": W["conv1d.weight"].reshape(hcH, conv_k),
    "ref_ple_out": ple_out,
    "ref_gate": gate.reshape(T, hc),
}

path = OUTDIR + r"\ple_layer_fixture.bin"
with open(path, "wb") as fh:
    fh.write(b"PLEF")
    fh.write(struct.pack("<I", len(fixture)))
    for name, arr in fixture.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        nb = name.encode("utf-8")
        fh.write(struct.pack("<I", len(nb)))
        fh.write(nb)
        fh.write(struct.pack("<I", a.ndim))
        fh.write(struct.pack("<" + "I" * a.ndim, *a.shape))
        fh.write(struct.pack("<Q", a.nbytes))
        fh.write(a.tobytes())
print(f"\nwrote {path} ({os.path.getsize(path)} bytes)")
json.dump({"T": T, "heads": heads, "head_dim": head_dim, "sum": float(ple_out.sum()),
           "absmax": float(np.abs(ple_out).max())},
          open(OUTDIR + r"\ple_layer_ref.json", "w"), indent=1)
