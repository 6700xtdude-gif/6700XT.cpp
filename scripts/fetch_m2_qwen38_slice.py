"""
fetch_m2_qwen38_slice.py — Zero-bloat (<350 MB) HTTP Range slice fetcher for Qwen/Qwen3.8-Flash-Next.

Downloads ONLY:
  1. Layer 0 (Gated DeltaNet + Sparse MoE) dense weights + router gate
  2. Layer 3 (QSA Full Attention + Sparse MoE) dense weights + router gate
  3. The exact routed experts activated across deterministic seed=6700 test tokens (t=0..4)
     by computing the Python BF16 reference forward pass up to each layer's MoE router!

Saves two self-contained binary fixture packs in test_data/qwen38_m2/:
  - layer0_gdn.bin
  - layer3_qsa.bin
Format per fixture file (simple, zero external dependencies):
  [4B magic "TMFX"] [u32 num_tensors]
  For each tensor:
    [u32 name_len] [name utf8] [u32 ndim] [u32 shape[ndim]] [u32 nbytes_bf16] [raw bf16 bytes]
"""

from __future__ import annotations

import json
import math
import os
import struct
import sys
import urllib.request

BASE_URL = "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/main"
INDEX_URL = "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/raw/main/model.safetensors.index.json"
CONFIG_URL = "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/raw/main/config.json"


def hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if tok:
        return tok.strip()
    p = os.path.expanduser("~/.cache/huggingface/token")
    if os.path.exists(p):
        return open(p, "r", encoding="utf-8").read().strip()
    return None


def http_get(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
    headers = {"User-Agent": "Taylormade-M2/1.0"}
    tok = hf_token()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def read_safetensors_header(shard: str) -> tuple[int, dict]:
    url = f"{BASE_URL}/{shard}"
    head = http_get(url, (0, 65535))
    hlen = struct.unpack("<Q", head[:8])[0]
    if 8 + hlen > len(head):
        head = http_get(url, (0, 8 + hlen - 1))
    meta = json.loads(head[8 : 8 + hlen].decode("utf-8"))
    return 8 + hlen, meta


def fetch_tensor_slice(shard: str, data_base: int, entry: dict, sub_offset: int = 0, sub_len: int | None = None) -> bytes:
    b0, b1 = entry["data_offsets"]
    if sub_len is None:
        start = data_base + b0
        end = data_base + b1 - 1
    else:
        start = data_base + b0 + sub_offset
        end = start + sub_len - 1
    return http_get(f"{BASE_URL}/{shard}", (start, end))


def write_fixture(path: str, tensors: list[tuple[str, list[int], bytes]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"TMFX")
        f.write(struct.pack("<I", len(tensors)))
        for name, shape, raw in tensors:
            nb = name.encode("utf-8")
            f.write(struct.pack("<I", len(nb)))
            f.write(nb)
            f.write(struct.pack("<I", len(shape)))
            for s in shape:
                f.write(struct.pack("<I", s))
            f.write(struct.pack("<I", len(raw)))
            f.write(raw)


def bf16_bytes_to_f32_list(raw: bytes) -> list[float]:
    n = len(raw) // 2
    vals = struct.unpack(f"<{n}H", raw)
    out = []
    # Pack as uint32 << 16 and unpack as float in batch for speed
    u32s = struct.pack(f"<{n}I", *(v << 16 for v in vals))
    return list(struct.unpack(f"<{n}f", u32s))


def matvec_bf16(w_raw: bytes, rows: int, cols: int, x: list[float]) -> list[float]:
    # Pure stdlib fast enough for router [512, 2560] and dense projections on 1-5 tokens?
    # Wait: [10240, 2560] is 26M mults (~2s in Python). Totally fine for 5 tokens if we use array/zip,
    # OR even better: just fetch all dense tensors (~130 MB) AND fetch top-k experts needed OR
    # evaluate exact router using Python in ~5s! Let's optimize dot with sum(map(mul, ...))!
    import operator
    n = rows * cols
    u16 = struct.unpack(f"<{n}H", w_raw)
    f32 = struct.unpack(f"<{n}f", struct.pack(f"<{n}I", *(v << 16 for v in u16)))
    out = [0.0] * rows
    mul = operator.mul
    for r in range(rows):
        off = r * cols
        out[r] = sum(map(mul, f32[off : off + cols], x))
    return out


def rms_norm_1p(x: list[float], w: list[float], group_size: int, eps: float = 1e-6) -> list[float]:
    out = [0.0] * len(x)
    for g0 in range(0, len(x), group_size):
        s2 = sum(v * v for v in x[g0 : g0 + group_size]) / group_size
        inv = 1.0 / math.sqrt(s2 + eps)
        for i in range(group_size):
            idx = g0 + i
            out[idx] = x[idx] * inv * (1.0 + w[idx])
    return out


def silu(v: float) -> float:
    return v / (1.0 + math.exp(-v)) if v >= -40.0 else 0.0


def sigmoid(v: float) -> float:
    return 1.0 / (1.0 + math.exp(-v)) if v >= -40.0 else 0.0


def find_layer_experts_for_seed(layer_idx: int, cfg: dict, dense_map: dict[str, tuple[list[int], bytes]], n_tokens: int = 5) -> list[int]:
    """Run exact dense + attn/gdn + pre-mlp-router in Python for t=0..n_tokens-1?
    Wait: across tokens t=0..n_tokens-1, Layer 0/3 output feeds back or we test t=0..n_tokens-1 independent/chained.
    In m2_layer_verify.cpp, we can feed deterministic tokens x_t derived from seed=6700 at each step t!
    WAIT: if each token's input hyper_in[t] is deterministic from seed=6700+t (so Layer 0 and Layer 3 are both
    tested cleanly with stateful conv/GDN/KV/indexer cache across t=0..4!), then Python can compute the EXACT
    pre-MLP hidden state and exact top-10 experts at every t=0..4 WITHOUT needing all 512 experts!
    Wait - let's check: does Layer 0 at t=1 depend on t=0's MLP output? No! Each token t enters Layer L as x_t!
    The recurrent state (GDN S / conv1d / QSA KV / indexer keys) ONLY depends on the attention sublayer of t=0..t-1,
    NOT on the MLP of t=0! That's mathematically exact for a single-layer stateful test!
    """
    tc = cfg["text_config"]
    H = tc["hidden_size"]
    hc = tc["hc_count"]
    eps = tc["rms_norm_eps"]
    p = f"model.language_model.layers.{layer_idx}."
    is_gdn = (tc["layer_types"][layer_idx] == "linear_attention")

    # Helper to load f32 vector
    def vec(name: str) -> list[float]:
        return bf16_bytes_to_f32_list(dense_map[p + name][1])

    def mv(name: str, x: list[float]) -> list[float]:
        sh, raw = dense_map[p + name]
        return matvec_bf16(raw, sh[0], sh[1], x)

    attn_hc_norm = vec("attn_hyper_connection.hc_norm.weight")
    mlp_hc_norm = vec("mlp_hyper_connection.hc_norm.weight")

    if is_gdn:
        nk = tc["linear_num_key_heads"]
        nv = tc["linear_num_value_heads"]
        dk = tc["linear_key_head_dim"]
        dv = tc["linear_value_head_dim"]
        conv_dim = 2 * nk * dk + nv * dv
        conv_state = [[0.0] * conv_dim for _ in range(tc["linear_conv_kernel_dim"] - 1)]
        S = [[[0.0] * dv for _ in range(dk)] for _ in range(nv)]
        conv_w = vec("linear_attn.conv1d.weight")
        a_log = vec("linear_attn.A_log")
        dt_bias = vec("linear_attn.dt_bias")
        gdn_norm_w = vec("linear_attn.norm.weight")
    else:
        nq = tc["num_attention_heads"]
        nkv = tc["num_key_value_heads"]
        hd = tc["head_dim"]
        rdim = int(hd * tc["partial_rotary_factor"])
        theta = tc.get("rope_theta") or tc["rope_parameters"]["rope_theta"]
        q_norm_w = vec("self_attn.q_norm.weight")
        k_norm_w = vec("self_attn.k_norm.weight")
        iq_norm_w = vec("self_attn.indexer.q_layernorm.weight")
        ik_norm_w = vec("self_attn.indexer.k_layernorm.weight")
        k_cache, v_cache, idx_raw_keys = [], [], []

    expert_set: set[int] = set()
    for t in range(n_tokens):
        hyper_in = [0.02 * math.sin(float((i + t * 97) * 13 + 6700)) for i in range(hc * H)]

        # attn_hyper_connection
        normed = rms_norm_1p(hyper_in, attn_hc_norm, H, eps)
        low = [silu(v / hc) for v in mv("attn_hyper_connection.input_mix_weight_down.weight", normed)]
        mix_w = [sigmoid(v) for v in mv("attn_hyper_connection.input_mix_weight_up.weight", low)]
        mixed = [sum(mix_w[c * H + d] * normed[c * H + d] for c in range(hc)) / hc for d in range(H)]
        inj_w = [2.0 * sigmoid(v / hc) for v in mv("attn_hyper_connection.block_inject_weight.weight", normed)]

        if is_gdn:
            qkv = mv("linear_attn.in_proj_qkv.weight", mixed)
            z = mv("linear_attn.in_proj_z.weight", mixed)
            b = mv("linear_attn.in_proj_b.weight", mixed)
            a = mv("linear_attn.in_proj_a.weight", mixed)
            conv_out = [0.0] * conv_dim
            for c in range(conv_dim):
                acc = (conv_w[c * 4 + 0] * conv_state[0][c] + conv_w[c * 4 + 1] * conv_state[1][c] +
                       conv_w[c * 4 + 2] * conv_state[2][c] + conv_w[c * 4 + 3] * qkv[c])
                conv_out[c] = silu(acc)
            conv_state = [conv_state[1], conv_state[2], qkv]
            q_all = conv_out[: nk * dk]
            k_all = conv_out[nk * dk : 2 * nk * dk]
            v_all = conv_out[2 * nk * dk :]

            attn_out = [0.0] * (nv * dv)
            for h in range(nv):
                hk = h // (nv // nk)
                qh = q_all[hk * dk : (hk + 1) * dk]
                kh = k_all[hk * dk : (hk + 1) * dk]
                vh = v_all[h * dv : (h + 1) * dv]
                qinv = 1.0 / math.sqrt(sum(v * v for v in qh) + 1e-6) * (dk ** -0.5)
                kinv = 1.0 / math.sqrt(sum(v * v for v in kh) + 1e-6)
                qn = [v * qinv for v in qh]
                kn = [v * kinv for v in kh]
                beta = sigmoid(b[h])
                sp_arg = a[h] + dt_bias[h]
                sp = sp_arg if sp_arg > 20.0 else math.log1p(math.exp(sp_arg))
                decay = math.exp(-math.exp(a_log[h]) * sp)
                Sh = S[h]
                for ik in range(dk):
                    row = Sh[ik]
                    for iv in range(dv):
                        row[iv] *= decay
                kv_mem = [0.0] * dv
                for ik in range(dk):
                    kv_val = kn[ik]
                    row = Sh[ik]
                    for iv in range(dv):
                        kv_mem[iv] += row[iv] * kv_val
                delta = [(vh[iv] - kv_mem[iv]) * beta for iv in range(dv)]
                for ik in range(dk):
                    kv_val = kn[ik]
                    row = Sh[ik]
                    for iv in range(dv):
                        row[iv] += kv_val * delta[iv]
                out_h = [0.0] * dv
                for ik in range(dk):
                    qv = qn[ik]
                    row = Sh[ik]
                    for iv in range(dv):
                        out_h[iv] += row[iv] * qv
                # RMSNormGated (weight without +1, sigmoid gate)
                s2 = sum(v * v for v in out_h) / dv
                inv = 1.0 / math.sqrt(s2 + eps)
                zh = z[h * dv : (h + 1) * dv]
                for iv in range(dv):
                    attn_out[h * dv + iv] = (out_h[iv] * inv * gdn_norm_w[iv]) * sigmoid(zh[iv])
            sub_out = mv("linear_attn.out_proj.weight", attn_out)
        else:
            def apply_rope(vec_d: list[float], pos: int) -> list[float]:
                res = list(vec_d)
                half = rdim // 2
                for i in range(half):
                    ang = pos / (theta ** (2.0 * i / rdim))
                    c, s = math.cos(ang), math.sin(ang)
                    x0, x1 = vec_d[i], vec_d[i + half]
                    res[i] = x0 * c - x1 * s
                    res[i + half] = x1 * c + x0 * s
                return res

            q_gate = mv("self_attn.q_proj.weight", mixed)
            k_raw = mv("self_attn.k_proj.weight", mixed)
            v_raw = mv("self_attn.v_proj.weight", mixed)
            qk_idx = mv("self_attn.indexer.index_qk_proj.weight", mixed)
            inh, ihd = tc["indexer_n_heads"], tc["indexer_head_dim"]
            ik_raw = qk_idx[inh * ihd :]
            idx_raw_keys.append(ik_raw)

            iq = [apply_rope(rms_norm_1p(qk_idx[h * ihd : (h + 1) * ihd], iq_norm_w, ihd, eps), t) for h in range(inh)]
            comp_r = tc["indexer_compress_ratio"]
            budget = tc["indexer_budget"]
            n_blk = len(idx_raw_keys) // comp_r
            vis = [False] * (t + 1)
            if n_blk > 0:
                scores = []
                for b in range(n_blk):
                    avg_k = [sum(idx_raw_keys[b * comp_r + j][d] for j in range(comp_r)) / comp_r for d in range(ihd)]
                    bk = apply_rope(rms_norm_1p(avg_k, ik_norm_w, ihd, eps), b * comp_r)
                    sc = sum(max(0.0, sum(iq[h][d] * bk[d] for d in range(ihd))) for h in range(inh)) / math.sqrt(ihd)
                    scores.append((sc, b))
                scores.sort(key=lambda x: -x[0])
                for _, b in scores[: min(budget // comp_r, n_blk)]:
                    for j in range(comp_r):
                        vis[b * comp_r + j] = True
            for tok in range(n_blk * comp_r, t + 1):
                vis[tok] = True

            q_heads, g_heads = [], []
            for h in range(nq):
                off = h * (2 * hd)
                q_heads.append(apply_rope(rms_norm_1p(q_gate[off : off + hd], q_norm_w, hd, eps), t))
                g_heads.append(q_gate[off + hd : off + 2 * hd])
            kh_step = [apply_rope(rms_norm_1p(k_raw[kh * hd : (kh + 1) * hd], k_norm_w, hd, eps), t) for kh in range(nkv)]
            vh_step = [v_raw[kh * hd : (kh + 1) * hd] for kh in range(nkv)]
            k_cache.append(kh_step)
            v_cache.append(vh_step)

            attn_out = [0.0] * (nq * hd)
            scale = hd ** -0.5
            for h in range(nq):
                kh = h // (nq // nkv)
                logits = []
                for tok in range(t + 1):
                    if vis[tok]:
                        logits.append((tok, sum(q_heads[h][d] * k_cache[tok][kh][d] for d in range(hd)) * scale))
                mx = max(v for _, v in logits)
                exps = [(tok, math.exp(v - mx)) for tok, v in logits]
                s_exp = sum(e for _, e in exps)
                out_h = [0.0] * hd
                for tok, e in exps:
                    w = e / s_exp
                    vt = v_cache[tok][kh]
                    for d in range(hd):
                        out_h[d] += w * vt[d]
                gh = g_heads[h]
                for d in range(hd):
                    attn_out[h * hd + d] = out_h[d] * sigmoid(gh[d])
            sub_out = mv("self_attn.o_proj.weight", attn_out)

        # Residual add + mlp_hyper_connection
        post_attn = [hyper_in[c * H + d] + inj_w[c] * sub_out[d] for c in range(hc) for d in range(H)]
        mnormed = rms_norm_1p(post_attn, mlp_hc_norm, H, eps)
        mlow = [silu(v / hc) for v in mv("mlp_hyper_connection.input_mix_weight_down.weight", mnormed)]
        mmix = [sigmoid(v) for v in mv("mlp_hyper_connection.input_mix_weight_up.weight", mlow)]
        mmixed = [sum(mmix[c * H + d] * mnormed[c * H + d] for c in range(hc)) / hc for d in range(H)]

        rlogits = mv("mlp.gate.weight", mmixed)
        rmx = max(rlogits)
        rexps = [math.exp(v - rmx) for v in rlogits]
        rsum = sum(rexps)
        rprobs = [(rexps[i] / rsum, i) for i in range(len(rlogits))]
        rprobs.sort(key=lambda x: -x[0])
        top = [idx for _, idx in rprobs[:16]]
        expert_set.update(top)
        print(f"    layer {layer_idx} t={t} top-16 experts: {top}")

    return sorted(expert_set)


def read_tmfx(path: str) -> list[tuple[str, list[int], bytes]]:
    out = []
    with open(path, "rb") as f:
        assert f.read(4) == b"TMFX"
        cnt = struct.unpack("<I", f.read(4))[0]
        for _ in range(cnt):
            nl = struct.unpack("<I", f.read(4))[0]
            nm = f.read(nl).decode("utf-8")
            nd = struct.unpack("<I", f.read(4))[0]
            sh = list(struct.unpack(f"<{nd}I", f.read(nd * 4)))
            nb = struct.unpack("<I", f.read(4))[0]
            raw = f.read(nb)
            out.append((nm, sh, raw))
    return out


def main() -> int:
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root_dir, "test_data", "qwen38_m2")
    os.makedirs(out_dir, exist_ok=True)

    l0_path = os.path.join(out_dir, "layer0_gdn.bin")
    l3_path = os.path.join(out_dir, "layer3_qsa.bin")

    print("Fetching Qwen/Qwen3.8-Flash-Next config & index...")
    cfg = json.loads(http_get(CONFIG_URL).decode("utf-8"))
    wm = json.loads(http_get(INDEX_URL).decode("utf-8"))["weight_map"]

    target_layers = [0, 3]
    shards = sorted({wm[k] for k in wm if any(k.startswith(f"model.language_model.layers.{l}.") for l in target_layers)})
    print(f"Reading safetensors headers for {len(shards)} shards: {shards}")
    shard_headers = {s: read_safetensors_header(s) for s in shards}

    total_dl_bytes = 0
    for lidx, out_path in [(0, l0_path), (3, l3_path)]:
        prefix = f"model.language_model.layers.{lidx}."
        layer_keys = sorted(k for k in wm if k.startswith(prefix))
        dense_keys = [k for k in layer_keys if ".mlp.experts." not in k]

        dense_map: dict[str, tuple[list[int], bytes]] = {}
        tensors_out: list[tuple[str, list[int], bytes]] = []
        existing_names: set[str] = set()
        if os.path.exists(out_path):
            tensors_out = read_tmfx(out_path)
            for nm, sh, raw in tensors_out:
                existing_names.add(nm)
                if ".mlp.experts." not in nm:
                    dense_map[nm] = (sh, raw)
            print(f"\n[Layer {lidx}] Loaded cached {len(tensors_out)} tensors from {out_path}")
        else:
            print(f"\n[Layer {lidx}] Fetching {len(dense_keys)} dense tensors...")
            for k in dense_keys:
                shard = wm[k]
                dbase, meta = shard_headers[shard]
                ent = meta[k]
                raw = fetch_tensor_slice(shard, dbase, ent)
                total_dl_bytes += len(raw)
                dense_map[k] = (ent["shape"], raw)
                tensors_out.append((k, ent["shape"], raw))

        print(f"[Layer {lidx}] Computing exact seed=6700 top-16 active experts for t=0..4...")
        active_experts = find_layer_experts_for_seed(lidx, cfg, dense_map, n_tokens=5)
        missing_experts = [e for e in active_experts if f"{prefix}mlp.experts.gate_up_proj.{e}" not in existing_names]
        print(f"[Layer {lidx}] Missing experts to fetch ({len(missing_experts)}): {missing_experts}")

        if missing_experts:
            for sub_name in ("mlp.experts.gate_up_proj", "mlp.experts.down_proj"):
                k = prefix + sub_name
                shard = wm[k]
                dbase, meta = shard_headers[shard]
                ent = meta[k]
                sh = ent["shape"]
                exp_elems = sh[1] * sh[2]
                exp_bytes = exp_elems * 2  # BF16
                for eidx in missing_experts:
                    raw = fetch_tensor_slice(shard, dbase, ent, sub_offset=eidx * exp_bytes, sub_len=exp_bytes)
                    total_dl_bytes += len(raw)
                    tensors_out.append((f"{k}.{eidx}", [sh[1], sh[2]], raw))
            write_fixture(out_path, tensors_out)
            print(f"[Layer {lidx}] Updated {out_path} ({os.path.getsize(out_path) / 1e6:.2f} MB)")

    print(f"\nTotal HTTP Range bytes downloaded: {total_dl_bytes / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
