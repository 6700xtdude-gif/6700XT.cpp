# MTP Scoping — 1-step draft + 2-token verification on S2 GraphModel

- **Date:** 2026-11-27
- **Status:** Scoping only. No C++/HLSL edits, no builds, no writes under `D:\taylormade_m4\store*` or `raw/`. The only file written is this report.
- **Model map:** `D:\taylormade_m4\headers\map.json` — 313,148 bytes, SHA-256 `a41d54bde7d16de6333f33c3a04081a3382d59f45cf5c1cc993a9fc17cb323a9` (mtime 2026-11-27 14:22:42).
- **Spec:** `specs/qwen38_flash_next.model_spec.json` — 2,116 bytes, SHA-256 `fecd2f05b8cac3859e74726b64683cde8029adba265557f7571b61b728dd0952` (mtime 16:50:44, i.e. newer than the 13:26 M3.3 run).
- **Labels:** every claim is `observed`, `documented`, `inferred`, or `hypothesis`.

---

## 0. Bottom line

1. `mtp.*` is **31 tensor records / 5,214,301,696 bytes (4.86 GiB), all BF16** (`observed`, map.json). One MTP layer (`mtp.layers.0`) plus 8 global tensors.
2. **96.5% of the bytes are the single MTP MoE layer's 512 experts** — `gate_up_proj` 3,200 MiB + `down_proj` 1,600 MiB (`observed`).
3. Under the current pack policy (Q4_G32 experts, Q8_G32 dense, F32 norms) the packed MTP store is **≈1.41 GiB (29.0% of BF16)**; ~92 MiB of that is VRAM-resident dense weights, ~1.34 GiB stays in DDR4 as cold experts (`inferred`, calibrated on the M4 layer-3 pack).
4. The MTP layer is **shape-identical to the main QSA layers** — same q/k/v/o, same indexer, 512 experts, 4-branch hyper-connection — so `LoadPackedLayerFromN22` + `TaylormadeLayerRunner` can likely drive it with no new kernels (`observed` shapes, `inferred` reuse).
5. The real blockers are not size: **(a)** the hidden-side projection semantics (`pre_fc_norm_hidden` is 10240-wide but `fc_hidden` is 2560×2560) and **(b)** verification mechanics — `GraphModel` evaluates tokens strictly one at a time and has **no KV rollback** (`observed`), so a naive draft+verify is slower than plain decode.

---

## 1. Exact `mtp.*` inventory

31 records. All `BF16`. Shard suffix shown as `NNNNN` = `model-NNNNN-of-00131.safetensors`.

| Tensor | Shape | Shard | Bytes | MiB |
|---|---|---:|---:|---:|
| `mtp.fc_embedding.weight` | [2560, 2560] | 00120 | 13,107,200 | 12.50 |
| `mtp.fc_hidden.weight` | [2560, 2560] | 00124 | 13,107,200 | 12.50 |
| `mtp.hyper_connection_mixer.hc_norm.weight` | [10240] | 00037 | 20,480 | 0.02 |
| `mtp.hyper_connection_mixer.input_mix_weight_down.weight` | [320, 10240] | 00041 | 6,553,600 | 6.25 |
| `mtp.hyper_connection_mixer.input_mix_weight_up.weight` | [10240, 320] | 00043 | 6,553,600 | 6.25 |
| `mtp.layers.0.attn_hyper_connection.block_inject_weight.weight` | [4, 10240] | 00047 | 81,920 | 0.08 |
| `mtp.layers.0.attn_hyper_connection.hc_norm.weight` | [10240] | 00049 | 20,480 | 0.02 |
| `mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight` | [320, 10240] | 00053 | 6,553,600 | 6.25 |
| `mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight` | [10240, 320] | 00057 | 6,553,600 | 6.25 |
| `mtp.layers.0.mlp.experts.gate_up_proj` | [512, 1280, 2560] | 00060 | 3,355,443,200 | 3,200.00 |
| `mtp.layers.0.mlp.experts.down_proj` | [512, 2560, 640] | 00062 | 1,677,721,600 | 1,600.00 |
| `mtp.layers.0.mlp.gate.weight` | [512, 2560] | 00066 | 2,621,440 | 2.50 |
| `mtp.layers.0.mlp.shared_expert.down_proj.weight` | [2560, 640] | 00076 | 3,276,800 | 3.13 |
| `mtp.layers.0.mlp.shared_expert.gate_proj.weight` | [640, 2560] | 00072 | 3,276,800 | 3.13 |
| `mtp.layers.0.mlp.shared_expert.up_proj.weight` | [640, 2560] | 00072 | 3,276,800 | 3.13 |
| `mtp.layers.0.mlp.shared_expert_gate.weight` | [1, 2560] | 00070 | 5,120 | 0.00 |
| `mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight` | [4, 10240] | 00078 | 81,920 | 0.08 |
| `mtp.layers.0.mlp_hyper_connection.hc_norm.weight` | [10240] | 00082 | 20,480 | 0.02 |
| `mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight` | [320, 10240] | 00086 | 6,553,600 | 6.25 |
| `mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight` | [10240, 320] | 00088 | 6,553,600 | 6.25 |
| `mtp.layers.0.self_attn.indexer.index_qk_proj.weight` | [640, 2560] | 00090 | 3,276,800 | 3.13 |
| `mtp.layers.0.self_attn.indexer.k_layernorm.weight` | [128] | 00094 | 256 | 0.00 |
| `mtp.layers.0.self_attn.indexer.q_layernorm.weight` | [128] | 00100 | 256 | 0.00 |
| `mtp.layers.0.self_attn.k_norm.weight` | [256] | 00102 | 512 | 0.00 |
| `mtp.layers.0.self_attn.k_proj.weight` | [512, 2560] | 00108 | 2,621,440 | 2.50 |
| `mtp.layers.0.self_attn.o_proj.weight` | [2560, 6144] | 00106 | 31,457,280 | 30.00 |
| `mtp.layers.0.self_attn.q_norm.weight` | [256] | 00112 | 512 | 0.00 |
| `mtp.layers.0.self_attn.q_proj.weight` | [12288, 2560] | 00108 | 62,914,560 | 60.00 |
| `mtp.layers.0.self_attn.v_proj.weight` | [512, 2560] | 00108 | 2,621,440 | 2.50 |
| `mtp.pre_fc_norm_embedding.weight` | [2560] | 00114 | 5,120 | 0.00 |
| `mtp.pre_fc_norm_hidden.weight` | [10240] | 00118 | 20,480 | 0.02 |

**Totals (`observed`):**

| Bucket | Records | Bytes | MiB | Share |
|---|---:|---:|---:|---:|
| MTP MoE experts | 2 | 5,033,164,800 | 4,800.00 | 96.5% |
| Dense/attention/shared | 20 | 181,048,320 | 172.66 | 3.5% |
| Norms / tiny vectors | 9 | 88,576 | 0.08 | 0.0% |
| **All `mtp.*`** | **31** | **5,214,301,696** | **4,972.75** | 100% |

### Shard dependencies (28 distinct shards)

| Shard | mtp MiB | mtp records |
|---|---:|---:|
| 00037 | 0.02 | 1 |
| 00041 | 6.25 | 1 |
| 00043 | 6.25 | 1 |
| 00047 | 0.08 | 1 |
| 00049 | 0.02 | 1 |
| 00053 | 6.25 | 1 |
| 00057 | 6.25 | 1 |
| **00060** | **3,200.00** | 1 |
| **00062** | **1,600.00** | 1 |
| 00066 | 2.50 | 1 |
| 00070 | 0.00 | 1 |
| 00072 | 6.25 | 2 |
| 00076 | 3.13 | 1 |
| 00078 | 0.08 | 1 |
| 00082 | 0.02 | 1 |
| 00086 | 6.25 | 1 |
| 00088 | 6.25 | 1 |
| 00090 | 3.13 | 1 |
| 00094 | 0.00 | 1 |
| 00100 | 0.00 | 1 |
| 00102 | 0.00 | 1 |
| 00106 | 30.00 | 1 |
| 00108 | 65.00 | 3 |
| 00112 | 0.00 | 1 |
| 00114 | 0.00 | 1 |
| 00118 | 0.02 | 1 |
| 00120 | 12.50 | 1 |
| 00124 | 12.50 | 1 |

Notes (`observed`): only 00060/00062 are MTP-dominant; every other shard is a side-load while that shard mostly feeds main-model layers. Shard 00108 alone carries q/k/v for the MTP layer (3 records). Any MTP ingest must seek per-tensor ranges, not copy whole shards.

---

## 2. Estimated packed `.n22` size

Method (`observed` calibration): `reports/m4_8_pack_layer3_full.json` — 1,806,281,216 BF16 B → 544,055,296 packed B (30.1%). Per-role ratios from the same run: expert Q4_G32 3,276,800 → 921,600 B (28.1% = 9/16 B/weight), dense Q8_G32 50% data + 1/16 scale = 17/16 B/weight, norms F32 (4 B/weight).

| Bucket | BF16 bytes | Policy | Packed bytes | MiB |
|---|---:|---|---:|---:|
| Experts | 5,033,164,800 | Q4_G32 (9/16 B/w) | 1,415,577,600 | 1,350.00 |
| Dense | 181,048,320 | Q8_G32 (17/16 B/w) | 96,181,920 | 91.73 |
| Norms | 88,576 | F32 (4 B/w) | 177,152 | 0.17 |
| **Total** | **5,214,301,696** | | **1,511,936,672** | **1,441.90** |

- **≈1.41 GiB (1.51 GB decimal), 29.0% of the BF16 source** (`inferred`, arithmetic on `observed` inputs).
- TOC/header overhead: the layer-3 pack added 90,112 B for 530 records (~170 B/record), so ~5 KB here — negligible.
- Policy range: all-dense+experts at Q4 ≈ **1.37 GiB** floor; everything Q8 ≈ **2.58 GiB** ceiling.
- Residency split (`documented` in `layer_runtime.h:70-75`): all 512 experts live in `cpu_views` (DDR4), only `hot_gpu_experts` are uploaded. With `hot=3`: ~92 MiB dense + ~8 MiB hot experts in VRAM, ~1.34 GiB expert weights in DDR4, before page-in.

---

## 3. What the MTP block structurally is

`inferred` from shapes, cross-checked against main-layer tensors in the same map:

- **One** MTP step (`mtp.layers.0`), not a stack. One draft token per step.
- The layer is **IndexedAttention (QSA)**, not linear attention: it carries `self_attn.indexer.*` and `self_attn.k_norm/q_norm`, and no `linear_attn.*`.
  - `q_proj [12288, 2560]` = 2 × 24 heads × 256 (gated Q)
  - `k_proj`/`v_proj [512, 2560]` (2 KV heads × 256)
  - `o_proj [2560, 6144]` = 24 × 256
  - `index_qk_proj [640, 2560]`, matching main QSA layers exactly
- Same **512-expert MoE + shared expert** and same **4-branch hyper-connection** (`hc_count = 4`, `hc_lowrank = 320`) as a main layer.
- A **private final mixer** (`mtp.hyper_connection_mixer.*`, 320/10240) mirroring the main global mixer, then the **shared `lm_head.weight`** from `globals.n22` — there is no `mtp.lm_head`, so no second vocabulary in memory.
- Fusion tensors: `pre_fc_norm_embedding [2560]` + `fc_embedding [2560,2560]`, and `pre_fc_norm_hidden [10240]` + `fc_hidden [2560,2560]`.

**Open semantic questions** (ranked in §6): how 10240 hidden is reduced before `fc_hidden` (2560-wide), and whether the two projections are summed or concatenated.

---

## 4. How 1-step MTP + 2-token verification fits S2 GraphModel

### Current S2 path (`observed`, `src/serve/graph_model.cpp`)

- `InitFromStore` (251-427): loads `globals.n22`, then `layer{0..N-1}.n22` up to `cfg.max_layers`, builds one `TaylormadeLayerRunner` per layer, honors `hot_experts_per_layer`, refuses a PLE layer without `ple_path` (explicit-failure precedent at 346-350).
- `ForwardHidden` (497-594): prefix-continuation via `cached_ids_`; a divergent/shorter prefix triggers `ResetState()`; each token loops layers in order with `SubmitAndWait` per phase and copies the hyper-connection buffer between layers. **One token at a time — no cross-token batching, no overlap.**
- `Logits` (596-663): global mixer (grouped RMSNorm → low-rank SiLU gate → sigmoid → mean) then a single GEMV into `b_logits_`. This is a direct template for the MTP mixer and MTP logits.
- `EmbedRow` (429-495): dequantizes `embed_tokens` and **duplicates the H-vector into all 4 hc branches**. That duplication is exactly what a fused MTP input needs.

### Minimal additions

1. `GraphModel::Config`: `mtp_path`, `mtp_hot_experts` (default 0-3), `enable_mtp`.
2. `InitFromStore`: after the 48 main layers, load `mtp_layer0.n22` through the existing `LoadPackedLayerFromN22(dx, sp, path, hot_ids, pkg, err)` with `LayerType::IndexedAttention`, and `mtp_globals.n22` through `LoadN22File`. The runner needs no new shapes: the layer is dimension-identical to a main QSA layer.
3. Packing split (mirrors the existing globals/layer split):
   - `mtp_layer0.n22` — records renamed to layer-local suffixes (`self_attn.*`, `mlp.*`, `attn_hyper_connection.*`, `mlp_hyper_connection.*`), so the existing loader works unmodified.
   - `mtp_globals.n22` — `fc_embedding.weight`, `fc_hidden.weight`, `pre_fc_norm_embedding.weight`, `pre_fc_norm_hidden.weight`, `hyper_connection_mixer.*` (~37.6 MiB BF16, ~20 MiB packed).
4. `ProposeNext(hc_hidden, next_token)` → draft token: RMSNorm + GEMV for the two fc paths, duplicate into 4 branches, run one MTP layer, mixer, shared `lm_head` GEMV, argmax.
5. Verification round: `ForwardHidden(prefix + [t_n, d])` (2 tokens) → logits at both positions; accept iff `argmax(L_{n+1}) == d`. On accept emit `d` plus the bonus `argmax(L_{n+2})`; on reject emit `argmax(L_{n+1})` and **roll the state back one position**.

### Verification state machine — the hard part

`TaylormadeLayerRunner` exposes `ResetState()` only (`observed`, `layer_runtime.h:112`, no truncate/rollback), and `cached_ids_` can only be reset wholesale. Consequences:

- **Accept path:** state after `[t_n, d]` is exactly correct (`d = t_{n+1}`); no fix-up needed.
- **Reject path:** KV/GDN/indexer state now contains the wrong token `d` plus its hidden. Without a truncate, the only correct recovery is `ResetState()` + re-prefill of the whole prefix — which would erase the benefit.
- Options: (a) add `Truncate(n)`/`Rewind(pos)` to the runner and indexer (new small API, no new kernels), (b) snapshot/restore the state buffers (memory cost = full KV per snapshot), or (c) "always accept" is not an option.
- **This is the gating work item**, not the MTP math.

### Throughput reality check (m3_3)

`reports/m3_3_interleave.json` (`observed`, fixture: 10 experts, 3 GPU-hot, 48-layer schedule, max_seq 64, median of 6 measured rounds after 2 warmups, VRAM 491 MiB):

| Streams | ms/token | ms/round | aggregate tok/s | deterministic |
|---:|---:|---:|---:|---|
| 1 | 177.311 | 177.311 | 5.64 | yes |
| 2 | 61.915 | 123.830 | 16.15 | yes |
| 4 | 66.775 | 267.100 | 14.98 | yes |

- A 2-stream round costs **0.70× a 1-token decode** in that fixture, i.e. 2 tokens for ~1.4 tokens of time.
- **But S2 does not run 2 streams.** `ForwardHidden` is strictly sequential per token, so a 2-token verify today costs ~2.0× a decode. Draft cost (~4-6 ms: one layer + 2 small GEMVs + shared lm_head GEMV) does not change that.
- Therefore: **MTP only pays if the 2-token verify path imports the M3.3 schedule** (dense of token 2 overlapping experts of token 1). That is a `ForwardHidden`/runner-loop change, not an MTP-only change.
- m3_3's numbers are a direction, not a promise: it used 10 synthetic experts with 3 GPU-resident. Real tiers (≈2,000 hot of 512 × 48) have a different GPU/CPU split, and N=4 already regressed.

---

## 5. Risks and unknowns

| # | Risk / unknown | Severity | Evidence | How to settle |
|---|---|---|---|---|
| 1 | How 10240-wide hidden becomes 2560 before `fc_hidden` (mean over branches? per-branch norm then mean? gated like the global mixer?) | **High** — wrong reduction = garbage drafts | `inferred` from `pre_fc_norm_hidden [10240]` vs `fc_hidden [2560,2560]` | Compare against the model author's MTP reference or a reference implementation run; scalar/vector probe on one prompt |
| 2 | Whether `fc_embedding` and `fc_hidden` outputs are summed or concatenated-and-projected | **High** | `inferred` — both are 2560×2560 and there is no 5120-wide projection | Same probe; check for a 5120-row tensor (none in map) → sum is likely, still unverified |
| 3 | MTP attention history: does `mtp.layers.0` attend to the whole prefix with its own KV (needs MTP prefill over the prompt, +1 layer of prefill), or last-token only? | **High** — changes prefill cost and acceptance | `inferred`; no code or reference here | Reference implementation; measure acceptance both ways |
| 4 | No KV rollback on rejected draft → wrong state or full re-prefill | **High** — blocks correctness | `observed`: `ResetState()` only | Add `Truncate/Rewind` API + a rollback test that re-runs the same prefix and matches hashes |
| 5 | S2 is sequential per token; without M3.3-style overlap the 2-token verify is a net loss | **High** — blocks any speedup | `observed` in `ForwardHidden`; `observed` m3_3 deltas | Wire a 2-token verify schedule, A/B against plain decode at the same hot-expert tier |
| 6 | Draft quality after Q4 experts; per-expert rel-L2 ~8.8%, layer worst 9.6% (cosine 0.9954) | Medium-high | `observed` m4_8 | Acceptance-rate measurement vs a BF16 MTP pack on a fixed prompt set |
| 7 | +1.34 GiB DDR4 cold experts, +~100 MiB VRAM; competes with main-layer hot experts on a 12 GB card | Medium | `inferred` from §2 | Run with MTP at the intended hot tier and watch dedicated VRAM + `shared` counters |
| 8 | Packer naming/loader mismatch (`mtp.layers.0.` prefix vs layer-local TOC) | Low-medium | `observed` `LoadPackedLayerFromN22` expects layer-local names | Pack with layer-local suffixes, or add a variant loader |
| 9 | Ingest cost: 28 shards, two of them 3.2 GiB / 1.6 GiB slices | Low | `observed` shard table | Time a pack pass; it is disk-bound, no GPU |
| 10 | Spec drift: spec mtime 16:50 is newer than the 13:26 M3.3 run whose report records `spec_sha256 b902f6…`; current file hashes `fecd2f…` | Low (process) | `observed` | Re-baseline the spec hash before any MTP measurement; do not compare across the change |
| 11 | No reference logits for a custom "Qwen3.8-Flash-Next" MTP block → self-consistency only | Medium | `inferred` | Ask the author / find the training repo; otherwise treat acceptance as the only metric |

---

## 6. Recommended first steps (cheapest falsification first)

1. **Pack only `mtp_globals` first** (37.6 MiB BF16, 5 tiny tensors + 2 projections). Verify the projection math by hand on one prompt before touching experts.
2. **Ask/confirm the two fusion questions** (risks 1-2) — every later number depends on them.
3. **Pack `mtp_layer0` with 3 hot experts** and load it into a scratch runner. Confirm packed size lands near 1.41 GiB and that `LoadPackedLayerFromN22` accepts the renamed TOC.
4. **Measure one draft** on a real layer-3 fixture and compare its token against the main model's own next token. Acceptance rate is the go/no-go metric.
5. Only then add the 2-token verify path (with rollback) and A/B against plain decode.

Nothing in steps 1-5 requires an HLSL change; all shapes already exist in the runner.

---

## Appendix — read-only extraction commands

```powershell
# mtp.* inventory, totals, per-shard dependencies (Node, read-only)
node -e "const m=require('D:/taylormade_m4/headers/map.json'); ..."

# hashes
Get-FileHash D:\taylormade_m4\headers\map.json -Algorithm SHA256
Get-FileHash .\specs\qwen38_flash_next.model_spec.json -Algorithm SHA256
```

Inspected sources: `src/serve/graph_model.cpp` (27,129 B), `src/serve/graph_model.h`, `src/bench/m3_3_interleave.cpp` (12,904 B), `src/core/layer_runtime.h`, `src/pack/shard_pack.cpp`, plus `reports/m3_3_interleave.json`, `reports/m4_6_pack_layer0.json`, `reports/m4_8_pack_layer3_full.json`. No files under `D:\taylormade_m4\store*` or `raw/` were read or written.

---

~1,650 words | ~7 min read

