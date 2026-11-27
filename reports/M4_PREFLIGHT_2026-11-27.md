# M4 Preflight — Real Model Map, the Expert Capacity Finding, and Three Gaps

**Project:** 6700XT Taylormade
**Date:** 2026-11-27
**Author:** agent (Staff Engineer)
**Status:** preflight complete · **store build NOT started** — the plan does not close `D2` as written
**Labels:** `observed` = measured or parsed here with an artifact · `documented` = upstream config/spec · `inferred` = derived from observed + documented · `hypothesis` = untested

---

## 1. What was run

| Step | Result | Label |
|---|---|---|
| Defender exclusion on `D:\taylormade_m4` | **FAILED** — `You don't have enough permissions to perform the requested operation` | observed |
| Shard 1 download, 1.04 GB | `curl_exit=0`, 228.7 s | observed |
| Shard 1 SHA-256 | `3a092d3a…8700ec` — **matches the LFS oid** | observed |
| Shard 1 header | 39,296 B, 349 tensors, contiguous, 0 gaps, 0 dtype/size mismatches | observed |
| Shard 1 vs `index.json` | 349 / 349, zero either-only | observed |
| All 131 shard headers via HTTP range — **223.4 KB, 0 errors** | 1658 tensors mapped, no payload | observed |
| `config.json` (4,745 B) | `Qwen4ExpForConditionalGeneration`, `qwen4_exp` | documented |

Payload downloaded so far: **1.04 GB of 360 GB (0.29%)**.
Artifacts: `reports/m4_1_shard1_header.json`, `reports/m4_2_model_map.json`.

---

## 2. Correction first: the SPEC already knew about PLE

My first pass bucketed **102.466 GB** as unclassified `layer.other`. It is PLE — 128 n-gram table shards of `[2500012, 160]`, 800 MB each, on layer 1.

`SPEC-002` line 51 already recorded this: *"128-shard PLE N-gram table (`51.20 B` params = `102.4 GB` BF16)"*, and line 53 explained the streaming consequence. **The spec was right; my classifier was wrong.** The header map now independently confirms the figure to the byte, which is worth having, but it is not a discovery.

What *is* new is the arithmetic in §4.

---

## 3. Confirmed model map (`observed`)

| Bucket | Tensors | GB | % |
|---|---:|---:|---:|
| `mlp.experts` — 512 stacked per layer | 96 | **241.592** | 67.1 |
| PLE n-gram table | 137 | **102.466** | 28.5 |
| `mtp` head (1 layer) | 31 | 5.214 | 1.4 |
| GDN `linear_attn` | 324 | 4.173 | 1.2 |
| `embed_tokens` / `lm_head` (untied) | 2 | 2.542 | 0.7 |
| hyper-connections (4-stream, lowrank 320) | 384 | 1.268 | 0.4 |
| QSA + sparse indexer | 108 | 1.235 | 0.3 |
| vision tower (shard 1 only) | 333 | 0.898 | 0.2 |
| shared expert / router | 192 | 0.598 | 0.2 |
| **total** | **1658** | **360.00** | |

Dense (all non-expert, non-PLE, non-vision language weights): **7.287 GB, 3643.5 M params**.

Layer pattern is a strict 3:1 hybrid — `GGGAGGGAGGGAG…` over 48 layers = **36 GDN + 12 QSA**, matching `full_attention_interval: 4`. Per expert: **4.915 M params, 9.8304 MB BF16**.

---

## 4. The finding: the expert pool does not fit, and `D2` is at risk

`24,576` routed experts at `Q4_G32` is **67.95 GB**. Usable DDR4 after dense weights and Windows is `~45.6 GB`. So:

| | Experts | GB |
|---|---:|---:|
| Fits in DDR4 (45.6 GB) | 16,493 | 45.59 |
| SPEC Tier 1B hot (VRAM `5.53 GB`) | 2,000 | 5.53 |
| **Covered** | **18,493** | **75.2%** |
| Cold tail on NVMe | 6,083 | 16.80 |

**`SPEC-002` line 130 states that "100% of all 24,576 routed experts fit inside `VRAM + 64 GB DDR4`".** By the spec's own table at lines 58–60, coverage is **75.3%**. The prose overstates; the table is correct. At `Q4_G32`, `67.95 GB` of experts cannot fit in `5.53 GB VRAM + 45.6 GB RAM` by any arrangement.

### What that costs per token

480 expert activations per token (top-10 × 48 layers), at the spec's own hit rates and bandwidths (`4.65 GB/s` NVMe, `30 GB/s` DDR4, `320 GB/s` VRAM):

| Config | VRAM | DDR4 | NVMe | Expert phase | Expert-phase ceiling |
|---|---:|---:|---:|---:|---:|
| SPEC as written (2,000 hot) | 0.3 ms | 29.7 ms | **70.6 ms** | **100.6 ms** | **9.9 tok/s** |
| 9 GB of VRAM for experts | 0.5 ms | 29.7 ms | 56.1 ms | 86.3 ms | 11.6 tok/s |

`D2 = 12 tok/s` allows **83 ms/token total**, including dense. The spec's Q4 plan spends `100.6 ms` on the expert phase alone — before a single dense layer runs.

Compressing the tail does not rescue it inside the spec's RAM budget:

| Plan | Total | Fits 45.6 GB? |
|---|---:|---|
| 16,500 warm Q4 + 6,076 tail **Q4** | 62.42 GB | no |
| 16,500 warm Q4 + 6,076 tail **Q3** | 58.68 GB | no |
| 16,500 warm Q4 + 6,076 tail **Q2** | 54.95 GB | no |
| **All 24,576 experts Q3_G32** | **52.84 GB** | **+dense Q8 = 56.71 GB — fits 64 GB with ~7 GB for Windows** |

`Q3_G32` everywhere is the only arrangement that makes the expert phase bandwidth-free: `1.03 GB/token` at DDR4 `30 GB/s` = `34 ms` → `29 tok/s` ceiling with enormous margin.

### And the theoretical number is not the real one

M3 already measured this path. At `10` experts per layer in split-plane, the depth canary ran **177.7 ms/token = 5.63 tok/s**. That is **0.256 ms per expert activation**, an effective **10.8 GB/s** — `2.8×` worse than the `30 GB/s` the plan assumes, and it matches M3's other finding: *one CPU expert per layer costs about as much as seven*. The cost is synchronisation, not bytes.

So the honest spread is:

| Basis | `tok/s` |
|---|---:|
| M3 measured, split-plane single-stream | **5.63** |
| M3 measured, `N=2` interleave (aggregate) | **16.15** (≈8 per stream) |
| SPEC Q4 plan, theoretical expert phase | 9.9 |
| All-Q3, theoretical expert phase | 29 |
| **`D2` target** | **12.0** |

**`D2` is not reachable by adding capacity. It is reachable by removing stalls** — larger hot set, all-Q3 residency, one-pass expert batching, and `MTP k=2` (`1.20×` measured) stacked. That is a design decision, not a packer setting.

---

## 5. Three gaps between the engine and the real checkpoint

| # | Gap | Evidence | Severity |
|---|---|---|---|
| 1 | **PLE n-gram lookup + injection** (layer 2, 137 tensors, 102.5 GB) | `rg` finds `ple_layer_ids` only in `model_spec.cpp:268` (parsed, unused); **no `ngram` match anywhere in `src/` or `shaders/`** | **blocking** — wrong logits from layer 2 on |
| 2 | **safetensors → `.n22` reader/packer** for real shards | only synthetic `.n22` writers exist | **blocking** |
| 3 | `mtp` head (31 tensors, 5.21 GB) not wired into the graph | M3 built the k=2 *GEMM*, not the module | deferrable |

Good news, already covered (`observed`): hyper-connections (`EmitHcPre`, `hc_norm`, `input_mix_weight_down/up`, `block_inject_weight`), sparse indexer (`index_qk_proj`, `q/k_layernorm`, budget + compress ratio), partial rotary (`rotary_dim = head_dim × 0.25`), stacked-expert router.

**PLE is nearly free at runtime.** 8 row lookups × 2560 dims × 2 B = **40 KB per token** (`inferred`). It is the cheapest 28% of the model and belongs on the slowest tier with a row cache — it does not enter the `D2` arithmetic at all. It simply has to be *implemented*.

**M-RoPE** (`mrope_interleaved: true`, sections `[11,11,10]`): for text-only input all three position streams are identical, so it collapses to plain RoPE and the shader's split-half pairing is correct (`inferred`). Vision would need re-checking.

---

## 6. Recommendation: do not start the 178 GB pack yet

Two of the three gaps are blocking, and gap 1 decides the layout of 102 GB — packing first means packing PLE twice.

There is also a decisive test already on disk. Shard 1 holds **all of layer 0's real GDN tensors plus the hyper-connection mixer** — 142 MB of real BF16 weights, already downloaded and hash-verified.

1. **Write the C++ safetensors reader** (header parse, tensor slice extraction, BF16 → f32).
2. **Re-run the M2 layer-0 equivalence suite against real BF16 weights.** That converts a synthetic-weight pass into a real-weight pass for the price of code, not bandwidth, and proves the reader.
3. **Implement PLE**, then pick the expert quant from measured cold-miss cost, then pack.

---

## 7. Decision needed (`6700XT`) — **A CHOSEN, steps 1–2 done (see §8)**

The expert-capacity arithmetic is the fork. Everything downstream depends on it.

- [ ] **A — Reader + real-weight layer-0 verification first.** No new download. Proves the pipeline before spending 360 GB.
- [ ] **B — All-experts `Q3_G32`, fully RAM-resident.** Clears `D2` with margin (29 tok/s theoretical ceiling); accepts quant quality risk on a 512-expert router.
- [ ] **C — Keep `Q4_G32`, accept ~10 tok/s.** Quality-first, `D2` missed, `D2` renegotiated.
- [ ] **D — Mixed usage-ranked Q4 hot / Q3 tail.** Best bandwidth per byte of quality, most complex, needs real routing data first.

My read: **A, then D.** A costs no bandwidth and gives the real-weight ground truth that makes any quant decision evidence-based rather than a guess. D is the right end state, but it needs real routing frequencies — which the layer-0 verification run can start producing.

---

## 8. Progress after this preflight (appended 2026-11-27)

`6700XT` chose **A**. Steps 1–2 of §6 are done; the pack is still not started.

| Item | Result | Label |
|---|---|---|
| `src/io/safetensors.{h,cpp}` — header parse, dtype/shape/offset validation, on-demand slice reads, BF16/F16/F32/F64 → f32, `ReadRaw` for the packer | builds clean | observed |
| Layer 0 GDN + hyper-connection vs M2 TMFX oracle, from official shard 1 | **13/13 exact, 129,126,848 B, worst `\|diff\| 0.000e+00`** | observed |
| Layer 3 QSA + indexer + hyper-connection vs M2 TMFX oracle, from official shard 82 | **18/18 exact, 128,559,616 B, worst `\|diff\| 0.000e+00`** | observed |
| Negative controls (random bytes, truncated header) | **2/2 rejected** | observed |
| Coverage invariant (every non-stacked layer tensor in the shard must be compared) | **0 uncovered on both layers** | observed |
| M2 regression gate after the new build target | **ALL M2 GATES PASS**, 48.8 s | observed |
| Shard 82 download + hash | `1,935,433,136 B`, `0fe8d836…e7a9`, matches LFS oid | observed |

Evidence: `reports/m4_3_reader_l0_gdn.json`, `reports/m4_3_reader_l3_qsa.json`, `reports/m2_layer_verify.json`.
Commit `2aba199`.

**Still open:** PLE (§5 gap 1) is the next blocking item, then the packer, then the quant decision with
real routing data. The `D2` arithmetic in §4 is unchanged by any of this — it is a capacity fact, not a
code defect.

`approved_by:` __________  `approved_at:` __________  `approval_note:` ______________________

`approved_by:` __________  `approved_at:` __________  `approval_note:` ______________________
