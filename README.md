# 6700XT Taylormade

Clean-slate, zero-ML-framework C++20 LLM inference engine specialized for the **AMD Radeon RX 6700 XT (`gfx1031` / Navi 22 / RDNA 2)** on native Windows 11.

Governing specification: [SPEC-002-taylormade.md](SPEC-002-taylormade.md).

## Build & Run Milestone 1 Verification Suite

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1
.\build\n22_probe.exe     reports\m1_1_device_probe.json
.\build\n22_m12_cache.exe reports\m1_2_cache_sweep.json
python .\scripts\m1_2_hip_slc_probe.py reports\m1_2_hip_slc_probe.json
.\build\n22_m13_gemv.exe  reports\m1_3_gemv_bench.json
.\build\n22_m14_io.exe    reports\m1_4_io_bench.json
```

**Toolchain (`observed` 2026-11-26):** VS 2022 Build Tools 17.14 (`cl.exe` 19.44.35230), CMake 4.4.4, Ninja 1.12.1 (VS-bundled), Windows SDK `10.0.26100.0` (`dxc.exe` 1.9.2602.17), local `Microsoft.Direct3D.DirectStorage` 1.3.0 in `packages/DirectStorage/` (gitignored).

## Milestone 1 Results (`4/4` Stages PASS — `Observed` 2026-11-26)

| Stage | Target | Key Measured Result (`SANDBOX`) | Evidence |
| :--- | :--- | :--- | :--- |
| **M1.1** | DX12 Device Lock (`0x1002:0x73DF`), Caps, WDDM Residency, Wave32 Proof | **6/6 PASS.** Adapter `#1` locked (skipping `#0` Basic Render Driver under RDP); FL `12_2`, **SM `6.8`**, **ReBAR `GPUUploadHeap = 1`**; WDDM `LOCAL` budget `11,474 MiB`, reservable `5,865 MiB`; `256/256` threads confirmed in 32-lane waves. | `reports/m1_1_device_probe.json` |
| **M1.2a** | Multi-Point Infinity Cache (`MALL`) Sweep (`4..512 MiB`) | **`1,425.8 GB/s`** at `48–64 MiB` (**3.77×** GDDR6) -> **`736.1 GB/s`** at `96 MiB` cliff -> **`377.9 GB/s`** (`98.4%` of `384 GB/s` wire limit) at `160–512 MiB`. | `reports/m1_2_cache_sweep.json` |
| **M1.2b** | Windows HIP `gfx1031` `SLC=1` Cache-Protection Falsification | 48 MiB KV Pass-1: `1,438.1 GB/s` (no weights) -> **`398.5 GB/s`** (temporal 512 MiB weights) vs **`396.9 GB/s`** (`asm slc`) vs **`395.7 GB/s`** (`asm glc slc dlc`). **Falsifies cross-layer KV pinning; confirms DX12 HLSL loses nothing vs. HIP.** | `reports/m1_2_hip_slc_probe.json` |
| **M1.3** | Wave32 `Q4_G32` GEMV (`4.5 bpw`) + WDDM 48-Layer Dispatch Wall | `max_abs_err = 0.0` vs FP64 ref (`seed=6700`). Padded `33`-stride LDS + 4-row tiling jumped speed from `209 GB/s` (32-way LDS bank conflict) to **`566.6 GB/s` Hot MALL** and **`320.8–333.0 GB/s` Cold GDDR6 (`86.7%` peak)**. Single batched cmdlist cut 48-layer WDDM overhead from `2.961 ms` -> **`0.053 ms`**. | `reports/m1_3_gemv_bench.json` |
| **M1.4** | Dual-NVMe -> VRAM Expert DMA (`2.765 MB` Qwen 3.8 Q4 Experts) | Striped `C:+D:` into VRAM: **DirectStorage 1.3.0 = `4.65 GB/s`** (`0.59 ms/expert`, `GDeflate GPU_OPT=1`); **Win32 + CopyQueue = `4.61 GB/s`**; **Win32 `ReadFile` direct into ReBAR `GPU_UPLOAD` ptr = `4.59 GB/s`** (`ok=1, winerr=0`, zero queues!). | `reports/m1_4_io_bench.json` |

## Build & Run Milestone 2 Verification Suite

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1
.\build\n22_m2_verify.exe reports\m2_layer_verify.json
```

*(Note: `test_data/qwen38_m2/` slices for real Layer 0 GDN and Layer 3 QSA can be refreshed via `uv run python .\scripts\fetch_m2_qwen38_slice.py`.)*

## Milestone 2 Results (`ALL GATES PASS` — `Observed` 2026-11-27)

- **Gate `I1` (Zero Hardcoded Model Constants):** **PASS** (`0` dimension literals across `src/core/`, `src/pack/`, and `shaders/m2_*.hlsl`).
- **Equivalence Suites (`6/6 PASS`, `seed = 6700`):**
  - Compute exactness (`vs_dequant` GPU/AVX2 vs CPU FP32 reference): **`4.26e-7` to `5.71e-7`** relative L2 (`cos = 1.000000`) across all 6 synthetic and real `Qwen/Qwen3.8-Flash-Next` Layer 0 (GDN) + Layer 3 (QSA) suites.
  - Continuous BF16 match (`Q8_G32` + `F32` router/gating): **`0.0131`** rel L2 (`cos = 0.99991`) on Layer 0 and **`0.0146`** (`cos = 0.99989`) on Layer 3.
  - Mixed `D1 = Option B` (`Q8 + F32 + 80% Q4_G32 + 20% Q3_G32`): `0.0754` matched / `0.1137` free (`cos = 0.9935`) on Layer 0; `0.0491` (`cos = 0.9988`) on Layer 3.
- **`K2` / `I6` Split-Plane 100-Rep Benchmark (`Qwen3.8` Layer 0, 3 GPU Q4 + 4 CPU Q4 + 3 CPU Q3):**
  - **GPU Dense Alone:** `0.352 ms/layer` (`245.7 GB/s`, `59.2 tok/s` 48L ceiling).
  - **Arm 1 (GPU-Only ReBAR Upload):** `2.652 ms/layer` => `7.9 tok/s` (48L).
  - **Arm 2 (Sequential GPU -> CPU AVX2):** `2.213 ms/layer` (`gpu 1.432 + cpu 0.777`) => `9.4 tok/s` (48L).
  - **Arm 3 (Concurrent Split-Plane):** `2.020 ms/layer` (`fused 1.891 ms`) => **`10.3 tok/s`** (**`11.0 tok/s` fused**) — **+31% faster than Arm 1 ReBAR upload (`K2 PASS`)**.
  - **Concurrent DDR4 Bandwidth (`I6`):** `26.1 GB/s` standalone -> `26.1 GB/s` concurrent with active GPU dispatches (`0` CPU slowdown; concurrent GPU+CPU 1-list step completed in `0.670 ms`). Evidence: `reports/m2_layer_verify.json`.

## Milestone 3 — Depth-Loop Canary (`Observed` 2026-11-27)

```powershell
.\build\n22_m31_depth.exe reports\m3_1_depth.json
$env:TM_M31_GPU_ONLY=1; .\build\n22_m31_depth.exe reports\m3_1_gpu_only.json
```

Runs a **full 48-layer token pass** in the model's real `3:1` pattern (36 GDN + 12 QSA) from the
real `Qwen3.8-Flash-Next` Layer 0 / Layer 3 fixtures. Weights repeat across depth; shapes, layer
mix, KV/GDN state updates and expert traffic do not. This measures **orchestration cost**, not
model quality.

| Schedule | ms/token (48L) | tok/s | dense | expert | combine | submits | Determinism |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **S1** — 3 submits/layer, hyper via CPU each layer | `249.1` | `4.01` | `142.0` | `53.1` | `7.2` | `192` | bit-identical |
| **S2** — 2 submits/layer, combine fused into next dense | `177.7` | `5.63` | `122.0` | `51.9` | `0.1` | `145` | bit-identical |

- **Fusion is real and safe:** S2 is **28.7% faster** than S1 and emits the **identical** output hash
  (`d58d9944…`), so the fused residual schedule is numerically equivalent (`I7`).
- **Honest routing:** the fixtures carry only the experts real calibration traffic touched (66 of 512
  for L0, 41 for L3). The router now takes a **0/1 availability mask**, so all 10 top-k slots land on
  experts that exist (`100%` present) instead of vanishing into a 97%-empty table. Unmasked, the same
  run reported an optimistic `22.4 tok/s` while silently dropping 97% of expert work — that number is
  withdrawn.
- **`D2` status depends on where the experts live** — see the split-plane gate below.
- **Fixed overhead is smaller than assumed:** replacing the per-layer blocking upload with a staged
  copy recorded inside the expert list (`1a`) moved S2 from `177.7` to `174.6 ms/token` (~1.7%), so
  submit count is *not* the dominant cost. Dispatch fusion (`1b`) is therefore deprioritised.

### Split-plane gate (`Observed` 2026-11-27) — the decisive result

Same 48-layer chain, same routed expert set (all 10 present), only the residency differs:

| Expert residency | S2 ms/token | tok/s | dense | expert | GDN dense | QSA dense |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 hot VRAM + 7 AVX2 DDR4 | `177.6` | **`5.63`** | `125.2` | `51.9` | `2.27 ms` | `3.55 ms` |
| All present in VRAM (66/41) | `54.6` | **`18.32`** | `40.3` | `12.7` | `0.78 ms` | `1.01 ms` |

**3.2× difference, identical arithmetic, bit-identical output hash per config.** The CPU plane is not
merely slower — it drags the GPU down with it:

- **Clock-ramp probe (same GDN dense pass):** `0.673 ms` back-to-back vs `2.931 ms` after a 50 ms idle
  gap → **4.36× idle penalty**. When the AVX2 plane runs, the GPU is idle for ~0.75 ms/layer and comes
  back at a low clock, so every following kernel pays the ramp again.
- **Implication (`inferred`):** the split-plane schedule is self-defeating at this working-set size.
  The fix is not "delete the CPU plane" (24,576 real experts cannot all fit in 12 GB) but **never leave
  the GPU idle while it runs** — i.e. keep a second token in flight so another layer's dense pass fills
  the gap. That is token-level batching / MTP, not kernel tuning.


### M3.3 — N-stream interleave scaling (`Observed` 2026-11-27)

```powershell
.\build\n22_m33_interleave.exe reports\m3_3_interleave.json
```

Pipelines N independent streams so one stream's dense pass covers another's AVX2 expert wait.
The binary measures `N = 1, 2, 4` through the same code path:

```
s dense(L) -> [retire pending: wait experts + combine] -> s experts(L)
           -> next stream's dense(L) overlaps that expert batch
```

| Streams | ms/token | tok/s aggregate | tok/s per stream | vs N=1 | Determinism |
| ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `177.3` | `5.64` | `5.64` | 1.00× | bit-identical |
| **2** | **`61.9`** | **`16.15`** | **`8.08`** | **2.86×** | bit-identical |
| 4 | `66.8` | `14.98` | `3.74` | 2.66× | bit-identical |

- **Correctness:** every stream hashes exactly to its solo run in all three configs (`I7`). The
  interleave changes scheduling only.
- **The idle-gap thesis holds:** keeping the GPU fed recovers almost the entire `4.36×` clock-ramp loss
  *without* moving a single expert out of DDR4.
- **It saturates at 2 and regresses at 4 (`observed`).** Four streams already exceed what the single
  AVX2 pool can feed: expert batches serialise (`~0.75 ms` each), so extra streams add cache/state
  pressure without adding overlap. **This is the number that bounds MTP `k`:** verify 2 draft tokens,
  not 4, unless the CPU plane changes.
- **Read the aggregate correctly:** `16.15 tok/s` is throughput across two sequences, so each advances
  at `8.08 tok/s`. It is **not** a single-conversation `D2` pass. Applied to one sequence, the same
  overlap is speculative/MTP verification — that is the M4 lever.


### M3.4 — MTP k=2 dense-path feasibility (`Observed` 2026-11-27)

```powershell
.\build\n22_m34_m2_probe.exe reports\m3_4_m2_probe.json
```

New `m3_gemm_q8_m2` shader (weights read once, two activation rows, 16.9 KiB LDS), plus a `float4`
LDS variant (`m3_gemm_q8_m2_v2`). Runs the two largest GDN dense projections (`in_proj_qkv` +
`in_proj_z`, 42.5 MiB of Q8) as two M=1 passes vs one M=2 pass. **264 MiB MALL flush before every
arm** — without it the 42.5 MiB working set sits in the 96 MB Infinity Cache and the probe reported
`417 GB/s`, above the `384 GB/s` wire limit:

| Path (MALL flushed) | ms/pair | ms/token | effective GB/s |
| :--- | ---: | ---: | ---: |
| M=1, two passes | `0.255` | `0.127` | `349.8` |
| M=2 v1 (scalar LDS) | `0.216` | `0.108` | `206.7` |
| M=2 v2 (float4 LDS) | `0.212` | `0.106` | `210.5` |
| **Per-token gain** | | **`1.20×`** | |

- **Exact:** `2.98e-08` / `4.47e-08` max abs difference vs the M=1 results; v2 matches v1 to
  `4.47e-08`. Both two-row paths are arithmetic-neutral.
- **`1.20×`, not `2×`:** halving weight traffic exposes LDS pressure — effective bandwidth falls
  `349.8 -> 210.5 GB/s`.
- **`float4` bought 2%, not 4×** (`206.7 -> 210.5`): the kernel is limited by LDS *bytes*, not LDS
  *instructions*. Halving bytes needs fp16 activations, which would break the exactness gate.
- **Correction:** an earlier unflushed run reported `1.48×`. That was a clock/cache artefact; the
  flushed number supersedes it.
- **Consequence for `D2`:** only the dense portion batches, so `k=2` alone takes a split-plane token
  from `177` to ~`156 ms` (dense `125.2 -> 104` + expert `51.9`), i.e. ~`6.4 tok/s`. Not `12`.

### M3.5 — Expert placement sweep (`Observed` 2026-11-27)

`TM_HOT=<n>` selects how many of the fixture's 66 (GDN) / 41 (QSA) experts stay GPU-resident; the rest
run on the AVX2 plane. Same 48-layer chain, same masks, all runs bit-identical to their own solo:

| Hot experts (of 66) | N=1 single-stream | N=2 aggregate |
| ---: | ---: | ---: |
| 3 (canary default) | `5.49` | `15.01` |
| 5 | `5.50` | `15.02` |
| 7 | `6.09` | `16.40` |
| 10 | `5.68` | `15.01` |
| **66 (all present)** | **`16.78`** | `16.50` |

- **Placement alone buys almost nothing** (`5.49 -> 5.68` for 3 -> 10 hot). The router spreads over all
  66 present experts, so an arbitrary hot subset rarely captures the actual picks. Only *full*
  residency changes the regime: `16.78 tok/s` single-stream.
- **Interleave is what makes partial residency affordable** (`5.5 -> 15`), and it adds nothing once
  everything is resident (`16.78 -> 16.50` aggregate).
- **Design implication (`inferred`):** for the real model, residency must be **usage-ranked** (LRU by
  observed routing frequency), not "first N experts". A larger VRAM hot set helps only to the extent it
  covers the routed distribution.


### M3.6 — Routing concentration & temporal locality (`Observed` 2026-11-27, proxy inputs)

```powershell
.\build\n22_m36_routing.exe reports\m3_6_routing.json
```

Full 48-layer chain over 32 synthetic tokens, recording every router top-k. **Proxy caveat:** activations
come from the deterministic synthetic sequence, not real text, and the fixtures only hold the 66 (GDN) /
41 (QSA) experts real calibration traffic touched.

| Metric | GDN | QSA |
| :--- | ---: | ---: |
| Distinct experts hit (of present) | 39 / 66 | 22 / 41 |
| Coverage of slots, top 8 % resident | 29.3 % | 10.0 % |
| Coverage of slots, top 16 % resident | 54.6 % | 30.0 % |
| Coverage of slots, top 32 % resident | 83.3 % | 68.2 % |

- **Temporal locality is very high:** consecutive-token top-10 overlap is **9.11 / 10** across all
  layers. Whatever gets resident stays useful for the next token, which validates an LRU-style hot set
  (`observed` on this input distribution).
- **Concentration is only moderate:** the top 16 % of experts covers ~55 % (GDN) / ~30 % (QSA) of slots.
  So a Tier 1B sized at ~8 % of the table (`~2000 / 24576`) would realistically absorb only ~10–30 % of
  expert slots, leaving the split plane load-bearing for the rest (`inferred`).
- **Design consequence:** keep the split plane, keep the interleave that makes it affordable, and rank
  residency by observed frequency rather than by expert id. Do not expect VRAM alone to remove the
  DDR4 path.

### M3.7 — LRU residency prototype (`Observed` 2026-11-27)

```powershell
.\build\n22_m37_lru.exe reports\m3_7_lru.json
```

Adaptive hot set per layer type, updated from the routing that actually happened; residency selects the
GPU path vs the AVX2 path (all weights are in VRAM, so this models the *compute* consequence).

| Cap | Policy | tok/s | hit rate |
| ---: | :--- | ---: | ---: |
| 8 | static | 7.08 | 74.1 % |
| 8 | LRU | 7.24 | 74.0 % |
| 16 | static | 7.87 | 96.3 % |
| 16 | LRU | 7.68 | 96.1 % |
| 32 | static | 7.96 | 99.6 % |
| 32 | LRU | 8.09 | 99.2 % |
| 66 | LRU | 8.17 | 99.2 % |

- **Hit rate is easy:** with `9.11/10` token-to-token stability, 8 adaptive slots already cover 74 % of
  routed slots and 16 cover 96 %. Tier 1B-sized residency would clear ~96 % after warmup — better than
  the static coverage curve in M3.6 suggested.
- **Throughput does not follow:** `74 % -> 99 %` hit rate buys `7.08 -> 8.17 tok/s` (+15 %). **One CPU
  expert per layer costs nearly as much as seven**, because the cost is the per-layer synchronisation,
  not the CPU compute. That single fact explains M3.5 (placement) and M3.7 (hit rate) together.
- **LRU ≈ static** on this workload: routing here is dominated by a small stable set, so a static
  first-N set scores the same. No evidence that smarter eviction helps.
- **Conclusion:** partial residency is not a throughput lever. Only two things move the number —
  **zero CPU experts** (`16.78 tok/s` when everything is resident) or **overlapping the wait**
  (`15.01 tok/s` interleaved with a 3/7 split).

### M3.8 — QSA attention cost attribution (`Observed` 2026-11-27)

```powershell
.\build\n22_m38_attn_cost.exe reports\m3_8_attn_cost.json
```

Same QSA layer, dense pass measured with and without the GQA attention dispatch (positions 8–55):

| Measurement | ms |
| :--- | ---: |
| Dense pass with attention | `2.261` |
| Dense pass without attention | `1.756` |
| **Attention** | **`0.505` (22.3 % of the QSA dense pass)** |

- **Attention is not the token's bottleneck.** `0.505 ms × 12` QSA layers ≈ `6 ms` of a `~177 ms`
  token (~3 %). The projections dominate.
- **It is single-threaded, not dispatch-bound.** `mode 2` runs the QK reduction and softmax in one
  thread per head, so batching two query positions through it would *double* the serial work rather
  than amortise it. The right fix, if any, is to parallelise that reduction — not to build a
  two-row verify kernel.
- **Block-verify conclusion:** a two-position QSA path is **not warranted on this evidence**. Verifying
  a draft pair can simply run the existing single-position attention twice, which is already causally
  correct; the speed question is the `0.5 ms` serial reduction, not batching.

### M3.9 — End-to-end gate: assets and oracle (`Observed` 2026-11-27)

The exit gate needs a tokenizer, a sampler, a server, and a model to run. Assets now in place:

```powershell
uv run --no-project python .\scripts\fetch_tokenizer.py
```

| Asset | Status |
| :--- | :--- |
| `tokenizer.json` (Qwen3.8-Flash-Next) | fetched, `12,809,320 B`, SHA-256 `0997f410…b9f3`, BPE `248044` vocab / `247587` merges |
| Reference encodings | `specs/tokenizer_vectors.txt` (6 curated) + `specs/tokenizer_vectors_extra.txt` (78 generated) |
| **C++ tokenizer** | `src/core/tokenizer.{h,cpp}` — **`6/6` and `78/78` exact** vs HF, decode round-trips on all of them |
| **Sampler** | `src/core/sampler.{h,cpp}` — temp 0 argmax, nucleus sampling from a seeded xorshift (`seed = 6700`) |
| **Server** | `src/serve/n22_serve.cpp` — `/health`, `/v1/models`, `/v1/chat/completions` (SSE + JSON), Qwen chat template |
| Model weights | **missing** — M4 (~360 GB); server runs a `StubModel` through the `IModel` seam |

```powershell
.\build\n22_serve.exe 8199            # stub model (plumbing only)
.\build\n22_serve.exe 8199 --graph    # real graph behind the API
```

Verified (`observed`): `/health` returns `status=ok`, `/v1/models` lists the model, a non-stream call
returns generated text with `prompt_tokens`/`completion_tokens`, and a streaming call returns HTTP 200
with 12 SSE `data:` frames plus `[DONE]`. With `--graph`, `/health` reports
`model=taylormade-synthetic-graph` and the same two calls run the full
`tokenize -> embed -> GDN+QSA -> norm -> lm_head -> sample` chain before streaming. The stub's output
starts mid-phrase because its pattern index is driven by total history length — cosmetic, and absent in
graph mode.



The port reproduces the Qwen `Split` regex for ASCII, including its backtracking behaviour on
`\s+(?!\S)` (a run followed by text yields all but its last whitespace character — that one detail was
the difference between 5/6 and 6/6). `scripts/build_tokenizer_txt.py` flattens `tokenizer.json` into
`vocab.txt` / `merges.txt` / `specials.txt` so the engine needs no JSON parser.

**Non-ASCII:** Unicode general-category tables (`L*`, `M*`, `N*`, White_Space) are generated into
`src/core/unicode_class.h` by `scripts/gen_unicode_tables.py`, and the splitter works on codepoints.
**NFC normalization** is applied before splitting via the OS implementation (`NormalizeString`), matching
Qwen's normalizer exactly. Oracles: **`6/6`**, **`78/78`**, and **`20/20`** multilingual
(`specs/tokenizer_vectors*.txt` — CJK, Cyrillic, Arabic, Devanagari, Greek, Hebrew, Thai, fullwidth,
emoji, NFD input). Streaming deltas are UTF-8 boundary-safe, so SSE frames never carry a split sequence.




### M3.10 — Synthetic graph orchestration (`Observed` 2026-11-27)

```powershell
.\build\n22_graph_canary.exe reports\m3_10_graph.json 8
```

A full graph on real kernels with no downloaded weights: tokenize → embed → **GDN layer → QSA layer** →
final norm → lm_head → argmax sample → detokenize. Architecture is `specs/synthetic_tiny.model_spec.json`
(hidden 256, 2 layers, 16 experts, vocab 1024); weights are deterministic at `seed = 6700`.

| Result | Value |
| :--- | ---: |
| Prompt ids | `"Hello, world!"` → 4 |
| Generated ids | `670 383 610 882 447 975 888 719` |
| Time | 61.8 ms for 8 tokens |
| Determinism | **bit-identical across two runs** (after resetting KV/GDN state per sequence) |

Output text is gibberish by construction (random weights); the point is that the orchestration is
real: routing, expert dispatch, residual combine, norm and logits all execute through the same kernels
M2 validated. Embedding is a host-side table gather and the final RMSNorm is host-side; the layers and
`lm_head` run on the GPU.

### Fixed on the way: AVX2 worker-pool hang (`Observed`)











`CpuAvx2Worker` could **re-run a batch** (the spin-then-wait path fell through with a stale
generation) and then deadlock its own phase-1 barrier: 10 threads spinning, main blocked in
`WaitBatch()`. The M2 suite burned **10.5 h of wall clock** before being killed; after the fix the same
suite completes in **42 s** with byte-identical results. The worker count is also captured before any
thread starts instead of reading `threads_.size()` while that vector is still growing (`UB`).

### Known traps added

- `UploadImmediate()` opens and submits **its own** command list. Never call it (or anything that
  uploads) between `BeginList()` and `Submit*()`.
- The AVX2 workers read `CpuExpertJob` and input buffers asynchronously, so those buffers must outlive
  the call that starts the batch.

---

## Corrections from adversarial review (`Observed` 2026-11-27)

An independent review (`reports/CODE_REVIEW_2026-11-27.md`) found five issues. Three were
fixed the same day; two remain open.

### Fixed

1. **PLE decode was broken.** `PleLayer::Forward` had no convolution history, so on a
   one-token decode step three of the four dilated taps fell into the zero pad. The test had
   only ever run a `T = 10` prefill, so it passed. `Forward` now carries a
   `short_conv_state_len()` history across calls; `ResetState()` clears it.
   `n22_ple_layer_test` gained the check that should have existed: **one-token decode steps
   must reproduce the prefill**, now `rel_L2 0.000e+00` (bit-identical). A sentinel re-runs a
   prefill without resetting and requires the result to *differ* (`1.58e-01`), so a stateless
   implementation cannot pass the decode check by accident.
2. **`key_proj` / `value_proj` used the wrong input width** — `hidden` where `ple_embed_dim`
   was meant. Both are 2560 in this model, so the numbers were right by coincidence. Now
   correct by construction, and the same fix removed a genuine out-of-bounds write to
   `value_` (indexed with the `hc_hidden` stride into a `hidden`-strided buffer).
3. **The accuracy gate forbade the spec's own store.** A single global
   `rel_L2 < 0.10 && cos > 0.99` rejected `Q3_G32` experts at `1.81e-1`, so
   `--expert-quant cold` exited 1 — the exact configuration decision D1 requires. Bands are
   now per quant (`F32` exact, `Q8 < 0.02`, `Q4 < 0.12`, `Q3 < 0.25`), sized as "a broken
   quantiser trips it, a known-good one does not".
4. **The expert-skip exemption hid a real defect.** `n22_st_test` skipped every
   `.mlp.experts.` oracle tensor, so 41 per-expert tensors went unchecked. Comparing them
   against the stacked tensor's byte range found one corrupted: `down_proj.207` differed
   from the hash-verified shard in **4,090 bytes** of a repeating `870709c0` dword. The
   fixture was repaired from the shard and the test now slices instead of skipping —
   **59/59 exact** on layer 3 (18 direct + 41 expert slices).

Note the review's description of that corruption was partly wrong: the damage sits at
offset `0x8bb` *inside* a page and spans a page boundary, not in an aligned page, so the
implied page-overwrite mechanism is not the mechanism.

### Still open

- **QSA shader LDS is sized by literal.** `groupshared float s_scores[1024]`,
  `s_buf[256]`, `s_iq[4 * 128]` are hardcoded in an audited file. `CheckInvariantI1` scans
  it but its forbidden-token list only contains `{2560, 10240, 6144, 248320, 2764800}`, so
  `1024` and `256` pass. Over `seq_len = 1024` the shader overruns.
- **The sparse indexer has no coverage at all.** Every M2/M3 run uses `seq_len <= 64`
  against `indexer_budget = 2048`, so the visibility mask is all ones in every test and the
  top-K block selection never executes. M3's attention numbers describe dense attention
  only.
- **Packer role drift and half-layer stores.** `block_inject_weight` and
  `shared_expert_gate` pack to `Q8_G32` where M2 validated `F32`; a single-shard pack
  produces a structurally valid but incomplete layer (layer 3's store lacks all 512
  `gate_up_proj`). `graph_model.cpp` uses `final_norm` on branch 0 where the global
  `hyper_connection_mixer` belongs.

---

## Milestone 4 — Real model map and safetensors reader (`Observed` 2026-11-27)

Preflight only. No store build yet, and no benchmark numbers — the point of this stage is to replace
assumptions about the checkpoint with measurements.

### The whole model mapped from 223 KB of headers

`safetensors` puts a JSON header at the front of every shard, so the full tensor map is available
without touching a single weight byte. Fetching **only the headers** of all 131 shards by HTTP range
request cost `223.4 KB` and yielded all `1,658` tensors:

| Bucket | Tensors | GB | % |
|---|---:|---:|---:|
| `mlp.experts` — 512 stacked per layer | 96 | **241.59** | 67.1 |
| PLE n-gram table (128 shards of `[2500012, 160]`) | 137 | **102.47** | 28.5 |
| `mtp` head | 31 | 5.21 | 1.4 |
| GDN `linear_attn` | 324 | 4.17 | 1.2 |
| `embed_tokens` + `lm_head` (untied) | 2 | 2.54 | 0.7 |
| hyper-connections (4-stream, lowrank 320) | 384 | 1.27 | 0.4 |
| QSA + sparse indexer | 108 | 1.24 | 0.3 |
| vision tower (all of it in shard 1) | 333 | 0.90 | 0.2 |
| shared expert + router | 192 | 0.60 | 0.2 |
| **total** | **1658** | **360.00** | |

Layer pattern is a strict 3:1 hybrid, `GGGAGGGAGGGAG…` over 48 layers — **36 GDN + 12 QSA**, matching
`full_attention_interval: 4`. Per routed expert: `4.915 M` params, `9.8304 MB` BF16, `2.7648 MB` at
`Q4_G32`.

**Consequence for the tier plan:** `24,576` experts at `Q4_G32` is `67.95 GB` against `~45.6 GB` of
usable DDR4, so coverage is `75.3%`, not 100%. At the spec's own hit rates and bandwidths the expert
phase alone is `100.6 ms/token` → `9.9 tok/s` ceiling, under the `D2 = 12.0` bar. `Q3_G32` for the cold
tail is what closes it. Full arithmetic in `reports/M4_PREFLIGHT_2026-11-27.md`.

### Safetensors reader, verified against the M2 oracle

`src/io/safetensors.{h,cpp}` parses the header only (8-byte length + JSON), validates dtype/shape/offset
consistency, and reads individual tensors on demand with a seek. BF16/F16/F32/F64 convert to f32;
`ReadRaw` hands the packer untouched bytes. No external JSON dependency.

Correctness is pinned to the M2 TMFX fixture, which already holds verified real BF16 weights:

```powershell
# layer 0 GDN + hyper-connection, from the official shard
.\build\n22_st_test.exe "D:\taylormade_m4\raw\model-00001-of-00131.safetensors" `
    "test_data\qwen38_m2\layer0_gdn.bin" 0 "reports\m4_3_reader_l0_gdn.json"

# layer 3 QSA + sparse indexer, from the official shard
.\build\n22_st_test.exe "D:\taylormade_m4\raw\model-00082-of-00131.safetensors" `
    "test_data\qwen38_m2\layer3_qsa.bin" 3 "reports\m4_3_reader_l3_qsa.json"
```

| Layer | Tensors compared | Bytes | Worst \|diff\| | Negatives | Result |
|---|---:|---:|---:|---:|---|
| 0 — GDN + hyper-connection | 13/13 | 129,126,848 | `0.000e+00` | 2/2 | **PASS** |
| 3 — QSA + indexer + hyper-connection | 18/18 | 128,559,616 | `0.000e+00` | 2/2 | **PASS** |

Both shards were hash-verified against their LFS oids (`3a092d3a…`, `0fe8d836…`). The test also enforces
**coverage**: every non-stacked tensor of that layer present in the shard must have been compared, so a
name-mapping bug cannot masquerade as "nothing to do". Stacked 3-D expert tensors are skipped by design
because the packer slices them by byte offset. Negative controls reject random bytes and a truncated
header — a reader that silently accepts anything cannot pass.

Both downloaded shards are representative rather than arbitrary: shard 1 is `86%` vision tower (skippable
for text), and shard 82 carries layer 3's attention plus one stacked expert tensor.

### Still blocking the store build

1. **PLE is implemented and verified** (see below). The packer still has to write the 102 GB table as a row-sharded store, but the addressing and the layer maths are proven.
2. **No safetensors → `.n22` packer.**
3. **`mtp` head not wired into the graph** (`5.21 GB`, deferrable).

Runtime cost of PLE is negligible once built: 8 n-gram row lookups × 2560 dims × 2 B ≈ `40 KB/token`.

---

## PLE — the 102 GB lookup table (`Observed` 2026-11-27)

PLE is 28.5% of the model and reads like the hardest part. It is actually the cheapest
tier: the table is *row-addressed*, so a token touches ~5 KB regardless of its size.

### What it actually is

`transformers/models/qwen4_exp/modeling_qwen4_exp.py` defines it exactly. 16 heads
(`(ngram_size-1) × heads_per_ngram` = 2 × 8): 8 bigram and 8 trigram hashes, each
`ngram_vocab_size_base = 20,000,000` entries wide, each entry `ple_embed_dim / 16 = 160`
dims. Total rows `320,001,536`, stored as 128 contiguous row-shards of `2,500,012`, and
`320,001,536 × 160 = 51.20 B` parameters — the spec's figure to the byte.

Per token: `mixed = tok[t]·m0 [XOR tok[t-1]·m1 [XOR tok[t-2]·m2]]`, then per head
`floor_mod(mixed, head_vocab_size[h]) + head_offset[h]`. All constants
(`layer_multipliers`, `ngram_heads_vocab_sizes`, `ngram_heads_offsets`) are **stored in
the checkpoint**, so no seed is needed at runtime.

Then the injection: key/value projections, a per-branch gate from key·query agreement,
and a dilated depthwise convolution (kernel 4, dilation 3) so the injected features
carry local context — into all four residual branches.

### Verification, three independent ways

1. **Geometry from the algorithm reproduces the checkpoint.** Deriving the primed vocab
   sizes and offsets from `ngram_vocab_size_base` and comparing against the tensors
   fetched from shards 5 and 37 by byte range: exact match on all 16 sizes and all 16
   offsets. Brute-forcing `config.seed` reproduces the stored `layer_multipliers` at
   **seed 1234**, unique in `0..200,000`.
2. **Indexer vs oracle** — `n22_ple_index_test`: **10/10 cases, 1024 index values
   exact**, covering an EOS mid-sequence, leading EOS, maximum token ids, zero tokens and
   cross-call continuation. Plus 8 structural checks and 3 sentinels (perturbing a
   multiplier must change the indices; every index must land inside the table; row→shard
   round-trips at boundaries). `reports/m4_4_ple_index.json`.
3. **Layer maths vs reference on real weights** — `n22_ple_layer_test`: real `key_proj`,
   `value_proj`, the three norm vectors and `conv1d` from shards 5/37, plus the exact
   embedding rows the test tokens address, gathered by HTTP range. Result:
   **rel_L2 `7.7e-7`, cosine `1.000000000`, max |diff| `3.6e-7`** over 102,400 values,
   with the per-branch gate compared separately (`2.0e-6`) so a sign error could not hide
   behind a healthy cosine. `reports/m4_5_ple_layer.json`.

The row gather is also the empirical proof of the offload claim: 10 tokens required
**160 range requests totalling 51,200 bytes** from the 102 GB table.

Arithmetic traps worth remembering: torch int64 wraps, so products are taken mod 2^64;
and `torch.remainder` is **floor-mod**, so a negative mixed value must come back
non-negative — C's truncating `%` would silently pick a different row.

### Remaining for the packer

The table needs a row-indexed store (16 independent lookups per token, each 320 B), not a
tensor stream. `PleIndexer::RowToShard` gives the `(shard, offset)` mapping the packer and
the runtime both use.

---

## QSA: LDS capacity and the sparse indexer (`Observed` 2026-11-27)

Two long-standing gaps closed, and one of them changed a claim.

### The LDS cap was real, and is now enforced

`m2_qsa_attn.hlsl` held `groupshared float s_scores[1024]` with no relationship to the
shader's actual sequence length. Mode 2 indexes that array by **token**, so any run past
1024 positions wrote outside it. Mode 1 indexes by **block** (`seq / compress`), so the
indexer was fine to 4096 the whole time — the cap only ever threatened attention.

The three LDS sizes now come from CMake (`TM_QSA_MAX_SEQ`, `TM_QSA_MAX_HEAD_DIM`,
`TM_QSA_INDEXER_FLOATS`), passed to both `dxc` and the C++ targets from the same variables,
with `src/core/qsa_limits.h` sharing them. `EmitDenseAndRouter` refuses to run past
`kN22QsaMaxSeq` and exits with a message naming the limit and the remedy. These are kernel
capacities, not model dimensions, so they deliberately sit outside invariant I1.

The guard is exercised, not just written: `n22_qsa_index_probe --trip-guard` drives one
position past the cap and must abort with `exit 3`.

I1 now also audits `src/io` and `src/tools`, which were outside it while holding the reader
and packer. Both were clean.

### The sparse indexer now has coverage

Every M2/M3 run used `seq_len <= 64` against `indexer_budget = 2048`, so the visibility mask
was all ones everywhere and top-K block selection had never executed. `n22_qsa_index_probe`
drives a real layer 3 past the budget:

| seq | visible | expected |
|---:|---:|---:|
| 64 | 64 | 64 |
| 1024 | 1024 | 1024 |
| 2048 | 2048 | 2048 |
| **2052** | **2048** | 2048 |
| **4096** | **2048** | 2048 |

At or below the budget the mask is dense, which is the correct result for short context —
so the earlier numbers were not wrong, they were **untested above 2048**. Above it, exactly
`min(budget/compress, n_blk)` blocks survive and the mask is reproducible across runs.
`reports/m4_11_qsa_index_probe.json`.

**Runtime: 11.4 minutes.** It is ~11,300 sequential dispatches with a wait after each. Treat
it as a soak test, not a quick gate.

**Still open:** context beyond 4096 needs either a larger `TM_QSA_MAX_SEQ` (LDS is 16 KB of
the 64 KB workgroup budget at 4096) or a genuinely tiled attention kernel. Nothing above
4096 is validated.

---

## `.n22` packer for real shards (`Observed` 2026-11-27)

`n22_pack_real` turns a real safetensors shard into a `.n22` store. It is deliberately
built as a *verifier* as much as a writer: it reloads what it wrote, checks every
structural invariant, compares dequantised records against the source weights, and writes
the file twice to prove determinism.

Two things differ from the M2 fixtures. Tensor names carry the full model path, so they
are rewritten to the layer-relative form the runtime looks up. And routed experts arrive
as one stacked 3-D tensor per projection (`[512, 2560, 640]`), so each expert becomes its
own record — read by **byte range**, meaning a 1.7 GB tensor is never resident.

Precision comes from `quant_policy` in `MODEL_SPEC.json`, never from source (Invariant I1
caught exactly that mistake the first time I wrote the header). Roles are
dense / expert / router-gate / norm; `--expert-quant cold` re-packs experts at Q3 without
a code change. Tensors whose width is not a multiple of 32 (depthwise conv kernels) are
kept exact and flagged, rather than quantised into a shape that does not exist.

```powershell
# one layer, dense + attention
.\build\n22_pack_real.exe "D:\taylormade_m4\raw\model-00001-of-00131.safetensors" `
    "specs\qwen38_flash_next.model_spec.json" "model.language_model.layers.0." `
    "D:\taylormade_m4\store\layer0_gdn.n22" --json "reports\m4_6_pack_layer0.json"

# layer 3, including all 512 expert slices
.\build\n22_pack_real.exe "D:\taylormade_m4\raw\model-00082-of-00131.safetensors" `
    "specs\qwen38_flash_next.model_spec.json" "model.language_model.layers.3." `
    "D:\taylormade_m4\store\layer3_qsa_all.n22" --json "reports\m4_8_pack_layer3_full.json"
```

| Run | Records | Source | Packed | Q8/Q4 rel_L2 | Structural | Determinism |
|---|---:|---:|---:|---|---|---|
| Layer 0 GDN (shard 1) | 13 | 129.1 MB | 68.8 MB | `6.1e-3` / — | 9/9 | byte-identical |
| Layer 3 QSA + 512 experts (shard 82) | 530 | 1806.3 MB | 544.1 MB | `6.2e-3` / **`8.8e-2`** | 9/9 | byte-identical |

F32 records (norms, router gate, `A_log`, `dt_bias`) are **bit-exact**; the full shard-82
pack runs in 29 s.

### Streaming writer and file-backed reader (`Observed` 2026-11-27)

The in-memory writer needs every tensor up front and `LoadN22File` reads the **whole
file** into a blob. Both are right for a 68 MB layer fixture and impossible for a 178 GB
store. `src/pack/n22_stream.{h,cpp}` adds the pair assembly actually needs.

The awkward part of the format is that the TOC precedes the data while the record count is
unknown until the last shard is packed. The writer reserves a fixed TOC region at `Open`,
lays records down from a data offset that never moves, and back-fills the header and entries
at `Close`. The reserve is real file size, so it is printed rather than hidden and sized by
the caller; the default is 131,072 slots (`~20 MB`), enough for a whole-model single file.

```powershell
.\build\n22_pack_real.exe "D:\taylormade_m4\raw\model-00082-of-00131.safetensors" `
    "specs\qwen38_flash_next.model_spec.json" "model.language_model.layers.3." `
    "D:\taylormade_m4\store\layer3_stream.n22" --stream
```

| Check | Result |
|---|---|
| Records appended incrementally | 530, payload 544.18 MB |
| File size | 564.63 MB (20.45 MB TOC reserve) |
| Reader cost | **82,784 B requested of 564,633,600 — 0.0147%** |
| Every record findable + FNV-1a verified + full length | pass |
| Two streamed writes byte-identical | pass |

**What that 0.0147% does and does not say.** It is the reader's own request
bookkeeping (`TocBytesRead`), not bytes the OS actually fetched — page cache and
read-ahead are not measured here. What it establishes is that the reader asks for the
header and TOC only and never requests the payload.

**The runtime does not use this reader yet.** `layer_runtime.cpp` and `graph_model.cpp`
still call `LoadN22File`, which materialises the whole file — and for split-plane that is
*correct*, because CPU expert weights need to be in RAM anyway. So the layout matters:
per-layer stores (`~0.5–5 GB`) are fine, and `LoadN22File` now refuses anything past a
16 GB ceiling with a message pointing at `N22FileReader`. A monolithic 178 GB store would
need the runtime rewired to stream it, which has **not** been done.

**Partial packs are flagged, not inferred.** A store built from one shard holds only that
shard's tensors and is structurally valid. `--complete` sets `kN22FlagComplete` in the
header; without it the packer prints `PARTIAL` and the flag stays clear, so a half-layer
can no longer pass for a whole one.

**Still needed for assembly:** a multi-shard driver — download one shard, pack its tensors
into per-layer accumulators, delete the shard — plus the PLE row store. Neither exists yet.

---

### Multi-shard layer assembly (`Observed` 2026-11-27)

A layer's tensors are spread across several shards — layer 0 needs 1, 2 and 3; layer 1
needs 35 because the PLE table runs through shards 5–37. `n22_pack_layer` resolves the
shard set from the cached header JSONs (searching for the layer prefix as a quoted key, so
no index file and no full JSON parse), then packs each shard's contribution into one
streamed store.

```powershell
.\build\n22_pack_layer.exe "specs\qwen38_flash_next.model_spec.json" 0 `
    "D:\taylormade_m4\raw" "D:\taylormade_m4\headers" `
    "D:\taylormade_m4\store\layer0_full.n22" --complete
```

Three behaviours matter more than the packing itself:

- **It refuses to build a partial store by accident.** With shard 3 absent it reports
  `missing 1 shard(s): 00003` and exits 1 rather than producing a valid-looking half layer.
  `--allow-missing` is explicit, and it clears the completeness flag.
- **PLE rows never enter this path.** `ngram_embedding` tensors are skipped in `PackShard`:
  102 GB of 160-wide rows are row-addressed, not matrix-multiplied, and group-32 matmul
  records are the wrong layout for them.
- `--delete-shards` removes each source shard after its records are appended and verified,
  which is what makes a streamed 360 GB build possible on 663 GB of disk.

### PLE row store (`Observed` 2026-11-27)

`src/pack/ple_store.{h,cpp}` writes the 320,001,536 × 160 table as one row-major file, so a
lookup is `offset = data_offset + row * 320` rather than a shard lookup. The checkpoint's
128-way split is a packaging artefact of file size, not an addressing requirement.

`n22_ple_store_test`: **11/11**, including every row byte-exact, first and last rows, the
**16-index gather** the runtime performs per token, rejection of reading past the end, and
rejection of garbage and truncated files. The gather case is the one that matters — a wrong
row returns a plausible 320-byte embedding and says nothing.

Not yet run at scale: the store format is verified, the 102 GB build is not.

### The PLE table on real bytes (`Observed` 2026-11-27)

Format tests prove a file round-trips. They say nothing about whether the checkpoint's
128 tensors land in the right rows, so `n22_pack_ple` builds a **prefix slice** from real
shards and an independent reader checks every byte of it.

Six tensors (rows 0–15,000,071, 4.80 GB) built from file shards 5 and 6 in **4.9 s**:

| | |
|---|---|
| Rows | 15,000,072 × 160 dims |
| Tensors | 6 of 128, shards 5 and 6 |
| Sampled by the packer | 44 rows (both ends of each tensor + 32 interior), **0 mismatched** |
| Hashed by `scripts/verify_ple_slice.py` | **6/6 tensors byte-identical** to the checkpoint, full 4.8 GB |
| Past-end read | rejected |

The hashing pass is the one that counts: it re-reads each tensor from its safetensors and
compares the whole range against the matching store range, so a systematic offset or a
misordered concat cannot agree with itself.

**Two bugs the slice found that no synthetic test could.**

`std::fseek` takes a 32-bit `long`. Every store read past 2 GB failed with "seek failed",
which would have killed the 102 GB build *after* it spent an hour writing. Now on
`_fseeki64`, and `n22_ple_store_test --large` writes a 2.56 GB store and reads rows
straddling the boundary (15/15, 1.7 s).

The shard filename was being rebuilt from the highest shard the table touches (37) instead
of taken from the map (131), so the driver looked for `model-00005-of-00037.safetensors`.
It now takes the name verbatim.

Also enforced rather than assumed: as the driver appends shard by shard, each tensor must
be the next index in sequence. Since tensor index does *not* follow file shard in general,
an ordering break now aborts with nothing written instead of producing a store whose rows
are internally consistent and wrong.

`--expect-rows N` guards the remaining silent failure: a table missing a tensor but still
contiguous would address every row correctly and return the wrong embedding for all of
them. The full build passes `--expect-rows 320001536`.

7/7 map guards exercised by `scripts/ple_map_guard_test.py` — gap, width mismatch, F16,
non-prefix slice, out-of-range slice, wrong row count, and the clean path.

**Read the Q4 number honestly.** Expert `rel_L2 ≈ 8.8e-2` (worst `9.6e-2`) with cosine
`0.996` sits at the edge of a 4-bit band, and the earlier preflight gate was
`rel_L2 < 0.10`. That is not a comfortable margin, and it is the strongest argument yet for
either Q8 experts or a better 4-bit quantiser before the full 24,576-expert store is built.
The router gate is F32, so routing itself is unaffected — this is value fidelity, not
routing.

### Does weight error equal quality loss? (`Observed` 2026-11-27)

Weight-space `rel_L2` is not the number that decides anything, so `--probe N` measures the
**operator** error instead: `‖W x − Wq x‖ / ‖W x‖` on real expert weights. A linear map's
relative output error is invariant to input scale, so only the *shape* of `x` matters —
Gaussian and heavy-tailed inputs bracket the realistic range without needing the true
activation distribution.

| Quant | Weight rel_L2 | Output rel_L2 (Gaussian) | Output rel_L2 (heavy-tailed) | Cos |
|---|---:|---:|---:|---:|
| F32 | `0` | `0` | `0` | `1.000000` |
| Q8_G32 | `5.41e-3` | `5.41e-3` | `5.41e-3` | `0.999985` |
| **Q4_G32** | **`8.83e-2`** | **`8.80e-2`** | **`8.83e-2`** | **`0.996121`** |
| Q3_G32 | `1.81e-1` | `1.81e-1` | `1.81e-1` | `0.983463` |

The heavy-tailed generator originally scaled a fixed index (`i % 64 == 0`), which inside a
32-wide quantisation group only ever hit index 0 of alternate groups — so it was not
testing outliers. It now draws the scaled positions pseudo-randomly per element. The
figures above are from the corrected generator, and the conclusion is unchanged, which is
the point: the error really is white.

Three things follow.

1. **The F32 row is a real sanity check** — exactly zero across the board, so the probe is
   measuring what it claims to.
2. **Output error equals weight error, for both input shapes.** For isotropic inputs that
   identity is exact (`E‖ΔW x‖² / E‖W x‖² = ‖ΔW‖²_F / ‖W‖²_F`), so the quantiser's error is
   white — it neither cancels nor amplifies. **8.8% is the true operator-level cost of
   Q4_G32, not a measurement artefact.**
3. **There is no free input-dependent win available.** Improving quality has to come from
   the quantiser itself, not from caching or scheduling.

### Is the scale search already earning its keep? (`Observed` 2026-11-27)

The quantiser already runs a 7-point MSE scale sweep (`0.68 … 1.00 ×` the min/max scale)
for Q4 and Q3; it is not a bare min/max scale. Rather than assume that helps, the probe
measures all three configurations:

| Quant | Config | Weight rel_L2 | Out rel_L2 | Cos |
|---|---|---:|---:|---:|
| Q4_G32 | no search (`α = 1.0`) | `9.28e-2` | `9.23e-2` | `0.995774` |
| Q4_G32 | **built-in 7-point** | **`8.79e-2`** | `8.79e-2` | `0.996131` |
| Q4_G32 | wide 25-point | `8.71e-2` | `8.69e-2` | `0.996216` |
| Q3_G32 | no search | `2.09e-1` | `2.08e-1` | `0.979084` |
| Q3_G32 | built-in 7-point | `1.81e-1` | `1.81e-1` | `0.983463` |
| Q3_G32 | wide 25-point | `1.81e-1` | `1.80e-1` | `0.983604` |

The existing sweep is worth **5.3% at Q4 and 13% at Q3**. But widening the grid from 7 to
25 points buys only **0.9% at Q4 and 0.3% at Q3** — **the scale dimension is exhausted.**

The residual `8.7%` is inherent to one scale per 32 symmetric 4-bit weights. Reducing it
further needs a different representation (a per-group zero point, or smaller groups), which
is a container and shader change, not a tuning knob. Q8 sits 16× closer at `5.4e-3`.

**So the expert-precision choice is a capacity choice, not a quality-tuning one:** Q4 is
what makes `D2` reachable at all, because 68 GB of Q4 experts fits ~75% in RAM while 128 GB
of Q8 experts fits none of it. The honest position is to keep Q4 and let Gate 3 on real
text be the arbiter.

A bug worth recording from this experiment: with the scale search disabled, the scale was
left at zero, so the whole tensor quantised to zeros. The probe reported
`rel_L2 = 1.0` with `cos = 1.0`, which is self-contradictory — that contradiction is what
surfaced it. A silent all-zero quantisation in a store build would have been invisible
until the model produced nonsense.

