# SPEC 002 — Project 6700XT Taylormade (Clean-Slate RDNA 2 Inference Engine)

**Status:** APPROVED by `6700XT` (`2026-11-26`) — Milestone 1 exited (`4/4` PASS); Decisions `D1` (Option B: `Q4_G32` Hot/Warm + `Q3_G32` Cold Tail) and `D2` (`>= 12.0 tok/s` floor on `Qwen3.8-Flash-Next`) locked. Paused prior to Milestone 2 for Thanksgiving.
**Date:** 2026-11-26
**Absorbs & Supersedes:** [SPEC-001-qwen38-port.md](SPEC-001-qwen38-port.md) (`I1`–`I8`, Qwen 3.8-Flash-Next byte ledger, and kill criteria).
**Implementation Repo:** `C:\Users\6700XT\.gemini\antigravity\scratch\Taylormade`
**Change Control:** Every milestone exit in §7 requires explicit `6700XT` sign-off. Any edit to §5 (Invariants) or §9 (Kill Criteria) requires explicit `6700XT` sign-off.

---

## 0. Grounding Rules

Code conforms to this specification; the specification does not bend quietly to code. Every benchmark, packer, and runtime binary cites the spec section and invariant IDs it satisfies. Every factual claim carries one of the four ENDO epistemic labels:
- `observed` — directly run and measured on `SANDBOX` with committed report evidence.
- `documented` — vendor spec or upstream `config.json` / shard header, not benchmarked here.
- `inferred` — derived by arithmetic from `observed` + `documented` inputs.
- `hypothesis` — untested idea; forbidden as a load-bearing assumption until its falsification gate runs.

---

## 1. Purpose & Scope

Build a clean-slate, zero-ML-framework C++20 inference engine specialized for **AMD Radeon RX 6700 XT (`gfx1031` / Navi 22)** on native Windows 11 (`SANDBOX`), engineered primarily to run **multi-tier sparse MoEs** (`Qwen/Qwen3.8-Flash-Next` / `qwen4_exp` and successors) across **12 GB GDDR6 + 64 GB DDR4 + Dual PCIe 3.0 x4 NVMe**, while also supporting **looped/recurrent-depth models** that exploit the 96 MB Infinity Cache inside inner loops.

### Non-Goals
1. **Not reinventing `llama.cpp` for plain VRAM-resident dense 7B/8B batch-1 decode.** `llama-bench` Vulkan already achieves `74.77 tok/s` (`~336 GB/s`, `87.5%` of theoretical `384 GB/s`) `observed`. Custom kernels cannot win more than ~8–12% on plain batch-1 dense decode without multi-token speculative/MTP verification.
2. **Not assuming cross-layer KV residency in the 96 MB Infinity Cache.** Falsified on `2026-11-26` (`M1.2b`, §2.2): streaming >96 MiB of layer weights evicts a 48 MiB KV buffer even when weights use `gfx1031` ISA `SLC=1` / `glc slc dlc` non-temporal loads.
3. **Not coupling model dimensions or tensor names into C++ binaries (`I1`).**

---

## 2. Verified Silicon Baseline (`SANDBOX`, Milestone 1 — `Observed` 2026-11-26)

All Milestone 1 hardware gates passed (`Taylormade/reports/m1_1_device_probe.json`, `m1_2_cache_sweep.json`, `m1_2_hip_slc_probe.json`, `m1_3_gemv_bench.json`, `m1_4_io_bench.json`):

| Subsystem | Observed Parameter | Design Consequence |
| :--- | :--- | :--- |
| **GPU & Adapter Lock** | PowerColor RX 6700 XT (`0x1002:0x73DF`, Subsys `0x2310148C`), Driver `32.0.21045.29003`, PCIe 4.0 x16, FL `12_2`, **SM `6.8`**, Wave `32..64`, `2,560` lanes, Native FP16/Int16, **ReBAR (`GPUUploadHeap`) = `true`**. Under RDP, DXGI `#0` is `Microsoft Basic Render Driver` (`0x1414:0x008C`); RX 6700 XT is `#1`. | Filter strictly by `VendorId == 0x1002 && DeviceId == 0x73DF && !Software`. Never select adapter `#0`. |
| **WDDM 3.2 Residency** | Dedicated `12,242.2 MiB`; WDDM `LOCAL` Budget **`11,474.2 MiB`**; `AvailableForReservation` **`5,865.1 MiB`** (~50% OS cap). `Evict`/`MakeResident` return in `~0.013 ms` (lazy OS marking, not physical paging time). | Split VRAM into **Tier 1A Reserved Core (`<= 5.5 GiB`)** and **Tier 1B Best-Effort Hot-Expert LRU (`<= 5.0 GiB`, capped at `~10.5 GiB` total via live `QueryVideoMemoryInfo` VRAM Guard)**. |
| **96 MB Infinity Cache (`MALL`)** | `1,401.8 – 1,425.8 GB/s` at `32–64 MiB`; `1,158.0 GB/s` at `88 MiB`; **`736.1 GB/s` cliff midpoint at `96 MiB`**; `404.7 GB/s` at `112 MiB`; **`377.9 GB/s` (`98.4%` of `384 GB/s` wire limit)** at `160–512 MiB`. | **3.77× bandwidth multiplier** is real for working sets `<= 80 MiB` reused *before* streaming >96 MiB of new weights (looped blocks, MTP `M=4..8` verify, FlashAttention/GDN tiles). |
| **HIP `SLC=1` Falsification** | 48 MiB KV Pass-1 speed: `1,438.1 GB/s` (no weights) -> **`398.5 GB/s`** (temporal 512 MiB weights) vs **`396.9 GB/s`** (`asm slc`) vs **`395.7 GB/s`** (`asm glc slc dlc`) vs **`395.4 GB/s`** (`__builtin_nontemporal_load`). | RDNA 2 MALL still evicts across >96 MiB streams regardless of `SLC`/`DLC`/`GLC`. **Primary compute stays on Windows DX12 HLSL SM 6.6+ `[WaveSize(32)]`** with zero cache penalty vs. HIP. |
| **Wave32 `Q4_G32` GEMV (`4.5 bpw`)** | `0.000000` max error vs FP64 CPU ref (`seed = 6700`). Conflict-free `33`-stride LDS + 4-row tiling hits **`566.6 GB/s` Hot MALL** and **`320.8 – 333.0 GB/s` Cold GDDR6** (`83.5%–86.7%` of `384 GB/s`). Naive `32`-stride LDS stalled at `209.0 GB/s` due to 32-way LDS bank conflicts. | Mandate **padded `33`-float LDS stride** (`0` bank conflicts) and `<= 24 KiB` LDS per workgroup (`>= 2–3` workgroups/WGP occupancy). |
| **WDDM 48-Layer Dispatch Wall** | 48 dispatches/token: `2.961 ms` (per-layer fence wait) vs `1.461 ms` (48 `ExecuteCommandLists`, 1 wait) vs **`0.248 ms` (`0.053 ms` WDDM overhead)** when recorded into **1 batched command list**. | Record an entire token pass (or multi-layer segment between CPU/SSD sync points) into a **single `ID3D12GraphicsCommandList`**. |
| **Dual-NVMe -> VRAM DMA** | **2× SPCC PCIe 3.0 x4 NVMe (`C:` 954 GB + `D:` 932 GB)**. Striped `2.765 MB` Qwen 3.8 Q4 expert reads into VRAM: **DirectStorage 1.3.0 = `4.65 GB/s`** (`0.59 ms/expert`, `GDeflate GPU_OPTIMIZED = 1`); **Win32 `ReadFile` + CopyQueue = `4.61 GB/s`**; **Win32 `ReadFile` direct into ReBAR `GPU_UPLOAD` ptr = `4.59 GB/s`** (`ok=1, winerr=0`, zero staging/CopyQueue!). | Abstract behind `IIoBackend`: ship **zero-DLL Win32 -> ReBAR / CopyQueue** as baseline and **DirectStorage 1.3.0** as optional plug-in. Always stripe `.n22` stores across `C:` + `D:`. |

---

## 3. Target Model Declaration & `.n22` 3-Tier Placement

### Primary MoE Target: `Qwen/Qwen3.8-Flash-Next` (`model_type: qwen4_exp`)
- **Shape (`documented`):** 48 layers, `hidden_size = 2560`, 3:1 hybrid Gated DeltaNet / Full Attention (36 GDN + 12 QSA layers), 4-branch Hyper-Connections (`hc_count = 4`, `hc_lowrank = 320`), `512` routed experts (`top-10` active, `moe_intermediate_size = 640`), Shared Expert (`640`), 128-shard PLE N-gram table (`51.20 B` params = `102.4 GB` BF16), 1 MTP draft layer.
- **The Decisive Placement Split (`inferred` from `observed` shard headers + M1 baselines):**
   Monolithic GGUFs (`UD-Q4_K_XL` = `111.3 GB`, `UD-Q2_K_XL` = `79.6 GB`) overflow `SANDBOX`'s `64 GB` RAM because **28.4% of the model (`51.2 B` params) is the PLE N-gram lookup table**, which touches ~1 row (`< 0.5 MB` total) per token. Separating storage class by **bandwidth intensity** solves capacity on 64 GB DDR4:

| Tier | Physical Pool | Resident Tensors (`.n22` Format) | Footprint | Per-Token Traffic & Speed |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1A (Reserved VRAM)** | `<= 5.5 GiB` (`SetVideoMemoryReservation`) | **100% of Dense Non-Expert Backbone** (`3.46 B` params @ `Q8_G32` = `3.68 GB`) + **`lm_head`** (`0.635 B` @ `Q8_G32` = `0.67 GB`) + **32K Hybrid KV/GDN State** (`~0.55 GB` Q8) + **MTP Dense** | **`~4.90 GB`** (`4.56 GiB`) | `4.35 GB/tok` @ `325 GB/s` = **`~13.4 ms`** (eliminates 64% of off-chip traffic at near-lossless 8-bit!) |
| **Tier 1B (LRU VRAM)** | `~5.5 GiB` (VRAM Guard capped at `10.5 GiB` total) | **Top ~2,000 Hot Routed Experts** (`Q4_G32`, `2,764,800 B` = `675 × 4 KB` each) | **`~5.53 GB`** | Power-law hot hits @ `320 GB/s` (`~0.008 ms/expert`) |
| **Tier 2 (Warm DDR4 RAM)** | `~45.6 GB` of `52.5 GB` free dual-channel DDR4-3200 | **Next ~16,500 Warm Routed Experts** (`Q4_G32`) — *Tier 1B + Tier 2 hold **75.3% of all 24,576 experts** (`100%` if cold tail uses `Q3_G32`)!* | **`~45.62 GB`** | Ryzen 5 5600 AVX2 split-plane (`~38–42 GB/s`) overlapped with GPU dense pass + PCIe 4.0 x16 ReBAR promotion |
| **Tier 3 (Dual NVMe Stripe)** | `C:` + `D:` (`2× PCIe 3.0 x4`, Defender-excluded) | **128-Shard PLE N-gram Table + `embed_tokens`** (`Q4`/`Q8` row-indexed `4 KB` pages, `~28–54 GB`) + **Coldest ~6,076 Tail Experts** (`~16.8 GB` `Q4_G32`) | **`~45–71 GB` on disk** | PLE lookup `< 0.5 MB/tok` (`~0.1 ms`) + tail expert misses @ **`4.65 GB/s`** (`0.59 ms/expert`) hidden via 1-layer router lookahead |

---

## 4. `.n22` Container & Compute Architecture

1. **`.n22` Alignment & Self-Describing Header (`I1`, `I2`):**
   - `4096-byte` aligned header containing `MODEL_SPEC` SHA-256, tensor directory, quantization descriptor (`Q4_G32` = `16B` nibbles + `2B` FP16 scale per 32 weights; `Q8_G32` = `32B` int8 + `2B` FP16 scale), and per-record CRC32C/SHA-256.
   - Every expert record is an exact multiple of `4096 bytes` (`2,764,800 B` = `675 × 4096 B` for `Qwen3.8-Flash-Next` `Q4_G32`) so `FILE_FLAG_NO_BUFFERING` and DirectStorage `BypassIO` read zero wasted pad bytes.
2. **Backend Seam (`IComputeBackend` / `IIoBackend`):**
   - `Dx12Backend`: HLSL SM 6.6 `[WaveSize(32)]`, single-command-list token batching, `33`-stride conflict-free LDS kernels (`q4_gemv`, `q8_gemv`, `rmsnorm`, `rope`, `gdn_recurrence`, `qsa_flash_attn`, `hc4_residual`).
   - `CpuAvx2Worker`: 6-thread Ryzen 5 5600 AVX2+FMA worker pool pinned to physical cores executing Tier-2 DDR4 expert hits and writing only the `2560 × 4 B = 10 KiB` FP32 expert output vector directly into mapped ReBAR VRAM (`GPU_UPLOAD`), avoiding `2.76 MB` weight uploads on one-off hits.
   - `IoBackend`: Dual-drive striped `Win32ReBarIo` (default, zero external DLLs) + `DirectStorageIo` (optional).

---

## 5. Invariants (Inherited from `SPEC-001` + RDNA 2 Additions)

A violation halts the stage; it is not waived silently.

| ID | Invariant | Automated Check |
| :--- | :--- | :--- |
| **I1** | **Zero Model Magic Constants:** Every tensor shape, expert byte size, and offset derives from `MODEL_SPEC.json`. | Static grep check rejects model-dimension literals in `src/` and `shaders/`. |
| **I2** | **Per-Record Reconstruction Bound:** Every packed `.n22` record reconstructs against its source tensor within declared max/RMS error, verified against CPU FP64 accumulation at `seed = 6700`. | Packer & kernel unit gate (`max_abs_err` logged in JSON). |
| **I3** | **Versioned Quant/Residency Specs:** Bit-width and tier-split edits are committed JSON changes, never undocumented CLI flags. | Spec SHA-256 embedded in every benchmark report. |
| **I4** | **Full Latency Ledger:** No `tok/s` number is valid without its breakdown: `ttft_ms`, `gpu_dense_ms`, `vram_expert_ms`, `cpu_ddr4_expert_ms`, `nvme_wait_ms`, `wddm_submit_ms`, `vram_dedicated_mib`, `vram_shared_mib`. | Report schema validator rejects incomplete runs. |
| **I5** | **Clean Host Pre-Flight:** Host uptime `>= 30 min`, `.n22` directories in Windows Defender exclusions, `0` competing GPU compute processes, dedicated VRAM `< 10,800 MiB` (`0` WDDM shared spillover). | Pre-flight block recorded at top of every JSON report. |
| **I6** | **Pressure Conservation:** Any change claiming to speed up component A must report component B's delta and net wall-clock `ms/token`. Moving wait time without cutting wall time is logged as `"relocated"`, not `"improved"`. | Paired A/B delta table required at every optimization commit. |
| **I7** | **Deterministic Execution (`seed = 6700`):** Identical inputs + `seed = 6700` (`temp = 0`) emit identical token IDs and deterministic store hashes. | 2-run hash parity gate. |
| **I8** | **Reversibility:** Raw source shards are read-only; stores and specs supersede rather than overwrite history. | Clean rebuild test on sample layers. |
| **I9** | **LDS Bank-Conflict & WDDM Batching Discipline:** All Wave32 GEMV/attention shaders keep LDS `<= 24 KiB/group` with padded conflict-free strides, and submit `<= 2` command lists per token on pure-GPU paths. | GPU counter / `M1.3` regression gate (`Cold Q4 GEMV >= 310 GB/s`, `48-layer WDDM overhead < 0.25 ms`). |

---

## 6. The 3-Gate Practical Validation Pipeline (`SOUL.md` Standard)

Every runnable model milestone passes the crew's 3-Gate yardstick at `seed = 6700`:
- **Gate 1 — Standardized Scorecard:** `Taylormade` ledger benchmark vs. `llama-bench` Vulkan baseline (`pp512`, `tg128`, `0–32K` depth sweep, Troglodyte JSON export).
- **Gate 2 — Automated Server Pre-Flight (`n22_serve --seed 6700`):** OpenAI-compatible `/v1/chat/completions` HTTP endpoint tested automatically for VRAM Guard stability, `--jinja`/Qwen tool-call parsing, and 32K multi-turn KV retention.
- **Gate 3 — Human "Hillbilly Bill" Smoke Test (`pi`):** Live `pi` agent session from `SANDBOX` or `3D2A-STUDIO` over `10.10.10.1` running the 3-prompt Windows diagnostic suite (`SMOKE_TEST_SUITE.md`).

---

## 7. Staged Milestones

### M1 — Silicon & I/O Proof (`COMPLETED` 2026-11-26 — 4/4 PASS)
- **Artifacts:** `n22_probe`, `n22_m12_cache`, `m1_2_hip_slc_probe.py`, `n22_m13_gemv`, `n22_m14_io` + 5 JSON evidence reports.
- **Exit Gate:** Met (`6/6` DX12/WDDM/Wave32 checks, `1,425.8 GB/s` MALL curve + HIP `SLC=1` falsification, `333.0 GB/s` cold / `566.6 GB/s` hot Wave32 Q4 GEMV with `0.0` error + `0.053 ms` batched WDDM overhead, `4.65 GB/s` dual-NVMe -> VRAM verified). Awaiting `6700XT` sign-off to enter M2.

### M2 — `.n22` Format & Single-Layer Hybrid Kernel Suite (Zero Big Download)
- **Entry:** M1 approved.
- **Scope:** Build `n22_pack` + `MODEL_SPEC` loader (`I1`) + DX12 Wave32 kernels for `Q8_G32` GEMV, `RMSNorm`, `RoPE`, `Gated DeltaNet` recurrence, `QSA` tiled FlashAttention, `4-branch Hyper-Connections`, and `CpuAvx2Worker` `Q4_G32` expert kernel.
- **Exit Gate:** 1 synthetic + 1 real downloaded shard of `Qwen3.8-Flash-Next` (`< 4 GB` disk spend) matches PyTorch/CPU FP32 layer output within `< 1e-2` relative error at `seed = 6700`, and measures actual CPU AVX2 DDR4 expert `GB/s` concurrently with GPU `Q8_G32` GEMV (`I6`).

### M3 — End-to-End Compact/Looped Canary in VRAM (`Gate 1 -> Gate 3`)
- **Entry:** M2 exit met.
- **Status (`2026-11-27`): MECHANISMS APPROVED (`6700XT`, 2026-11-27); Gates 1/2/3 deferred to M4 by approval.** Full write-up with every measured number, corrections, and M4 scope: `reports/M3_EXIT_SUMMARY_2026-11-27.md`. `M3.0`–`M3.10` landed (options shootout; depth canary; clock-ramp probe; split-plane gate; N-stream interleave; MTP `k=2` two-row GEMM; placement sweep; routing concentration; LRU residency; QSA attention cost; tokenizer; sampler; server; synthetic graph). Depth canary: split-plane solo `5.49 tok/s`, interleaved `15.01 tok/s` aggregate at N=2, all-resident `16.78 tok/s` single-stream; all bit-identical. `4.36x` GPU idle penalty is the dominant split-plane cost. Two-row dense batching is exact and worth `1.20x` (MALL-flushed). Partial residency is not a throughput lever (`74% -> 99%` hit rate buys `+15%`). QSA attention is `0.505 ms` (22.3% of QSA dense, ~3% of a token) and single-threaded. Tokenizer `104/104` vectors exact including NFC and multilingual; sampler and `/v1/chat/completions` verified, with the real (synthetic-weight) graph behind the API. Gates 1/2/3 remain open on M4 weights. Evidence: `reports/m3_*.json`, `reports/M3_EXIT_SUMMARY_2026-11-27.md`.
- **Scope:** Validate full graph orchestration, tokenizer, sampler (`seed = 6700`), and `/v1/chat/completions` server on a small `<= 8 GB` model already on `C:\models` (plus an inner-loop MALL residency test on a looped block) before touching 100+ GB MoE downloads.
- **Exit Gate:** Passes Gate 1, Gate 2, and `pi` Hillbilly Bill Gate 3 with `0` WDDM spillover.

### M4 — `Qwen3.8-Flash-Next` Multi-Tier Store Build & Calibration
- **Entry:** M3 exit met + disk budget confirmed across `C:` (`273 GB` free) and `D:` (`396 GB` free).
- **Scope:** Stream-pack `nvidia/Qwen3.8-Flash-Next-FP4-Local` (or BF16 shards streamed shard-by-shard without holding 360 GB raw on disk) into striped `.n22` stores (`Tier 1A Q8` dense, `Tier 1B/2 Q4` experts, `Tier 3` PLE table). Enable 1-layer router lookahead prefetch + MTP `1-layer` draft verification.
- **Exit Gate:** Full `I4` ledger across 3 repetitions (`SMOKE_TEST_SUITE.md` + `code_ipv4`), `pi` Gate 3 pass at `32K` context.
- **Status (`2026-11-27`): PREFLIGHT COMPLETE, STORE BUILD NOT STARTED.** All 131 shard headers mapped by HTTP range request (223 KB of traffic, no payload) and validated against `model.safetensors.index.json` and `config.json`; 1658 tensors, **360.00 GB**, buckets confirmed (experts `241.59 GB`, PLE `102.47 GB`, dense `7.29 GB`). New C++ safetensors reader `src/io/safetensors.{h,cpp}` verified **bit-exact** against the M2 TMFX real-weight oracle: layer 0 GDN `13/13` tensors (`129,126,848 B`) and layer 3 QSA+indexer `18/18` (`128,559,616 B`), worst `|diff| 0.000e+00`, plus `2/2` negative controls rejecting garbage and truncated files (`reports/m4_3_reader_l0_gdn.json`, `reports/m4_3_reader_l3_qsa.json`). **Blocking gaps before packing:** (1) PLE is **implemented and verified** (`src/core/ple.{h,cpp}`, `src/core/ple_layer.{h,cpp}`; indexer 10/10 oracle cases, 1024 indices exact; layer maths vs the reference forward pass on real weights rel_L2 `7.7e-7`, cos `1.000000000`, 102,400 values — `reports/m4_4_ple_index.json`, `reports/m4_5_ple_layer.json`), so the 102 GB table no longer blocks the layout; (2) no safetensors → `.n22` packer yet; (3) the `mtp` head (`5.21 GB`) is not wired into the graph. Arithmetic in §8.1 corrected against real headers. Full analysis: `reports/M4_PREFLIGHT_2026-11-27.md`.
---

## 8. Locked Architecture Decisions (`Approved` by `6700XT` on `2026-11-26`)

1. **D1 — Cold-Tail Expert Policy on 64 GB RAM: LOCKED -> Option B (`Q4_G32` Hot/Warm + `Q3_G32` Cold Tail).**
   - **100% of all 24,576 routed experts fit inside `VRAM + 64 GB DDR4`**, leaving *only* the zero-bandwidth 128-shard PLE N-gram table + `embed_tokens` on Dual-NVMe (`~0` SSD expert wait during generation).
   - *(Option A — pure `Q4_G32` with 24.7% cold-tail Dual-NVMe streaming @ `4.65 GB/s` — remains supported by the `.n22` loader for larger future models exceeding 64 GB RAM.)*
   - **Arithmetic check (`2026-11-27`, against all 131 real shard headers).** This holds **only** for Option B. A Q4 expert record is `2,764,800 B`, so 24,576 experts at Q4 is `67.95 GB` uncompressed, against `~45.6 GB` of usable DDR4 after dense weights and Windows. Measured coverage at Q4 is therefore `75.3%` (2,000 hot in VRAM + 16,500 warm in DDR4), not 100%; `Q3_G32` for the cold tail is what closes the gap, exactly as this decision states. The `100%` figure in the sentence above is true only when the cold tail is Q3. At Q4/Warm-only the plan reaches `~9.9 tok/s` expert-phase ceiling against `D2 = 12.0`. Details and per-token traffic tables: `reports/M4_PREFLIGHT_2026-11-27.md`.
   - **Second arithmetic check (`2026-11-27`, same day, from an independent review).** The Tier 2/3 table above quotes `~45.62 GB` warm (`Q4`) plus `~16.8 GB` cold tail (`Q4`) and describes the combination as fitting `64 GB`. Read literally that is `62.4 GB` of experts before the `~3.9 GB` of dense weights, i.e. `~66 GB`, which does **not** fit a `64 GB` machine. The table's own `75.3%` / `100%-if-Q3` annotation is the correct statement; the `~16.8 GB` tail figure is the Q4 number and is only reachable at Q4. Option B is viable precisely because the tail is `Q3_G32` (`~13.1 GB`), giving `~45.62 + 13.06 + 3.87 = 62.55 GB` — about `1.4 GB` of headroom for Windows, which is tight but real. Treat the `~16.8 GB` tail line as Option A, not Option B.
2. **D2 — Minimum Viable Throughput Bar on `Qwen3.8-Flash-Next`: LOCKED -> `>= 12.0 tok/s` sustained decode** with `pi` Gate 3 tool-calling intact (`3/3` `SMOKE_TEST_SUITE.md` pass at `seed = 6700`).

---

## 9. Kill Criteria

Written up front so sunk cost never drives the project:
- **K1 (Dense-Only Ceiling):** Do not build custom dense-only GGUF paths expecting `>15%` batch-1 speedup over `llama.cpp` Vulkan (`74.8 tok/s` on 7B); dense models are used strictly as M3 correctness canaries or with MTP/looped reuse.
- **K2 (Split-Plane Contention):** If M2 measures that concurrent CPU AVX2 DDR4 expert execution + PCIe ReBAR writes throttle GPU execution enough that net wall time fails to beat GPU-only streaming (`I6`), disable the CPU compute plane and use DDR4 strictly as a pinned ReBAR/CopyQueue cache.
- **K3 (WDDM Latency Creep):** If end-to-end 48-layer submission overhead exceeds `2.0 ms/token` in M3/M4, halt feature work and fuse command-list recording before proceeding.
- **K4 (Quality Floor):** If `Tier 1A Q8 + Tier 2 Q4/Q3` degrades `SMOKE_TEST_SUITE.md` tool-calling accuracy below `3/3` pass at `seed = 6700`, widen outlier sensitive layers before chasing tok/s.
