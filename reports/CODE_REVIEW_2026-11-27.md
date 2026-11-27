# Adversarial Code Review — Project Taylormade (M1–M4)

**Repo:** `C:\Users\6700XT\.gemini\antigravity\scratch\Taylormade`  
**Reviewed Range:** `3a7a9ee..4a81556` (M4) plus M1–M3 invariants (`I1`–`I9`), `SPEC-002`, `README.md`, and `reports/`  
**Date:** 2026-11-27  
**Epistemic Labels:** `observed` (executed or directly read in files/artifacts with command + exit code + output), `documented` (upstream `config.json` / `modeling_qwen4_exp.py` / `SPEC-002`), `inferred` (derived from `observed` + `documented`), `hypothesis` (untested).

---

## Executive Takeaway

**Do not start the 360 GB -> `.n22` store build yet.** The M4 safetensors header parser and PLE hash indexing math are solid, and the exhaustive 65,536-value `HalfToF32` check passed bit-for-bit (`0` mismatches). Behind the green badges, however, several load-bearing checks do not test their stated rules, and four blocking defects were found:

1. **Cold-tail Q3 packing fails its own gate (`exit 1`):** `n22_pack_real --expert-quant cold` fails `rel_L2 < 0.10 && cos > 0.99` (`observed`: `1.810e-01`, `cos 0.983481`).
2. **PLE layer breaks single-token decode:** `PleLayer::Forward` is stateless (`const`), silently dropping 3 of 4 dilated conv taps on every `t = 1` decode step, and passes `hidden` instead of `ple_embed_dim` to its projection GEMVs.
3. **QSA shader overflows LDS past `seq_len = 1024` and its sparse indexer is never exercised:** `m2_qsa_attn.hlsl` allocates `groupshared float s_scores[1024]` (`overflow` long before 32K), while every test runs `seq_len <= 64` against `budget = 2048` (`VisMask` is 100% ones everywhere).
4. **Silent 4 KB corruption in the M2 Layer 3 oracle:** `test_data\qwen38_m2\layer3_qsa.bin` has a 4,096-byte page overwritten with `870709c0` at offset `0x1ed20000..0x1ed20fff` inside `mlp.experts.down_proj.207`, masked because `n22_st_test` exempts all `.mlp.experts.` tensors.

---

## 1. Verdict per Area (A–G)

| Area | Scope | Verdict | Summary |
| :--- | :--- | :--- | :--- |
| **A** | Green checks vs stated rules | **BROKEN** (`Pan Pan Pan`) | `CheckInvariantI1` scans 5 literals across 3 non-recursive dirs; packer accuracy gate fails `Q3_G32` and is 16× too loose for `Q8_G32`; `n22_st_test` exemption hid real 4 KB corruption in `layer3_qsa.bin`; determinism only re-serializes `res.tensors`; QSA sparse indexer never drops a token in any test. |
| **B** | Untested paths in `safetensors.{h,cpp}` | **WEAK** | `HalfToF32` is bit-exact across all `65,536` values (`0` mismatches, `observed`), but `hlen + 8` can wrap, `numel` can overflow, `RowsCols` on 0-D scalars fails `PackShard`, and `ConvertToF32` rejects `I8`/`I16`/`U8`/`Bool` despite header docs. |
| **C** | PLE oracle & `PleLayer` | **INDEXER SOUND / LAYER BROKEN FOR DECODE** | Vectorized NumPy port of upstream `modeling_qwen4_exp.py` matches `10/10` cases (`0` mismatches, `observed`). `PleLayer::Forward` has no 9-step dilated `conv_state` (broken for `t = 1` decode) and reads `embeddings + i * hidden` instead of `ple_embed_dim`. |
| **D** | M2 "real weights" vs inputs | **WEAK** | Real BF16 weights are loaded, but inputs are a deterministic `0.02 * sin(...)` wave, never real activations. `README.md` falsely states the 66/41 fixture experts came from "real calibration traffic". |
| **E** | Expert slicing & partial stores | **BROKEN** | `pack_roles.cpp` demotes `block_inject_weight` and `shared_expert_gate` to `Q8_G32` (M2 used `F32`); `PackShard` only reads one shard so `layer3_qsa_all.n22` is missing all 512 `gate_up_proj` + `attn_hyper_connection`; `.n22` header has no completeness or slice markers. |
| **F** | Quantisation & operator probes | **MIXED** | Scale-grid exhaustion claim (`7-pt` vs `25-pt`) is **SOUND** (confirmed against 100-pt `[0.30..1.00]`). Heavy-tailed `i % 64 == 0` probe claim is **WEAK** (fixed coordinate mask independent of `W`; top singular direction of `ΔW` hits `0.12961` vs `0.08779`). |
| **G** | Process & documentation alignment | **WEAK** | M3 withdrawals (`1.48×`, `22.4 tok/s`) are clean, and `SPEC-002` §8.1 pure-Q4 `75.3%` math holds, but `SPEC-002` §8.1's `Q4+Q3` DDR4 claim (`58.69 GB`) contradicts `M4_PREFLIGHT.md:88`, `m3_10_graph.json` is invalid UTF-8, and several `README.md` numbers drift from JSON artifacts. |

---

### Area A — Green checks that may not test their stated rule (`BROKEN`)

1. **`CheckInvariantI1` (`src/bench/m2_layer_verify.cpp:420-444`):**
   - **Rule claimed (`SPEC-002` §5 `I1`, `README.md:41`):** *"Zero Hardcoded Model Constants ... `0` dimension literals across `src/core/`, `src/pack/`, and `shaders/m2_*.hlsl`."*
   - **What it actually checks:** Non-recursive `fs::directory_iterator` over `{"src/core", "src/pack", "shaders"}` (filtering `shaders` to `m2_*` prefix) searching for exact substrings in `{"2560", "10240", "6144", "248320", "2764800"}` (`observed` in `m2_layer_verify.cpp:421-435`).
   - **What slips past it (`observed` / `inferred`):**
     - If `n22_m2_verify.exe` is run from outside the repo root, `if (!fs::exists(dir)) continue;` (`line 424`) scans `0` files and returns `PASS`.
     - Directories outside the 3-entry list are skipped: `src/io/`, `src/tools/`, `src/serve/` (where `src/serve/n22_serve.cpp:243` hardcodes Qwen EOS `248044u`), and `shaders/m3_*.hlsl`.
     - Other Qwen3.8 dimensions are ignored: `640`, `512`, `320`, `256`, `128`, `10000000.0` (`rope_theta` default in `src/core/model_spec.h:56`), `0.25` (`partial_rotary_factor` in `src/core/model_spec.h:57`), `2500012` / `320001536` (`src/bench/ple_index_test.cpp:116-118`).
     - Most critically, `shaders/m2_qsa_attn.hlsl:40-43,193,203` hardcodes `groupshared float s_buf[256]`, `s_iq[4 * 128]`, `s_scores[1024]`, and local arrays `float bk_raw[128]`, `float bk[128]`. All passed `CheckInvariantI1` (`observed`: `n22_m2_verify.exe` exited `0`, `[M2 / Gate I1] ... PASS`).

2. **`.n22` packer accuracy gate (`src/tools/pack_real.cpp:295,301-302`):**
   - Applies `s.rel_l2 < 0.10 && s.cosine > 0.99` identically to `Q8_G32`, `Q4_G32`, and `Q3_G32` (`observed`).
   - **Fails `Q3_G32` (`observed`):**
     - Command: `.\build\n22_pack_real.exe "D:\taylormade_m4\raw\model-00082-of-00131.safetensors" "specs\qwen38_flash_next.model_spec.json" "model.language_model.layers.3." "<scratch>\l3_cold.n22" --experts 0-2 --expert-quant cold --json "<scratch>\pack_l3_cold.json"`
     - Exit code: `1` (`[pack] FAIL`)
     - Output: `[pack] FAIL: quantised records within rel_L2 < 0.10 and cos > 0.99`, `8/9 structural checks`, `worst quantised rel_L2 1.810e-01 (mlp.experts.down_proj.1), worst cos 0.983481`.
     - This contradicts `README.md:512` (*"`--expert-quant cold` re-packs experts at Q3 without a code change"*) and blocks `SPEC-002` `D1 = Option B`.
   - **4% margin on `Q4_G32`, 16× slack on `Q8_G32` (`observed`):** Shard 82 `Q4_G32` worst is `9.600e-02` (`reports/m4_8_pack_layer3_full.json:14`). Across 48 layers × 512 experts × 2 matrices (`49,152` tensors), tail experts above `0.10` are likely (`inferred`). Meanwhile `Q8_G32` tensors sit at `5.88e-3 .. 7.54e-3`, so a broken Q8 packer with `12×` worse error would still pass `< 0.10`.

3. **`n22_st_test` stacked-expert exemption (`src/bench/st_reader_test.cpp:148,199`):**
   - **Rule claimed (`README.md:423-426`):** *"every non-stacked tensor of that layer present in the shard must have been compared... Stacked 3-D expert tensors are skipped by design."*
   - **What happened (`observed`):** `n22_st_test.exe` exited `0` on both Layer 0 (`13/13 exact, 129,126,848 bytes`) and Layer 3 (`18/18 exact, 128,559,616 bytes, 1 stacked-expert skipped by design`). That exemption skips `86.7%` of shard 82 (`1,677,721,600 B` of `1,935,428,544 B`) and leaves `SafetensorsFile::ReadRawRange` unverified against an oracle.
   - When we verified all 41 `mlp.experts.down_proj.<e>` tensors present in `test_data\qwen38_m2\layer3_qsa.bin` directly against SHA-256-verified shard 82 (`0fe8d836b886ac8942f74e835e17487f53454e96bf38263d45fb329006dde7a9`, `observed`), **40 matched byte-for-byte, and 1 (`mlp.experts.down_proj.207`, tensor #95) had 4,090 differing bytes spanning `4,096` bytes** at file offset `0x1ed20000..0x1ed20fff` in `layer3_qsa.bin`, filled with `870709c0870709c0...` (`observed`). The exemption hid a corrupted oracle page. Also, line 199 checks `t.name.find(".mlp.experts.")` without checking `t.Ndim() == 3`, so any 2-D tensor under `.mlp.experts.` would also be skipped (`inferred`).

4. **`.n22` packer determinism check (`src/tools/pack_real.cpp:235,257,388-396`):**
   - Runs `PackShard` once (`line 235`), writes `res.tensors` to `out_path` (`line 257`), and writes the **same `res.tensors` buffer** to `out_path + ".again"` (`line 389`). Only proves `WriteN22File` serialization is deterministic; misses any non-determinism in `SafetensorsFile`, `ConvertToF32`, `QuantizeMatrixEx`, uninitialized padding, or future multi-threaded packing (`inferred`).

5. **QSA Sparse Indexer never drops a token in any M2/M3 test (`src/bench/m2_layer_verify.cpp:624,629`, `shaders/m2_qsa_attn.hlsl:181-237`):**
   - `block_topk = indexer_budget / indexer_compress_ratio`. In `synthetic_tiny` (`budget=8, comp=4 => block_topk=2`), `m2_layer_verify` runs `8` steps (`n_blk <= 2 <= block_topk`). In `Qwen3.8` (`budget=2048, comp=4 => block_topk=512`), `m2_layer_verify` runs `5` steps (`n_blk = 1`) and M3 runs `max_seq = 64` (`n_blk <= 16`). Thus `min(block_topk, n_blk) == n_blk` everywhere, forcing `VisMask[0..seq_len-1] = 1` in **every test in the repo** (`inferred` from `observed` specs/code).

---

### Area B — Untested code paths in `src/io/safetensors.{h,cpp}` (`WEAK`)

- **`HalfToF32` (`src/io/safetensors.cpp:204-230`):** Untested by `n22_st_test` (`BF16=349` in shard 1, `BF16=33` in shard 82; `0` F16 tensors, `observed`). Exhaustive Python verification of `HalfToF32`'s exact bit-logic across all `65,536` `uint16_t` inputs against `struct.unpack('<e', ...)` yielded **`0 / 65,536` mismatches** (all 2,046 subnormals, `±0.0`, normals, `±Inf`, and NaNs bit-exact; `observed`). Still, it duplicates `F16ToF32` in `src/pack/n22_pack.cpp:31` (already included on line 11).
- **`ConvertToF32` integer & dtype mismatch (`src/io/safetensors.h:62` vs `src/io/safetensors.cpp:358,474-487`):** Header documents *"Integers are cast"*, and `Open()` accepts `I16`, `I8`, `U8`, `Bool`, `F8_E4M3`, `F8_E5M2`, but `ConvertToF32` only implements `I64` and `I32`, failing on the remaining accepted dtypes (`observed` in code).
- **`RowsCols()` (`src/io/safetensors.cpp:235-242`):**
  - `shape == []` (valid 0-D scalar with `numel = 1` accepted by `Open()` at line 373) returns `rows = 1, cols = 0`, which `PackShard` (`shard_pack.cpp:88`) then rejects as `"empty tensor"` (`inferred`).
  - 3-D+ non-expert tensors collapse `shape[1..]` into `uint32_t cols` with unchecked 64->32-bit narrowing (`static_cast<uint32_t>(rest)`). `linear_attn.conv1d.weight` (`[10240, 1, 4]` -> `10240 x 4`) only remained `F32` in `PackShard` via the `cols % 32 != 0` fallback (`observed` in `reports/m4_6_pack_layer0.json:23`); a kernel with `cols = 32` would be quantized to `Q8_G32` and break `pso_gdn` (`m2_gdn_decode.hlsl:6`, which reads raw floats).
- **Header & offset validation gaps (`src/io/safetensors.cpp:316,374-387`):**
  - `if (hlen == 0 || hlen + 8 > file_size_)` (`line 316`): if `hlen >= UINT64_MAX - 7`, `hlen + 8` wraps mod $2^{64}$, bypassing the check and throwing uncaught `std::bad_alloc` at `hdr.resize` (`line 325`, `inferred`).
  - `t.numel *= d` and `t.numel * DtypeSize(t.dtype)` (`lines 374-376`) do not guard against `uint64_t` multiplication overflow (`inferred`).
  - Duplicate tensor keys overwrite `index_[t.name]` while keeping both entries in `tensors_`; overlapping `[begin, end)` spans across tensors are not rejected (`inferred`).
- **`ReadRawRange` (`src/io/safetensors.cpp:425-442`):** Overflow-safe (`byte_offset > t.nbytes || byte_count > t.nbytes - byte_offset`), handles exact tensor end `(t.nbytes, 0)` cleanly (`inferred`).
- **Endianness (`src/io/safetensors.cpp:315,454-483`):** Header length explicitly decodes little-endian bytes, while `ConvertToF32` casts `raw` pointers directly (`reinterpret_cast<const uint16_t*>`, etc.) assuming a little-endian host without `static_assert` (`inferred`).

---

### Area C — PLE oracle & PLE layer (`INDEXER SOUND / LAYER BROKEN FOR DECODE`)

- **Independent check vs `modeling_qwen4_exp.py`:**
  - `C:\Users\6700XT\AppData\Local\Temp\opencode\modeling_qwen4_exp.py:1223-1295` (`Qwen4ExpTextNGramEmbedding`) uses vectorized `torch.cummax`, `gather`, `torch.where`, `bitwise_xor`, and `torch.remainder`. Re-implementing that vectorized pipeline directly in NumPy (`int64` + `np.maximum.accumulate` + `np.take_along_axis` + `np.remainder`) matched all `10/10` cases (`1,024` indices) in `specs/ple_index_vectors.json` with **`0` mismatches** (`observed`).
  - `n22_ple_index_test.exe specs\ple_index_vectors.txt` passed (`exit 0`, `10/10 cases exact, 8 structural checks, 3 sentinels`, `observed`).
- **Untested `FloorMod` negative/wrap path (`src/core/ple.cpp:13-24`):**
  - Upstream `_build_layer_multipliers` (`modeling_qwen4_exp.py:1158`) caps each multiplier at `(2^63 - 1) // vocab_size`. For any valid Qwen3.8 token (`<= 248320`), `max_product = 5.886e18 < INT64_MAX (9.223e18)`. Across all 252 products in `specs/ple_index_vectors.json`, **`0` wrapped $2^{64}$ and `0` produced negative `int64`** (`observed`). Hence `if (r < 0) r += bb;` in `FloorMod` was never exercised by the oracle suite (`observed`). Also, `FloorMod` casts `uint64_t b` to signed `int64_t bb`, which would invert signs if `b > INT64_MAX` (`inferred`).
- **CRITICAL: `PleLayer::Forward` has no recurrent conv state for decode (`src/core/ple_layer.cpp:130-141` vs `modeling_qwen4_exp.py:1331-1350`):**
  - Upstream `_short_conv` maintains `short_conv_state_len = (4 - 1) * 3 = 9` previous `norm_conv` frames across decode steps (`cache.update_conv_state(..., state_idx=1)`).
  - `PleLayer` has **no state member** and `Forward` is `const`. On single-token decode (`t = 1`), `pad = 9, dil = 3` gives `src = -9, -6, -3, 0`, so `k = 0, 1, 2` hit `if (src < 0) continue;` (`line 136`) and **silently evaluate to zero** (`inferred` from code + `documented` upstream). `n22_ple_layer_test` (`exit 0`, `rel_L2 = 7.696e-7`) missed this because `scripts/ple_layer_oracle.py` only tested a single `T = 10` prefill from `t = 0`.
- **CRITICAL: `PleLayer::Forward` passes `H` instead of `ple_embed_dim` (`src/core/ple_layer.cpp:64-68`):**
  - `Gemv(w_.key_proj.data(), embeddings + i * H, hcH, H, ...)` and `Gemv(w_.value_proj.data(), embeddings + i * H, H, H, ...)` use `H` (`shape_.hidden`) instead of `shape_.ple_embed_dim`. Only passed `n22_ple_layer_test` because `hidden == ple_embed_dim == 2560` in Qwen3.8; any model where `ple_embed_dim != hidden` triggers out-of-bounds memory reads (`observed` in code).
- **Unwired in engine & `ple_layer_ids` 1-based convention:**
  - `ple_layer_ids: [2]` in `config.json:111` / `qwen38_flash_next.model_spec.json:46` is **1-based** (`modeling_qwen4_exp.py:1387`: `layer_idx + 1 in config.ple_layer_ids`), mapping to 0-based `model.language_model.layers.1.ple.*` in `m4_2_model_map.json`. Neither `PleIndexer` nor `PleLayer` is wired into `ModelSpec` (missing `ple_embed_dim`, `ple_conv_kernel_size`, `ngram_size`, `heads_per_ngram`, `eos_token_id`), `PackShard`, `TaylormadeLayerRunner`, or `GraphModel`.
  - Also, `README.md:438` and `M4_PREFLIGHT_2026-11-27.md:122` state PLE costs *"40 KB/token"* (contradicting `README.md:445,484` `5 KB` / `5,120 B/token`), and ignore the `layers.1.ple.{key_proj,value_proj}` dense GEMVs (`65.5 MB` BF16 / `~33.5 MB` Q8, `observed` in `m4_2_model_map.json`).

---

### Area D — M2 "real weights" claim vs synthetic inputs (`WEAK`)

- **Confirmed (`observed`):** Both `src/bench/m2_layer_verify.cpp:544` and `scripts/fetch_m2_qwen38_slice.py:192` construct inputs via `0.02f * std::sin(static_cast<float>((i + t * 97u) * 13u + 6700u))` — bounded `[-0.02, +0.02]` sinusoids, not real token embeddings or hidden states from prior layers.
- **False claim in `README.md:72-73,196-197` (`observed`):** README twice states *"the fixtures carry only the experts real calibration traffic touched (66 of 512 for L0, 41 for L3)"*. `scripts/fetch_m2_qwen38_slice.py:192,344-345` proves those 66 (L0) and 41 (L3) experts came from feeding the `0.02 * sin(...)` wave directly into Layers 0 and 3, **never real text or calibration traffic**.
- **Untested as a result (`inferred`):**
  1. Real transformer activation outliers (magnitude spikes > 10× RMS, channel-correlated across layers and amplified by `ple` / `hc_norm`).
  2. Real Layer 0 entry geometry (`embed_tokens` tiled identically across all 4 `hc_count` streams, `modeling_qwen4_exp.py:1583`).
  3. Real routing concentration/locality (M3.6's `9.11 / 10` consecutive-token overlap is measured on the smooth `sin` proxy, not text).
  4. QSA sparse block eviction (`seq_len <= 5` vs `budget = 2048`).

---

### Area E — Expert slicing, role mapping, and partial stores (`BROKEN`)

1. **Quantisation role divergence (`src/pack/pack_roles.cpp:23-36` vs `src/core/layer_runtime.cpp:98-130`):**
   - M2 (`BuildAndUploadLayer`) packed `*.block_inject_weight.weight` and `mlp.shared_expert_gate.weight` with `router_gate_quant` (`F32`), and `linear_attn.conv1d.weight` with `norm_quant` (`F32`).
   - M4 (`ClassifyTensorRole`) has **no rule** for `block_inject_weight.weight`, `shared_expert_gate.weight`, or `conv1d.weight`, so all three fall through to `TensorRole::Dense` (`Q8_G32`). In `reports/m4_6_pack_layer0.json:18` and `reports/m4_8_pack_layer3_full.json:534-535`, `block_inject_weight` and `shared_expert_gate` were silently quantized to `Q8_G32` (`observed`), while `conv1d.weight` only escaped quantization because `cols = 4` triggered the `cols % 32 != 0` F32 fallback (`observed`).
2. **Half-layer stores pass all checks (`src/pack/shard_pack.cpp:27`, `src/core/n22_format.h:20-29`):**
   - `PackShard` reads one `.safetensors` file and writes a standalone `.n22`. Because Layer 3 spans shards 81 and 82, `D:\taylormade_m4\store\layer3_qsa_all.n22` (`reports/m4_8_pack_layer3_full.json:6`, `530` records) is **missing all 512 `mlp.experts.gate_up_proj` weights and all 4 `attn_hyper_connection.*` weights**, yet reports `9/9 PASS` (`observed`).
   - `N22FileHeader` has no completeness flag, expert range (`begin/end`), or layer prefix, and `LoadN22File` (`src/pack/n22_pack.cpp:292-320`) never checks `header.spec_sha256`. Nothing prevents a `--experts 0-4` or single-shard `.n22` from being loaded as complete (`inferred`).
3. **Slicing bounds & CLI parsing (`src/pack/shard_pack.cpp:43-49`, `src/tools/pack_real.cpp:181-190`):**
   - `per_expert_bytes = rows * cols * elem` uses `uint64_t` and does not overflow (`2560 * 640 * 2 = 3,276,800`), and `end == n_exp` (`512`) is safe (`e < end` runs `0..511`, `observed`).
   - However: `--experts 0-0` sets `expert_end = 0`, which means *"all 512"* (`shard_pack.cpp:47`); `--experts 600-700` clamps `begin = end = 512` and silently packs `0` experts (`PASS` if dense tensors exist); negative or non-numeric `--experts` throws uncaught `std::invalid_argument` from `std::stoul` (`inferred`).

---

### Area F — Quantisation & operator-probe claims (`MIXED`)

- **7-point vs 25-point alpha sweep (`src/pack/n22_pack.cpp:115`, `src/tools/pack_real.cpp:338-347`): `SOUND`.**
  - Checked on shard 82 `down_proj.0` (`[2560, 640]`, `51,200` groups) with our own 100-point grid `[0.30..1.00]` (`observed`):
    - `Q4_G32`: `1pt (alpha=1.0) = 0.09271`, `7pt = 0.08779`, `25pt [0.55..1.27] = 0.08702`, `100pt [0.30..1.00] = 0.08714` (`0 / 51,200` groups chose `< 0.68`; `6,929 / 51,200` chose `> 1.0` in 25pt).
    - `Q3_G32`: `1pt = 0.20859`, `7pt = 0.18101`, `25pt = 0.18035`, `100pt [0.30..1.00] = 0.18012` (`1,042 / 51,200` chose `< 0.68`, `0 / 51,200` `< 0.55`).
  - Comparison uses identical experts (`k * stride`), identical PRNG seeds (`6700 + e`), and a valid `0.0` F32 control (`observed` in `pack_real.cpp:362`, `README.md:553`).
- **Heavy-tailed probe (`src/tools/pack_real.cpp:111-116`, `README.md:545-567`): `WEAK / MISLEADING`.**
  - The claim *"Output error equals weight error, for both input shapes ... 8.8% is the true operator-level cost of Q4_G32"* over-reads an artifact of the probe generator:
    1. Gaussian agreement is a mathematical identity ($\mathbb{E}\|\Delta W x\|^2 / \mathbb{E}\|Wx\|^2 = \|\Delta W\|_F^2 / \|W\|_F^2$).
    2. Scaling fixed columns `i % 64 == 0` by `8×` is **independent of `W`**. On shard-82 `down_proj.0`, column-wise `rel_L2` varies only mildly across columns (`min = 0.07823`, `median = 0.08805`, `max = 0.09592`), so putting `64×` variance on columns `{0, 64, ..., 576}` gives analytic `rel_L2 = 0.08774` (matching `0.08779`) simply by averaging 10 unrelated columns (`observed`).
    3. Real outlier risk is input correlation with error-concentrated directions of $\Delta W$: along $\Delta W$'s top right singular vector, shard-82 `down_proj.0` hits **`||dW v|| / ||W v|| = 0.12961`** (+47.6% above `0.08779`, `observed`).
  - Minor probe bug (`src/tools/pack_real.cpp:314`): `break;` stops after the first 3-D `.experts.` tensor, so on a multi-projection layer shard it skips probing `gate_up_proj` (`observed` in code).

---

### Area G — Process & documentation alignment (`WEAK`)

1. **12-Number Audit (`README.md` / `M3_EXIT_SUMMARY` / `M4_PREFLIGHT` vs `reports/*.json`, `observed`):**
   - **Matched (7/12):** M1.2a 64 MiB MALL (`1,425.8` vs `1425.77 GB/s`), M1.3 cold GDDR6 (`333.0` vs `333.04 GB/s`) & WDDM (`0.053` vs `0.05264 ms`), M1.4 DirectStorage dual (`4.65` vs `4.65 GB/s`), M4 model map (`360.00 GB`, `1,658` tensors, `241.592 GB` experts, `102.466 GB` PLE), M4 reader L0/L3 (`13/13` = `129,126,848 B`, `18/18` = `128,559,616 B`), M4 PLE layer (`7.7e-7` vs `7.696113e-7`), M4 probe (`8.79e-2`, `0.996131`).
   - **Drifted / Mismatched / Broken (5/12):**
     - `README.md:50-51` (M2 K2 Arm 3): states `2.020 ms/layer => 10.3 tok/s (11.0 fused)` and `26.1 -> 26.1 GB/s (0 CPU slowdown)`. Committed `reports/m2_layer_verify.json:36-51` (overwritten across M4 commits) reports `2.1554 ms => 9.67 tok/s (10.35 fused)` and `22.61 -> 24.78 GB/s`, while our live rerun measured `1.999 ms => 10.4 tok/s (11.1 fused)` and `CPU 27.0 -> 23.7 GB/s` (`-12%` CPU BW under contention).
     - `README.md:67-68` (M3.1 S1/S2): states `submits = 192 / 145` and S2 `dense = 122.0 ms`; `reports/m3_1_depth.json:8-9` records `submits_per_token = 144 / 97` and `dense_ms = 125.15`.
     - `M3_EXIT_SUMMARY:46` & `README.md:94`: cite `m3_1_depth.json` for `0.673 ms vs 2.931 ms (4.36×)`; those numbers actually live in `m3_1_all_gpu.json:12`, whereas `m3_1_depth.json:12` has `0.6445 ms vs 2.8327 ms (4.40×)`.
     - `M3_EXIT_SUMMARY` §1 (`lines 26,33`) quotes `15.01` / `16.78 tok/s` (`m3_5_hot3/66.json`), while §2 (`lines 47-48`) quotes `16.15` / `18.32 tok/s` (`m3_3_interleave.json` / `m3_1_all_gpu.json`) without noting they are different runs/flags.
     - `README.md:330-332` (M3.10): states `Generated ids: 670 383 610 882 447 975 888 719` (`61.8 ms for 8 tokens`), while `reports/m3_10_graph.json` records `[130, 682, 669, 159, 112, 767]` (`206.857 ms for 6 tokens`) — **and `reports/m3_10_graph.json` is invalid UTF-8** (raw byte `0xc6` at offset 357 from unescaped `generated_text` in `src/bench/m3_10_graph.cpp:105`), failing `json.loads`.

2. **`SPEC-002` §8.1 annotation vs `M4_PREFLIGHT.md` (`inferred` from `observed` record sizes):**
   - `SPEC-002` §8.1 (`line 132`) correctly notes pure `Q4_G32` (`24,576 * 2,764,800 B = 67.95 GB`) only covers `75.3%` in `5.53 GB VRAM + 45.6 GB DDR4`.
   - However, `SPEC-002:132` then claims *"`Q3_G32` for the cold tail is what closes the gap, exactly as this decision states. The `100%` figure in the sentence above is true only when the cold tail is Q3."* That is **arithmetically false**: a `Q3_G32` expert is `1,433,600 B` (`gate_up`) + `716,800 B` (`down`) = `2,150,400 B`, so `16,500` warm Q4 (`45.619 GB`) + `6,076` cold Q3 (`13.066 GB`) = **`58.685 GB` in DDR4**, which overflows `45.6 GB` (and `52.5 GB` total free RAM) — as `M4_PREFLIGHT.md:88` already showed (`Fits 45.6 GB? no`). Only making nearly all DDR4 experts `Q3_G32` (`22,576 * 2.1504 MB = 48.55 GB` + `2,000` hot VRAM) approaches RAM residency.
   - `SPEC-002` §7 M4 status (`line 124`) also still says *"no safetensors -> `.n22` packer yet"*, stale after commits `ce5a937..4a81556`.

3. **M3 withdrawals (`1.48×`, `22.4 tok/s`):** Repo-wide search confirmed all occurrences (`3` hits each) are strictly inside explicit withdrawal/correction notes (`README.md:75,161`, `M3_EXIT_SUMMARY:65-66,130`). Clean (`observed`).

---

## 2. Ranked Findings

1. **`[BLOCKING]` `m2_qsa_attn.hlsl` hardcodes `groupshared float s_scores[1024]` -> guaranteed LDS OOB corruption at `seq_len > 1024`** (`observed` in code / `inferred` overflow)
   - **Location:** `shaders/m2_qsa_attn.hlsl:40-43,193,203,223,256,263,270`
   - **Reasoning:** Mode 2 indexes `s_scores[tok]` for `tok in 0..seq_len-1` (overflows at `pos >= 1024`, long before `32K` Gate 2/3 or even the `2048` indexer budget). Mode 1 indexes `s_scores[b]` up to `n_blk` (overflows at `pos >= 4096`). `s_buf[256]`, `s_iq[4*128]`, `bk_raw[128]` also hardcode Qwen3.8 dims while evading `CheckInvariantI1`.

2. **`[BLOCKING]` `GraphModel::Logits` uses a nonexistent `final_norm.weight` on branch 0 instead of `hyper_connection_mixer` -> discards 75% of the 4-branch residual stream** (`observed`)
   - **Location:** `src/serve/graph_model.cpp:94,100,198-204` vs `modeling_qwen4_exp.py:1495,1596` & `reports/m4_2_model_map.json`
   - **Evidence:** Real `Qwen3.8-Flash-Next` checkpoint has `model.language_model.hyper_connection_mixer.{hc_norm,input_mix_weight_down,input_mix_weight_up}.weight` and no `final_norm.weight`. Directly refutes `M3_EXIT_SUMMARY:97`.

3. **`[BLOCKING]` `PleLayer::Forward` is stateless -> drops 3 of 4 dilated conv taps on every single-token decode step** (`observed` in code / `documented` upstream)
   - **Location:** `src/core/ple_layer.h:43-67`, `src/core/ple_layer.cpp:130-141` vs `modeling_qwen4_exp.py:1331-1350`
   - **Reasoning:** Upstream caches `9` prior `norm_conv` steps (`short_conv_state_len = (4-1)*3`). In `PleLayer::Forward`, `t = 1` sets `src = -9, -6, -3` for `k = 0, 1, 2` and skips them (`continue`), missing `n22_ple_layer_test` because `ple_layer_oracle.py` only tested `T = 10` prefill from `t = 0`.

4. **`[BLOCKING]` `n22_pack_real --expert-quant cold` (`Q3_G32`) unconditionally fails its accuracy gate (`exit 1`)** (`observed`)
   - **Location:** `src/tools/pack_real.cpp:295,301-302`
   - **Command:** `.\build\n22_pack_real.exe "D:\taylormade_m4\raw\model-00082-of-00131.safetensors" "specs\qwen38_flash_next.model_spec.json" "model.language_model.layers.3." "<scratch>\l3_cold.n22" --experts 0-2 --expert-quant cold` -> `exit 1`, `worst quantised rel_L2 1.810e-01`, `cos 0.983481`.

5. **`[HIGH]` Silent 4,096-byte corruption in gitignored M2 oracle `test_data\qwen38_m2\layer3_qsa.bin` (`0x1ed20000..0x1ed20fff`)** (`observed`)
   - **Location:** `test_data/qwen38_m2/layer3_qsa.bin` tensor #95 (`mlp.experts.down_proj.207`), `src/bench/st_reader_test.cpp:148,199`
   - **Evidence:** Against SHA-256-verified shard 82 (`0fe8d836...e7a9`), 40/41 oracle experts match byte-for-byte, while `down_proj.207` has 4,090 differing bytes in one aligned 4 KB page overwritten with `870709c0870709c0...`. `n22_st_test` exited `0` because it skips `.mlp.experts.`.

6. **`[HIGH]` `pack_roles.cpp` misclassifies `block_inject_weight.weight`, `mlp.shared_expert_gate.weight`, and `conv1d.weight` as `Dense` (`Q8_G32`) instead of M2's `F32`** (`observed`)
   - **Location:** `src/pack/pack_roles.cpp:23-36` vs `src/core/layer_runtime.cpp:101,109,130`, `reports/m4_6_pack_layer0.json:18`, `reports/m4_8_pack_layer3_full.json:534-535`.

7. **`[HIGH]` `PleLayer::Forward` indexes `embeddings` by `H` (`hidden`) instead of `ple_embed_dim` -> OOB heap read whenever `ple_embed_dim != hidden`** (`observed` in code)
   - **Location:** `src/core/ple_layer.cpp:64-68`.

8. **`[HIGH]` QSA sparse indexer (`Qwen4ExpTextQSAIndexer`) has 0% effective test coverage across M2 and M3** (`inferred` from `observed` configs)
   - **Location:** `src/bench/m2_layer_verify.cpp:624,629`, `specs/synthetic_tiny.model_spec.json:29-30`, `specs/qwen38_flash_next.model_spec.json:39-40` (`block_topk >= n_blk` in all tests).

9. **`[HIGH]` Single-shard `PackShard` + header-only `N22FileHeader` writes half-layer `.n22` stores that pass `9/9` checks (`layer3_qsa_all.n22` lacks all 512 `gate_up_proj` + `attn_hyper_connection`)** (`observed`)
   - **Location:** `src/pack/shard_pack.cpp:27-50`, `src/core/n22_format.h:20-29`, `src/pack/n22_pack.cpp:292-320`, `reports/m4_8_pack_layer3_full.json:6`.

10. **`[HIGH]` `SPEC-002` §8.1's `Q4+Q3` DDR4 claim (`58.69 GB`) overflows `45.6 GB` usable DDR4 and contradicts `M4_PREFLIGHT.md:88`** (`inferred` from `observed` record sizes)
    - **Location:** `SPEC-002-taylormade.md:130-132` vs `reports/M4_PREFLIGHT_2026-11-27.md:88-90`.

11. **`[MEDIUM]` `CheckInvariantI1` blind spots (non-recursive 3-dir scan, skips `src/io`/`src/tools`/`src/serve`/`shaders/m3_*`, vacuous pass outside repo root, 5-token list)** (`observed`)
    - **Location:** `src/bench/m2_layer_verify.cpp:420-444`, `src/core/model_spec.h:56-57`, `src/serve/n22_serve.cpp:243`.

12. **`[MEDIUM]` `pack_real.cpp` determinism check skips `PackShard`, heavy-tailed probe conflates `i % 64 == 0` with real outliers, and `--probe` skips 2nd stacked expert tensor** (`observed`)
    - **Location:** `src/tools/pack_real.cpp:111-116,235,314,389` (top singular vector of `ΔW` hits `0.12961` vs `0.08779`).

13. **`[MEDIUM]` `SafetensorsFile` boundary/overflow gaps (`hlen + 8` wrap -> uncaught `bad_alloc`, `numel` overflow, 0-D scalar `(1, 0)` rejected by `PackShard`, `ConvertToF32` missing `I8/I16/U8/Bool`, no duplicate-key or overlap checks)** (`observed` in code / `inferred`)
    - **Location:** `src/io/safetensors.h:62`, `src/io/safetensors.cpp:236,316,374-387,474-487`.

14. **`[MEDIUM]` False `README.md` claim that M2 fixtures hold *"real calibration traffic"* experts (actually `0.02 * sin(...)`), plus malformed non-UTF-8 `reports/m3_10_graph.json` and stale M3.10 numbers** (`observed`)
    - **Location:** `README.md:72-73,196-197,330-332`, `scripts/fetch_m2_qwen38_slice.py:192`, `src/bench/m3_10_graph.cpp:105`, `reports/m3_10_graph.json`.

15. **`[LOW]` `n22_serve.cpp` reports `"total_tokens": gen` instead of `prompt_len + gen`, `JsonBool` matches across subsequent fields, and `--experts` crashes on negative input / aliases `0-0` to all 512** (`observed` in code)
    - **Location:** `src/serve/n22_serve.cpp:132-141,395`, `src/tools/pack_real.cpp:181-190`, `src/pack/shard_pack.cpp:47`.

16. **`[NIT]` Duplicate `HalfToF32` (`safetensors.cpp:204`) alongside `F16ToF32` (`n22_pack.cpp:31`), `n22_tok_test` defaults to `6/104` vectors unless passed extra files, and `README.md` mixes `40 KB/tok` (`line 438`) vs `5 KB/tok` (`line 445`) for PLE** (`observed`)
    - **Location:** `src/io/safetensors.cpp:11,204`, `src/bench/tok_test.cpp:27`, `README.md:438,445,484`.

---

## 3. Claims That Could Not Be Verified

1. **`llama-bench` Vulkan `74.77 tok/s` dense 7B baseline (`SPEC-002:26`):** External benchmark; GPU benchmarks excluded by review ground rules (`unverified`).
2. **M1 GPU/NVMe hardware sweep numbers (`1,425.8 GB/s` MALL, `398.5 vs 395.7 GB/s` HIP `SLC=1`, `333.0 GB/s` Q4 GEMV, `4.65 GB/s` DirectStorage) and M3 GPU timing sweeps (`m3_1..m3_8`):** Committed JSON artifacts agree with `README.md` (`observed` in JSON), not re-run under review ground rule *"Do not run GPU benchmarks or start servers"* (`unverified` live).
3. **`n22_serve` live HTTP/SSE execution (`README.md:293-299`):** Not started per ground rules; code inspection confirmed UTF-8 boundary framing and caught the `total_tokens` defect (`unverified` live).
4. **Remote HuggingFace HTTP range fetches (all-131-shard `223.4 KB` map and shards 5 / 37 PLE constants, `README.md:467-484`):** Verified against local cached headers (`D:\taylormade_m4\headers\`), `reports/m4_2_model_map.json`, and local SHA-256 on shards 1 & 82 (`3a092d3a…` and `0fe8d836…`), not re-fetched over the network (`unverified` live HTTP).
5. **Real-text routing distribution and perplexity/tool-call impact of `Q4_G32` (`8.8%`) / `Q3_G32` (`18.1%`) (`Gate 3`):** No full packed store or `Qwen3.8-Flash-Next` text run exists yet (`unverified`).

---

## 4. What Should Not Ship (And Why)

1. **Do NOT run the 360 GB -> `.n22` store build with `n22_pack_real` as written:**
   - `pack_roles.cpp` quantizes `block_inject_weight` and `shared_expert_gate` to `Q8_G32` instead of M2's `F32`;
   - `--expert-quant cold` (`Q3_G32`) fails with `exit 1`;
   - Single-shard packing produces incomplete half-layers (`layer3_qsa_all.n22` misses all 512 `gate_up_proj` + `attn_hyper_connection`), and neither the 128-shard PLE table nor `hyper_connection_mixer` / `embed_tokens` / `lm_head` is packed.
2. **Do NOT ship `m2_qsa_attn.hlsl` for `seq_len > 1024`:** `s_scores[1024]` corrupts LDS starting at token 1025, and sparse block eviction has zero effective test coverage.
3. **Do NOT connect `PleLayer` or `GraphModel` to real weights before fixing:**
   - `PleLayer`'s missing 9-step dilated `conv_state` for decode (and `hidden` vs `ple_embed_dim` indexing);
   - `GraphModel::Logits`'s missing `hyper_connection_mixer` (currently discarding 3 of 4 residual branches).
4. **Do NOT rely on `test_data\qwen38_m2\layer3_qsa.bin` unsealed:** Repair or re-fetch `down_proj.207` (`0x1ed20000..0x1ed20fff`), add a SHA-256 manifest for `test_data\`, and make `n22_st_test` verify stacked-expert byte slices instead of exempting them.

---

## Appendix — Verification Commands Executed (`observed`)

- `powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1` -> `exit 0` (`ninja: no work to do`)
- `.\build\n22_st_test.exe "D:\taylormade_m4\raw\model-00001-of-00131.safetensors" "test_data\qwen38_m2\layer0_gdn.bin" 0` -> `exit 0` (`13/13 exact, 129126848 B, worst |diff| 0.000e+00, 2/2 negatives`)
- `.\build\n22_st_test.exe "D:\taylormade_m4\raw\model-00082-of-00131.safetensors" "test_data\qwen38_m2\layer3_qsa.bin" 3` -> `exit 0` (`18/18 exact, 128559616 B, 1 stacked-expert skipped, 2/2 negatives`)
- `.\build\n22_ple_index_test.exe "specs\ple_index_vectors.txt"` -> `exit 0` (`1024 index values, 10/10 cases exact, 8 structural checks, 3 sentinels`)
- `.\build\n22_ple_layer_test.exe "test_data\ple\ple_layer_fixture.bin"` -> `exit 0` (`T=10, elements=102400, rel_L2=7.696e-07, cos=1.000000000, gate max|diff|=2.027e-06`)
- `.\build\n22_tok_test.exe` on `tokenizer_vectors.txt` (`6/6`), `tokenizer_vectors_extra.txt` (`78/78`), `tokenizer_vectors_unicode.txt` (`20/20`) -> all `exit 0` (`104/104 exact`)
- `.\build\n22_m2_verify.exe` -> `exit 0` (`ALL M2 GATES PASS`; K2 Arm 3 `1.999 ms`, `10.4 tok/s`, fused `11.1 tok/s`; CPU BW `27.0 -> 23.7 GB/s`)
- `.\build\n22_pack_real.exe` on L0 (`exit 0`, `13 records`, `fnv1a ae906b4c907e96f4`), L3 `--experts 0-4 --probe 4` (`exit 0`, `22 records`, `worst 8.779e-02`), L3 `--experts 0-2 --expert-quant cold` (**`exit 1`**, `FAIL`, `worst 1.810e-01`)
- Independent Python/NumPy checks: shard 1 & 82 SHA-256 exact match; `HalfToF32` `0/65,536` mismatches; vectorized NumPy HF PLE port `0/10` case mismatches; shard-82 `down_proj` vs `layer3_qsa.bin` (`40` exact, `1` corrupted 4 KB page at `0x1ed20000`); `100-pt` `[0.30..1.00]` scale sweep + top singular vector probe (`0.12961`).

`~2,550 words | ~10 min read`
