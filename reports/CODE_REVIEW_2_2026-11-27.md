# Second Adversarial Review — Project Taylormade

**Date:** 2026-11-27  
**Reviewer:** independent subagent, no prior project context  
**Repository:** `C:\Users\6700XT\.gemini\antigravity\scratch\Taylormade`  
**HEAD reviewed:** `1c23852da557bff4196928b51447695fcc33cf23`  
**Required range:** `4a81556..b4cadc9`, plus `1c23852` (landed after the prompt)  
**Working tree:** clean at start and end of review (`git status --porcelain` empty).

Labels used throughout:

- `observed` — I ran it or measured it here, with command and exit code.
- `documented` — checkpoint map, upstream/spec statement, or committed artifact.
- `inferred` — arithmetic or code-path reasoning, not measured.
- `hypothesis` — untested; not a basis for a decision.

No source, `CMakeLists.txt`, `README.md`, `MEMORY/`, rule files, or tracked artifacts were edited. The only file written in the repository is this report. Test executables wrote only under the git-ignored `build/` and `test_data/` trees; all report JSON was redirected to `%TEMP%`.

---

## 0. Verdicts

| Area | Verdict | One-line reason |
|---|---|---|
| **A. Green checks vs stated rules** | **BROKEN** | `ALL M2 GATES PASS` excludes K2 and I5; the pass predicate ignores the free-run output error and routing overlap; I1 is a five-token blacklist that passes when the source tree is absent; the new QSA guard checks the LDS cap but not the allocated KV cache. |
| **B. Store layout / residency** | **MIXED — 3 BLOCKING** | Per-layer layout and the 16 GB ceiling are real; the "whole-layer residency is required" claim is false (per-token working set is 1.0–1.3 GB vs 56.9–72.1 GB resident), the 48-layer loader cannot fit Q4 in 64 GB, the completeness flag can be set on a store missing a shard whose header is absent, and PLE can be omitted silently. |
| **C. PLE row store** | **SOUND, with gaps** | Ordering guard and 64-bit seek are real; a 6-tensor slice is 6/6 full-SHA-256 identical to the checkpoint; the 102 GB build is untested, the loader does not validate store dim/dtype against the model, and no gather timing exists. |
| **D. Streaming writer / reader** | **MIXED — 1 BLOCKING** | Abort/truncation handling is sound and TOC overflow fails loudly; `LoadN22File` performs an unchecked TOC `memcpy` (heap OOB on a corrupt file), there is no writer lock, and the file-backed reader does not verify FNV on `ReadRecord`. |
| **E. Quantisation / accuracy bands** | **BROKEN as an accuracy gate** | The bands are calibrated to the observed numbers (Q4 and Q3 are each ~1.37× measured), are not enforced by the multi-shard build at all, and no downstream text/logit/perplexity artifact exists. The no-search quantiser passes every band, so the gate cannot even detect the regression it was tuned around. |
| **F. Benchmarks and claimed numbers** | **WEAK** | Layer 0/1 record counts, source bytes, packed bytes and complete name sets reproduce exactly from `m4_2_model_map.json`; but the "hashes verified" are container self-consistency, the Q3/Q8/three-config probe rows have no committed JSON, README K2 numbers are stale against the current `m2_layer_verify.json`, and `m3_10_graph.json` is invalid UTF-8. |
| **G. Process and honesty** | **WEAK** | Several checks pass with the feature absent (`n22_m4_fixes_test` skips whole sections; `--self-test` only simulates the DAG; the QSA probe checks counts not selection); `--delete-shards` deletes sources before `Close`/verification, contradicting the README; "bit-identical logits" is a self-comparison, not a reference comparison. |

---

## 1. Evidence ledger

All commands run from the repository root unless stated. `EXIT` is the process exit code.

| ID | Command | Result | EXIT |
|---|---|---|---|
| E1 | `powershell -ExecutionPolicy Bypass -File .\build.ps1` | `ninja: no work to do`; `Build OK` | 0 |
| E2 | `.\build\n22_m2_verify.exe "$env:TEMP\m2_review.json"` | six suites PASS; `ALL M2 GATES PASS` | 0 |
| E3 | same exe from `%TEMP%` (absolute path) | `[M2 / Gate I1] ... PASS`; then `LoadModelSpec tiny failed` | 1 |
| E4 | `.\build\n22_m4_fixes_test.exe` | `41/41 checks`; PASS; prints layer-0 spec-sha mismatch warning | 0 |
| E5 | `.\build\n22_st_test.exe "D:\taylormade_m4\raw\model-00082-of-00131.safetensors" "test_data\qwen38_m2\layer3_qsa.bin" 3` | `59 exact / 59 attempted`, `2/2 negatives` | 0 |
| E6 | `.\build\n22_ple_store_test.exe test_data/verify` | `11/11` | 0 |
| E7 | `.\build\n22_ple_store_test.exe test_data/verify --large` | `15/15`, 2.56 GB store, boundary rows exact | 0 |
| E8 | `.\build\n22_ple_index_test.exe specs/ple_index_vectors.txt <temp>` | `10/10`, `8` structural checks, `3` sentinels | 0 |
| E9 | `.\build\n22_ple_layer_test.exe test_data/ple/ple_layer_fixture.bin <temp>` | `5/5`; decode-vs-prefill `0.000e+00`; no-reset sentinel `1.579e-01` | 0 |
| E10 | `.\build\n22_tok_test.exe` | `6/6 vectors exact` | 0 |
| E11 | `uv run --no-project python scripts/ple_map_guard_test.py` | `7/7 guards fire` (6 guards + clean control) | 0 |
| E12 | `uv run --no-project python scripts/build_m4_store.py --self-test` | 8 checks ok; layer-1 shards `[3,4,5,37]`; 0 re-downloads | 0 |
| E13 | `uv run --no-project python scripts/build_m4_store.py --plan` | `tasks=50`, `unique_shards=131`, `peak_live_shards=34` | 0 |
| E14 | `.\build\n22_qsa_index_probe.exe --trip-guard` | `FATAL: QSA at position 4096 exceeds the kernel LDS capacity` | 3 |
| E15 | `uv run --no-project python scripts/verify_tmfx_fixture.py --shard ...00082... --fixture test_data/qwen38_m2/layer3_qsa.bin --headers ... --layer 3` | `59` checked, `0` mismatched | 0 |
| E16 | `uv run --no-project python scripts/verify_ple_slice.py ... --tensors 0-5` | `6/6 tensors hash-identical`; 4.80 GB | 0 |
| E17 | `.\build\n22_pack_real.exe ... --experts 0-1 --expert-quant hot --probe 4 --probe-quant Q4_G32` | Q4 7-point `8.8075e-2`; `PASS` under band `0.12` | 0 |
| E18 | same with `--expert-quant cold --probe-quant Q3_G32` | Q3 7-point `1.8151e-1`; `PASS` under band `0.25` | 0 |
| E19 | same with `--probe-quant Q8_G32` | Q8 `5.4167e-3`; `PASS` under band `0.02` | 0 |
| E20 | independent Python dequant of `layer0_full.n22` `down_proj.0` and `gate_up_proj.0` against shard BF16 | `rel_L2 8.920e-2` / `9.282e-2`; cosine `0.9960` / `0.9957` | n/a |
| E21 | independent Python recomputation of layer 0/1 source and packed bytes from `m4_2_model_map.json` | `5,187,958,208` / `1,502,105,600` and `5,253,637,848` / `1,537,220,608` — exact matches | n/a |
| E22 | independent Python TOC name-set comparison | layer 0 `1046/1046` exact; layer 1 `1055/1055` exact; zero missing/extra | n/a |
| E23 | Python `json.load` over `reports/*.json` | `m3_10_graph.json` fails: invalid UTF-8 byte `0xC6` | n/a |
| E24 | `.\build\n22_qsa_index_probe.exe "$env:TEMP\qsa_review.json"` | cases 64/1024/2048/2052/4096 all ok; `2052 -> 2048`, `4096 -> 2048`; eviction and 2052 replay PASS; **11 m 38 s** wall | 0 |

The full QSA probe (E24, without `--trip-guard`) was the only GPU job running; it was not concurrent with any other GPU job.

---

## 2. Area A — green checks that do not test their statement

### A1. `CheckInvariantI1` is a five-value blacklist and passes with no source tree — **BLOCKING**

**Claimed rule.** "Invariant I1: Zero model-specific literals in `src/core`, `src/pack`, `shaders/m2_*.hlsl`." The report/README render this as "0 hardcoded model constants".

**What the code does.** `src/bench/m2_layer_verify.cpp:420-444` scans five literal strings
`{"2560","10240","6144","248320","2764800"}` over five directories, skips any directory that
does not exist (`if (!fs::exists(dir)) continue;`), and only scans `shaders/` entries whose
filename starts with `m2_`.

**Consequences, all `observed`:**

- From `%TEMP%`, with no source directories, the gate printed
  `PASS (0 hardcoded model constants ...)` before failing on the missing spec (E3, exit 1).
  The gate therefore certifies a tree it never read.
- The list misses real model-shaped constants that are in scope:
  - `shaders/m2_qsa_attn.hlsl:203,213` — `float bk_raw[128]; float bk[128];` hardcodes
    `indexer_head_dim = 128` in an audited file. `:50-53` sizes LDS from macros, but these
    two arrays do not.
  - `shaders/m2_moe_router.hlsl:25` — `groupshared float s_probs[1024]` hardcodes an
    expert-count capacity; `g_E` is not checked against 1024.
  - `src/core/qsa_limits.h:22` — `TM_QSA_INDEXER_FLOATS 512` is model-shaped
    (`indexer_n_heads * indexer_head_dim`), not only a kernel tile.
  - `src/core/model_spec.h:57-58` — `rope_theta = 10000000.0` and
    `partial_rotary_factor = 0.25` are model defaults.
  - `src/tools/pack_ple.cpp:4` contains `2500012` (a comment, but the scanner reads
    comments); it is only invisible because the token list omits it.
  - `src/bench/ple_index_test.cpp:117,145` contains both `2500012` and `320001536`, but
    `src/bench` is outside the scan.
- The list is a value blacklist, not a structural rule. Any new model constant passes by
  construction. The README's "Still open" section admits the short list, but the gate still
  prints a categorical PASS.

**Verdict:** the extension to `src/io` and `src/tools` is real, but it does not fix the gate.
`src/core/qsa_limits.h` being outside I1 is defensible *as a kernel capacity*, but the
exemption is incomplete: the host never checks the model's `head_dim`, `indexer_n_heads *
indexer_head_dim`, or `num_experts` against the shader capacities. A future spec change
silently writes past `s_buf`, `s_iq`, or `s_probs`.

### A2. `ALL M2 GATES PASS` excludes two of its own gates — **BLOCKING**

**Claimed rule.** The report key and console line say all M2 gates pass.

**What the code does.**
- `src/bench/m2_layer_verify.cpp:973-974`: `all_suites = gate_i1; for (suites) all_suites &= s.pass;`
- `:1040`: `"all_m2_gates_pass": all_suites`
- `:1043-1044`: prints `ALL M2 GATES PASS` and returns `0`.

`k2_cpu_helps` (`:957`) and `vram_under_10800` (`:954`) are computed and written to JSON
(`:1027`, `:989`) but are **never ANDed into `all_suites`**. A run where K2 triggers (CPU
split-plane slower than GPU ReBAR) or where VRAM spills above 10.8 GB still prints
`ALL M2 GATES PASS` and exits `0`. The current artifacts happen to be green, so the
outcome is right; the gate is not.

### A3. The suite pass predicate ignores the free-run output error and routing — **BLOCKING**

**What the code does.** `src/bench/m2_layer_verify.cpp:573-575`:

```
pass = eq < 1e-4 && match_raw < 0.16 && cos_matched > 0.988 && cos_free > 0.988
```

`max_rel_l2_free_raw`, `min_topk_overlap`, and `max_pack_rms_err` are recorded
(`:556-567`) but are not in the predicate. The committed `reports/m2_layer_verify.json`
shows why this matters:

| Suite | free_raw rel_L2 | free_raw cos | overlap | pass |
|---|---:|---:|---:|---|
| Qwen38_Real_L0_GDN_Q8_Ref | **0.1094** | 0.99404 | **9/10** | true |
| Qwen38_Real_L0_GDN_Mixed_D1B | **0.1137** | 0.99353 | **9/10** | true |
| Qwen38_Real_L3_QSA_Mixed_D1B | 0.0491 | 0.99881 | **9/10** | true |

The "free" run is the actual split-plane output against the raw-BF16 reference. A 10.9%
relative output error with one top-10 expert differing is recorded and then declared PASS
because only cosine is bounded. This is the closest thing in the repo to a measured
downstream effect, and it is not gated. It also shows the model is sensitive to a single
routing flip at Q8; §5 uses that.

`eq < 1e-4` compares GPU/AVX2 output against a CPU reference built from the same
`DequantizeMatrix` output, so a symmetric quantiser bug can pass `eq`; only `match_raw`
catches gross weight errors.

### A4. The QSA sequence guard checks the wrong bound — **BLOCKING**

**Claimed rule.** `src/core/qsa_limits.h` and the README claim the seq cap is enforced so
the kernel cannot write past LDS.

**What the code does.** `src/core/layer_runtime.cpp:520-527` checks
`pos + 1 > kN22QsaMaxSeq` (4096) and exits 3. But the buffers the shader writes are sized by
`max_seq`, not by `kN22QsaMaxSeq`:

- `:304-307`: `k_cache = mk(max_seq * sp.attn_kv_dim())`, `v_cache` likewise,
  `idx_k_raw = mk(max_seq * sp.indexer_head_dim)`, `vis_mask = mk(max_seq)`.
- `src/serve/graph_model.h:40`: `uint32_t max_seq = 512;`
- `src/serve/graph_model.cpp:382`: `run->Init(..., cfg.max_seq)`.
- `n22_serve.cpp` has **no** `--max-seq` option (only `--max-tokens`, a generation cap).

At `pos = 512` (a 513-token prompt), the QSA shader writes
`KCache[(512 * nkv + kh) * hd]`, `VisMask[512]`, and `IdxKRawC[512 * ihd]`, all past their
512-entry allocations. The probe does not catch it because `n22_qsa_index_probe.cpp:98-103`
initialises the runner with `need = 4096`, so `max_seq_` equals the LDS cap. The
`--trip-guard` test (E14) also uses 4096. The guard therefore tests the LDS limit but not the
allocation limit — exactly the class of green check this review exists to find.

This is `inferred` from the allocation and indexing code; it was not triggered because the
hard limit forbids starting a server. Severity is BLOCKING because it is a GPU
out-of-bounds write on any prompt longer than 512 tokens, not a quality regression.

### A5. The QSA probe verifies a count, not a selection — **SIGNIFICANT**

`src/bench/qsa_index_probe.cpp:158-161` computes the expected visible count with the same
formula the shader uses (`block_topk * comp + tail`), and `:170-178` only requires that
some tokens were dropped. A selector that returns the *first* 512 blocks, or the *worst*
512 blocks, passes every case. There is no CPU/oracle comparison of block scores, selected
block IDs, or the resulting attention output. The `m4_11` claim "top-K eviction verified"
is therefore true only for coverage, not for correctness of selection.

### A6. Other M2 gates that can pass with the feature broken

- **I5 preflight** (`:954`): computed but not gated (A2).
- **K2 kill criterion** (`:957`): computed but not gated (A2).
- **Pack RMS** (`:539`, `:564`): recorded, not gated; a broken quantiser that stays
  self-consistent can pass.
- **Routing overlap** (`:556`): recorded, not gated; A3.
- **`eq` gate**: GPU vs CPU dequant, not GPU vs source; symmetric quantiser bugs pass.
- **Tiny synthetic suites**: use `RunLayerCpuRef` from the same file; they catch kernel
  bugs, not shared formula bugs.

---

## 3. Area B — store layout and residency

### B1. Per-layer layout, record counts, and the 16 GB ceiling — **holds**

**Claimed.** Per-layer stores of 0.5–5 GB are intended; the 178 GB figure is the sum across
48 layers; no per-layer store exceeds the 16 GB `LoadN22File` ceiling.

**Observed / inferred:**

- Recomputed from `reports/m4_2_model_map.json` and the spec quant policy (E21):
  layer 0 = `5,187,958,208` source → `1,502,105,600` packed, 1046 records;
  layer 1 = `5,253,637,848` source → `1,537,220,608` packed, 1055 records. Both exact.
- TOC name-set comparison (E22): layer 0 `1046/1046`, layer 1 `1055/1055`, zero missing or
  extra. The `m4_12`/`m4_15` `marked_complete: true` is therefore true *for these two
  stores*.
- Layer 1 is the largest at `1,537,220,608` packed bytes (Q4) / `1,222,647,808` (Q3). No
  per-layer store is anywhere near 16 GB; the ceiling cannot be hit by this layout.
- The 16 GB ceiling is real (`src/core/n22_format.h:24`, `src/pack/n22_pack.cpp:320-325`)
  and `N22FileReader` has no ceiling, as claimed.

### B2. Whole-layer residency is *sufficient*, not *required* — **BLOCKING as stated**

**Claimed.** `LoadN22File` materialising a whole layer is correct by design because
split-plane expert dispatch needs CPU-side expert weights resident.

**What the code does.** `src/core/layer_runtime.cpp:186-277` reads the entire file into
`out.n22.blob`, keeps a `CpuMatrixView` for every non-I64 record (`:220-231`), and only
copies dense plus hot experts to VRAM (`:233-275`). The CPU expert path indexes
`cpu_views`, so the current implementation does need the bytes somewhere in host memory.

**But the resident set is not the working set.** From the map and code:

| Quantity | Q4 | Q3 |
|---|---:|---:|
| All 48 layer stores resident (host blob) | **72.05 GB** | **56.95 GB** |
| Per-token expert bytes actually read (10 × 48) | **1.327 GB** | **1.032 GB** |
| Ratio | ~54× | ~55× |
| Host RAM on SANDBOX | 64 GB | 64 GB |

The map's own `active_per_token_bytes` is `1.327 GB` (Q4) / `1.032 GB` (Q3). A per-token
pass touches 10 experts per layer, not 512. A bounded-memory design (one layer at a time,
plus a hot cache) is possible; `N22FileReader` already exists and `ReadRange` can fetch one
expert record. The statement "correct by design" is therefore a performance choice, not a
hard requirement.

**The concrete consequence.** `src/serve/graph_model.cpp:298-327` loops over all 48 layers
and stores every `PackedLayerPackage` (including its full `n22.blob`) in `pkgs_`. Q4 is
`72.05 GB` before Windows, globals, VRAM staging, and the PLE file handle; it cannot
initialise on a 64 GB host. Q3 is `56.95 GB` for layers plus `~1.38 GB` of globals (embed, lm_head, mixer) = **58.33 GB** host. With the preflight's ~7 GB Windows allowance that is ~65.3 GB, i.e. Q3 is **also at or over** 64 GB, just closer than Q4. The preflight's "Q3 + dense = 56.71 GB" uses a rounded quant table that does not add the globals blob; the record-level sum says the all-resident loader is not a guaranteed fit at either precision. The quantisation decision in Area E is therefore entangled with an all-layers-resident loader, and choosing Q3 does not cleanly solve it. `inferred` from code +
map arithmetic; not run, because it would OOM.

### B3. The completeness flag can be set on a partial store — **BLOCKING**

**Claimed.** `--allow-missing` clears `kN22FlagComplete`; a partial store cannot be loaded
as complete.

**What the code does.**

- `src/tools/pack_layer.cpp:117-152`: `needed` is built only from `shard_*.json` files that
  exist in `headers_dir`.
- `:157-172`: `missing` is computed only for `needed` shards that are absent on disk.
- `:243-245`: `final_complete = mark_complete && missing.empty() && expert range full`.
- There is no comparison against `map.json`, no expected record count, and no check that
  the union of packed record names equals the layer's tensor set.

If one header JSON is absent while its shard is present, that shard is never `needed`; the
store is written with fewer records and `--complete` sets `kN22FlagComplete`. The flag
guarantee is false. A subsequent `LoadN22File(..., require_complete=true)` accepts it; the
missing dense tensor will throw later in `MustFind`, but the flag did not prevent the load.
This is a direct refutation of "prove a partial store cannot be loaded as if complete."

The `--allow-missing` path itself behaves correctly when shards are absent: it sets
`mark_complete=false` (`:171`) and the flag stays clear. The hole is *missing headers*, not
missing shards.

### B4. Spec identity is written but not enforced — **SIGNIFICANT**

`src/core/layer_runtime.cpp:193-198` compares the store's `spec_sha256` to the current spec
and only prints `WARN`. It never refuses. Observed in E4:

```
[layer_load] WARN: D:/taylormade_m4/store/layer0_full.n22 spec_sha256 differs from current ModelSpec
```

The layer-0 store header hash is `b902f63f…53f1cd`, which matches the spec at commit
`baafa82` (M2 era), not the current `fecd2f05…dd0952`. The only content difference is the
added `eos_token_id`, so this specific mismatch is benign; a future shape or quant-policy
change would also be a warning, not an error. The test still reports `ok`.

### B5. Real-store correctness is not exercised — **SIGNIFICANT**

`src/serve/graph_model.cpp:242-404` (`InitFromStore`) is new. Its only test is
`src/bench/m4_fixes_test.cpp:204-320`: it builds a synthetic 2-layer store with the same
code, loads it, and checks `log1 == log2` and `max_abs > 1e-6`. That passes if layer 0 is
loaded twice, if the PLE gather returns zeros, or if the global mixer is replaced by branch
0 — any nonzero, deterministic output passes. The real L0/L1 stores are loaded only for a
VRAM-budget check (`:322-346`), never executed. There is no reference-logit comparison for
the real-store path.

### B6. The PLE table can be silently omitted — **BLOCKING**

`src/serve/graph_model.cpp:333`:

```
if (is_ple && !cfg.ple_path.empty()) { ... has_ple_ = true; }
```

There is no `else` and no error. `n22_serve --store-dir` alone sets `use_graph` and does not
require `--ple`; a user who forgets it gets a model that skips 102.47 GB (28.5%) of the
weights at layer 2, with no warning. The output is still plausible text because the rest
of the graph runs. This is a silent wrong-model path, worse than a hard failure.

### B7. PLE store geometry is not checked against the model — **SIGNIFICANT**

`src/serve/graph_model.cpp:359-361` sets `pc.ple_embed_dim = kp->cols` (2560),
`pc.rows_per_shard = ple_reader_.Header().rows`, `pc.num_shards = 1`. It never checks that
`ple_reader_.Header().dim == pc.ple_embed_dim / head_count()` (160) or that
`Header().dtype == kPleDtypeBf16`. `PleStoreReader::Open` accepts dtype 1
(`src/pack/ple_store.cpp:10-12,170`), and `PleRowBytes` returns `dim * 1` for that dtype;
`GraphModel::ForwardHidden` then treats the bytes as BF16. A wrong-but-valid store produces
wrong embeddings silently.

---

## 4. Area C — PLE row store and the 102.40 GB table

### C1. Ordering and row-count guards — **hold, with a caveat**

- `src/tools/pack_ple.cpp:236-242` enforces `all[i].index == i` after sorting.
- `:336-398` appends shard by shard, checks `t.index == next_index` before every tensor, and
  fails if indices do not ascend with file shards. A legal map where tensor 5 is in a later
  file shard than tensor 6 fails loudly. This is a real global-order guard.
- `:277-282` `--expect-rows` is checked before any write. It is reachable by the full build:
  `scripts/build_m4_store.py:310-320` passes `--expect-rows 320001536`.
- `320001536` is **not independently derived at runtime**; it is a hardcoded constant in
  the orchestrator (and `src/bench/ple_index_test.cpp:145` computes `128 * 2500012`). Its
  useful property is that it is independent of the packer's own selection, so a map that is
  contiguous but missing a tensor fails.

### C2. Real-byte verification — **holds for the six-tensor slice**

E16 independently reproduces `m4_14`:

```
store: dim 160 dtype 0 rows 15000072 data_offset 4096 (4.80 GB)
[0..5] ok  ...  rows 2500012  model-00005/00006...
6/6 tensors hash-identical to the checkpoint
PASS
```

This is full SHA-256 over every byte of six 800 MB tensors, from an independent Python
reader. The `b4cadc9` commit message ("15,000,072 rows ... 6/6 tensors hash-identical") is
therefore substantiated for the slice. The full 128-tensor / 102 GB build was not run.

### C3. `Gather` does not open/close per row — the prompt premise is stale

`src/pack/ple_store.cpp:199-207` calls `ReadRow` → `ReadRows`, which uses the persistent
`mutable std::FILE* f_` opened once in `Open`. There are 16 seek+read operations per token,
not 16 opens. `src/bench/m4_fixes_test.cpp:188-201` explicitly tests 50 repeated gathers on
one handle and passes.

**Cost is unmeasured.** No artifact times `Gather` or token decode. Each gather is 16
random 320-byte reads through stdio (default 4 KB buffer), i.e. up to 16 page-cache misses
on first touch. That is plausibly tens to hundreds of microseconds per token, but it is not
measured here and should not be asserted as negligible.

### C4. 64-bit seek boundary — **verified**

E7 (`--large`) writes 8,000,000 rows × 320 B = 2.56 GB and reads rows
`{0, 6710885, 6710886, 6710887, 7999999}`. Row 6,710,886 starts at byte
`2,147,483,520` and ends at `2,147,483,840`, so it straddles `2^31`; row 6,710,887 starts
above `INT32_MAX`. A 32-bit `fseek` would fail at or before these probes, and the file-size
probe in `Open` would also be wrong. The test passes 15/15, so the `_fseeki64` fix is real.
The test is opt-in, not part of the default 11/11 run.

### C5. Partial `.pler` is indistinguishable from an empty store — **SIGNIFICANT**

`PleStoreWriter::Open` writes `rows = 0` in the header (`src/pack/ple_store.cpp:51-67`) and
only `Close` rewrites it (`:82-104`). If the process dies mid-append, the file has a valid
magic, `rows = 0`, and a truncated payload. `PleStoreReader::Open` computes
`need = data_offset + 0` and accepts it (`:171-176`). Unlike `.n22`, there is no
`Complete` flag and no `Abort` that invalidates the header. The orchestrator does check the
process exit code (`build_m4_store.py:320`), so a partial file is rebuilt on the next run;
but the format itself cannot tell "empty" from "aborted".

### C6. Dtype/width guard is weaker than stated — **MINOR**

`pack_ple.cpp:243-256` accepts every tensor as BF16 or F32, but does not require all
selected tensors to have the same dtype. `store_dtype` is taken from `slice[0]` (`:319`);
if tensor 0 is BF16 and a later tensor is F32, the loop reads `row_bytes = dim * 2` from an
F32 tensor and appends half-rows as BF16. The real checkpoint is all BF16, so this is
latent, not observed.

---

## 5. Area D — streaming writer and reader

### D1. Abort, truncation, and crash-before-Close — **hold**

- `N22StreamWriter::Open` writes the header page plus a zeroed TOC reserve
  (`src/pack/n22_stream.cpp:45-52`). Until `Close`, `magic` is zero, so both
  `N22FileReader::Open` (`:144-147`) and `LoadN22File` (`src/pack/n22_pack.cpp:334-337`)
  reject the file.
- The destructor calls `Abort()` (`:18-24`), which closes without finalising. E4 confirms
  both an unclosed writer and an explicit `Abort()` produce a file rejected by both readers.
- If the process dies during `Close` after writing the header but before the TOC, the TOC
  region is still zeros; every entry has `file_offset = 0 < data_offset`, so the reader's
  `:167-170` check rejects it.

### D2. `LoadN22File` has an unchecked TOC copy — **BLOCKING**

`src/pack/n22_pack.cpp:343-345`:

```
out.entries.resize(out.header.num_records);
std::memcpy(out.entries.data(), out.blob.data() + out.header.toc_offset,
            static_cast<size_t>(out.header.toc_bytes));
```

There is no check that `toc_offset + toc_bytes <= sz`, and no check that
`toc_bytes == num_records * sizeof(N22RecordEntry)`. A truncated or corrupt file with a
valid magic can make this read outside `blob` and write outside `entries`. The
`N22FileReader` has a bounds check on the TOC (`src/pack/n22_stream.cpp:152`) but also does
not check the `toc_bytes`/`num_records` relationship before
`ReadExact(ifs, entries_.data(), header_.toc_bytes)` (`:155-161`), so a header with
`num_records = 1` and `toc_bytes = 1 MB` overflows a 156-byte vector.

The tests cover an unclosed writer, a partial flag, a garbage file, and a truncated PLE
payload, but not a truncated `.n22` with a valid header. This is a memory-safety defect in
the primary load path.

### D3. No writer lock; two writers can interleave — **SIGNIFICANT**

`N22StreamWriter::Open` uses `std::ios::trunc` (`:45`) with no lock or exclusive-create.
Two processes writing the same path each truncate and write at their own cursor. The last
`Close` wins the header/TOC. `LoadN22File` recomputes FNV for every record (`:350-351`), so
a payload/TOC mismatch is caught there; `N22FileReader::ReadRecord` (`:198-203`) does not
verify FNV, so inspection of the interleaved file returns wrong bytes silently. There is
no evidence of two writers in normal use, but the format has no defence.

### D4. FNV is not checked on every read — **SIGNIFICANT**

- `N22FileReader::ReadRecord`/`ReadRange` (`:181-203`) do not call `VerifyHash`.
- `VerifyHash` is called explicitly by the packers/tests (`pack_layer.cpp:262`,
  `pack_globals.cpp:242`, `pack_real.cpp:317`).
- `LoadN22File` **does** verify every record at load (`n22_pack.cpp:350-351`), so the
  whole-layer runtime path is protected; the streaming reader used for TOC peeks is not.

### D5. TOC overflow — **fails loudly, at the right count**

`sizeof(N22RecordEntry) = 156` bytes. `131,072 × 156 = 20,447,232` bytes (the "20.45 MB"
reserve). `Append` fails when `entries_.size() * 156 >= reserve` (`:70-73`) with
"TOC reserve exhausted; reopen with a larger reserve". With the default 131,072 slots the
first failure is record 131,073; with `pack_layer`'s 4,096-slot default it is record 4,097.
Both are loud and the packers abort. The 50-task whole-model layout is ~50 k records, below
131,072, so the default is adequate for a single file. `pack_layer`'s 4,096 is adequate for
a layer (~1,046 records). No bug here; note that the README's "default is 131,072" describes
`N22StreamWriter`, while `pack_layer` overrides it to 4,096.

---

## 6. Area E — quantisation and the accuracy bands

### 6.1 The measured numbers and the bands

All numbers below are from this machine, same shard 82, layer 3, `down_proj`, four experts
(stride 128), four trials, 7-point scale search unless stated. E17–E19.

| Quant | Weight rel_L2 | Out rel_L2 (Gaussian) | Out rel_L2 (heavy) | Cos | Band | Band / measured |
|---|---:|---:|---:|---:|---:|---:|
| Q8_G32 | **5.4167e-3** | 5.3973e-3 | 5.3879e-3 | 0.999985 | 0.02 | 3.69× |
| Q4_G32 | **8.8075e-2** | 8.7703e-2 | 8.8023e-2 | 0.996146 | 0.12 | 1.36× |
| Q3_G32 | **1.8151e-1** | 1.8070e-1 | 1.8016e-1 | 0.983537 | 0.25 | 1.38× |

The "worst tensor" in the committed `m4_9_probe_q4.json` is `8.778746e-2`; the Q3 pack's
own console reports `1.810e-1`. The bands are `src/tools/pack_real.cpp:359-378`.

### 6.2 Are the bands derived from measurement or chosen to fit? — **chosen to fit**

The code comment states the method outright (`pack_real.cpp:353-358`):

> "Bounds are per-quant sanity bands, not quality targets: each is set wide enough to
> accommodate what the quantiser actually achieves on real weights ..."

The arithmetic matches that description: Q4 is 1.36× its measured value, Q3 is 1.38×, and
Q8 is 3.69× (Q8 was never the problem). A bound derived from a quality target would not
move with the measured error; these do. The only principled entries are F32/I64 exact.

**The bands cannot even detect the regression they were tuned around.** With the scale
search disabled (`--probe-quant` plus the code path `opts3[0].enabled=false`):

| Quant | No search | Band | Passes? |
|---|---:|---:|---|
| Q4_G32 | 9.3016e-2 | 0.12 | **yes** |
| Q3_G32 | 2.0916e-1 | 0.25 | **yes** |

So a future change that removes the 7-point search entirely — losing 5.3% at Q4 and 13% at
Q3 — still passes every band. The bands are a gross-breakage tripwire (the zero-scale bug
produced `rel_L2 = 1.0`), not an accuracy gate.

The old single bound `rel_L2 < 0.10` would have passed Q4 (worst `9.600e-2` in
`m4_10_stream_pack.json` is below 0.10) and failed Q3 (`1.810e-1`). The band rewrite is
therefore specifically what lets Q3 through; it is not a general correction of a bad bound.

### 6.3 The heavy-tailed generator is still not adversarial

`src/tools/pack_real.cpp:115-121` draws independent Gaussian elements and multiplies each
by 8 with probability 1/64. For any fixed `W`, scaling i.i.d. elements by a random factor
preserves an approximately isotropic covariance; the expected relative output error remains
`||ΔW||_F / ||W||_F`. The measured numbers confirm this: Q4 heavy `8.8023e-2` vs weight
`8.8075e-2`; Q3 heavy `1.8016e-1` vs weight `1.8151e-1`. The heavy row cannot move by
construction.

The real risk is not isotropic magnitude; it is activation energy aligned with the
error-concentrated directions of `ΔW`. Review 1 measured that for Q4 on the same tensor:
along the top right singular vector of `ΔW`, `||ΔW v|| / ||W v|| = 0.12961`, +47.6% over
`0.08779`. The current generator does not test that, and no artifact here does. The
"corrected generator" fixed the fixed-index artefact but did not make the probe adversarial.

### 6.4 Is the Q4 margin defensible for 67.1% of the weights?

The honest arithmetic:

- Expert weights are 241.59 GB of the 351.35 GB language-model bytes (68.8%; 67.1% of the
  full 360 GB including vision/MTP). PLE is exact; dense Q8 is ~0.6%.
- Whole-model weight rel_L2 (Frobenius combination, `inferred`):
  **Q4 7.32%**, **Q3 15.01%**. Q3 roughly doubles the global weight error.
- Q4's 8.8% is at the edge of what a per-group 4-bit format can do; the README says so. The
  36% band headroom (or 25% against the worst tensor) is not the issue for Q4.
- The issue is that the same style of band gives Q3 38% headroom and calls it acceptable.

### 6.5 What 18.1% versus 8.8% plausibly does — and what is unmeasured

**Measured here or in committed artifacts:**

- Per-expert output error is 18.1% vs 8.8% for isotropic inputs; the identity is exact in
  expectation.
- A single top-10 expert difference in the Q8 reference coincides with a 10.9% layer-output
  rel_L2 on the sinusoid fixture (`m2_layer_verify.json`, `free_raw`), with cosine 0.994 and
  `PASS`. The model is sensitive to routing changes.
- The router itself is F32, so the *current* routing weights are exact. But the router input
  at layer L is the hidden state produced by layers 0..L-1, which is perturbed by quantised
  experts; routing can therefore drift with depth even with an exact router. This is not
  measured.

**Inferred (not measured):**

- If the ten expert errors were independent and equal-weight, the per-MoE error would be
  ~18%/√10 ≈ 5.7% (Q3) vs ~2.8% (Q4). If the selected experts are similar or their errors
  align, the per-layer error can approach 18%/8.8%. The truth is between, and it propagates
  through 48 residual/normalised layers in a way no artifact here measures.
- Along `ΔW`'s top singular direction, Q4 is already 12.96% (review 1). Q3 is likely ~26%;
  if real activations have energy there, the effective error is worse than the isotropic
  number. `hypothesis`.

**What is unmeasured (specific):**

1. Logit divergence / KL between Q3 and Q4 (or BF16) on real text.
2. Perplexity or any task accuracy, on any real prompt.
3. Router top-k stability across 48 layers under Q3 perturbations.
4. Activation-outlier sensitivity (channel-correlated, persistent), as opposed to i.i.d.
   heavy tails.
5. The interaction with the PLE injection and the global hyper-connection mixer.
6. Any generation-quality or tool-call test on the real model; `m3_10_graph.json` is a
   synthetic 2-layer random-weight canary.

There is **no artifact in `reports/` that measures downstream effect rather than weight or
operator error.** The closest are `m2_layer_verify.json` (one layer, five sinusoid steps,
`free_raw` 0.1137) and `m4_9_probe_q4.json` (operator error on synthetic inputs). Neither is
a model-quality measurement.

### 6.6 Decision

The pending choice is between a Q4 expert store of **67.95 GB** and a Q3 store of
**52.85 GB** (the 241.59 GB is the BF16 source both options read; it is not the output size).
Q4 all-layers-resident is 72.05 GB of layer blobs, or **73.43 GB** with globals, and cannot
fit 64 GB. Q3 is 56.95 GB of layers, or **58.33 GB** with globals; with ~7 GB for Windows
that is ~65.3 GB, so Q3 is also at/over the limit, just closer. The 15.1 GB saving does not
by itself make the current loader fit; a bounded loader is the robust fix.

**The bands are not trustworthy enough to build 241.59 GB of experts on.** They are
post-hoc sanity bands, they are not enforced by `n22_pack_layer` or `build_m4_store.py` at
all, and no downstream measurement exists. A Q3 build would be a capacity decision
dressed as an accuracy decision.

---

## 7. Area F — benchmarks and claimed numbers

### 7.1 Layer 0 and layer 1: the headline numbers reproduce — **positive**

E21/E22/E20 independently reproduce:

| Artifact | Claim | Independent value | Match |
|---|---|---|---|
| `m4_12_layer0_full.json` | 1046 records, 5,188.0 MB → 1,502.1 MB | 1046, 5,187,958,208 → 1,502,105,600 | exact |
| `m4_15_layer1_full.json` | 1055 records, 5,253.6 MB → 1,537.2 MB | 1055, 5,253,637,848 → 1,537,220,608 | exact |
| TOC name sets | marked complete | 1046/1046, 1055/1055 | exact |
| Two records | Q4 from source | rel_L2 0.0892 / 0.0928 | in family |

The `shards_needed` sets also match the map: layer 0 `[1,2,3]`, layer 1 `[3,4,5,37]`.
`m4_15` is correct; the README sentence "layer 1 needs 35 because the PLE table runs through
shards 5–37" is wrong for the store (the PLE rows are excluded; the store needs four
shards). The raw layer prefix spans 35 shards only if the 128 n-gram tensors are counted.

### 7.2 "Hashes verified" is container self-consistency, not source fidelity — **SIGNIFICANT ambiguity**

`src/tools/pack_layer.cpp:259-263` loops `reader.VerifyHash(e)`. `VerifyHash`
(`src/pack/n22_stream.cpp:205-223`) re-reads the stored bytes and compares them to
`e.fnv1a_64`, which the writer computed from the in-memory payload at Append
(`n22_stream.cpp:85`). It proves the file was not corrupted after writing; it does not
prove the payload was quantised from the source. The packer computes per-tensor `rel_L2`
in `PackShard` (`src/pack/shard_pack.cpp:113,153`) but `pack_layer` never checks it and the
report has no `rel_l2` field. The `m4_12`/`m4_15` `pass` therefore means "structurally
valid container with self-consistent hashes", not "correct weights". For layer 0/1 the
data is in fact correct (E20), but the tool does not establish it.

### 7.3 The layer-0 artifact is from an older spec and a larger TOC reserve — **SIGNIFICANT**

- `layer0_full.n22` header spec hash `b902f63f…` matches the spec at `baafa82`, not the
  current `fecd2f05…`. Layer 1's store matches the current spec.
- `1,522,556,928 − 1,502,105,600 = 20,451,328 = 4096 + 131,072 × 156`: layer 0 was built
  with the 131,072-slot reserve. Layer 1's delta is `643,072 = 4096 + 4,096 × 156`: current
  `pack_layer` default. The two headline builds are not from identical code/config.
- The spec difference is only `eos_token_id`, so the data is not wrong; the traceability
  claim is weaker than "same pipeline".

### 7.4 The QSA probe: counts are right, runtime is not a benchmark

`m4_11_qsa_index_probe.json` and E24 show the expected mask counts. The probe's expected
formula (`qsa_index_probe.cpp:158-161`) is the same formula the shader uses, so this is a
coverage check, not an independent oracle (A5). E24 passed, exit 0, in **11 m 38 s** wall (launched 17:13:54, final line 17:25:32);
the `4096` case alone is the majority.

**Complexity.** The probe runs `64 + 1024 + 2048 + 2052 + 4096 = 9,284` prefill steps plus a
2,052-step determinism replay, each a separate `SubmitAndWait`. `shaders/m2_qsa_attn.hlsl`
mode 1 (`:199-248`) is single-threaded (`tid == 0`) and does `block_topk × n_blk`
comparisons for the top-K, with `n_blk = seq/4` and `block_topk = min(512, n_blk)`.
Mode 2 (`:262-298`) does the QK dot and softmax single-threaded per head. Summed over the
sweep this is superlinear (roughly O(seq²) per case for attention and O(seq²·n_blk) for the
top-K). The 11 m 38 s is plausible; most of it is serialized submissions and single-lane
loops, not a hidden bug, but the probe is not evidence of a fast indexer.

### 7.5 README numbers that do not trace to a current artifact — **SIGNIFICANT**

| README claim | Status |
|---|---|
| `0.352 ms/layer`, `245.7 GB/s`, `2.020 ms/layer`, `10.3 tok/s`, `11.0 fused` (lines 47, 50) | Committed `reports/m2_layer_verify.json`: `0.3751 ms`, `230.68 GB/s`, `2.0071 ms`, `10.38 tok/s`, `11.07 fused`. The README dense number is 6.6%/6.1% faster than the artifact; the arm-3 numbers are close. My rerun: `0.374 ms`, `231.4 GB/s`, `2.172 ms`, `9.6/10.2` — an ~8% run-to-run spread, so the README is quoting a different run. |
| Q8 `5.41e-3` and Q3 `1.81e-1` probe rows (lines 787-789) | `m4_9_probe_q4.json` is Q4-only. My E18/E19 reproduce the values, but no committed JSON does. |
| Three-config scale-search table (lines 816-821) | `pack_real` writes only the 7-point config to JSON (`pack_real.cpp:473-476`); the no-search/25-point rows are console-only. My E17/E18 reproduce them, but no artifact. |
| "79.2 s" layer-0 build (prompt headline; not present in `README.md`) | No report has a duration field; `m4_12` has no timestamp or seconds. |
| "layer 1 needs 35" (line 691) | `m4_15` says `[3,4,5,37]`. |
| "`--delete-shards` ... appended and verified" (line 710) | Code deletes inside the append loop, before `Close`/hash verification (`pack_layer.cpp:227-231` vs `:251-263`). |
| "default TOC 131,072" (line 650) | `N22StreamWriter` default is 131,072; `pack_layer.cpp:74` overrides to 4,096. |
| "The runtime does not use this reader yet" (line 671) | `graph_model.cpp:308-309` now opens `N22FileReader` to peek the TOC. |
| `m3_10_graph.json` deterministic graph | The file is invalid UTF-8 at byte `0xC6` (E23); `json.load` fails. `m3_10_graph.cpp:105` writes raw token text unescaped. |

---

## 8. Area G — process and honesty

### G1. Tests that pass with the feature absent

- **`n22_m4_fixes_test`** — sections 2, 6 and 7 are conditional:
  - `:76-120`: if `layer1_full.n22` or shards 5/37 are absent, it prints `SKIP` and leaves
    `all_ok` true.
  - `:323-346`: if `layer0_full.n22`/`layer1_full.n22` are absent, the real VRAM check is
    skipped.
  - `:307-319`: the only `InitFromStore` correctness check is `log1 == log2` and
    `max_abs > 1e-6`; any nonzero deterministic output passes, including a wrong layer,
    zero PLE, or a missing mixer.
  Running on a machine without `D:\taylormade_m4` would still exit 0 with a green `PASS`.
- **`n22_qsa_index_probe`** — passes if the selector returns the first/worst 512 blocks; it
  checks counts and determinism only (A5).
- **`scripts/build_m4_store.py --self-test`** — exercises only `build_dependency_dag` and
  `simulate_dag` in Python. It would pass if all three packer executables were deleted; it
  does not invoke them.
- **`n22_m2_verify`** — K2 and I5 are not gates (A2); the free-run error is not a gate (A3).

### G2. `scripts/ple_map_guard_test.py` — 6 guards, not 7

The seven cases (`:54-80`):

1. **clean map reaches the shard check** — not a guard; it asserts the clean path gets to
   `shard(s) absent` and exits 1. E11 shows this.
2. wrong expected-row count — fails at `:277-282` with "expected".
3. index gap — fails at `:236-242` with "not contiguous".
4. width mismatch — fails at `:243-256` with "wide".
5. F16 — fails at `:250-254` with "unsupported".
6. non-prefix slice — fails at `:259-263` with "must start at 0".
7. out-of-range slice — fails at `:264-267` with "outside".

All six actual guards fail for their stated reason before any tensor bytes are read; the
clean case stops at the missing-shard check. The claim "7/7 guards" counts the control as a
guard. Functionally the guard set is sound; the number is inflated. The test also does not
cover duplicate indices, a 129th tensor, or a legal map with a non-ascending shard order
(the last is covered by the packer's `next_index`, not this script).

### G3. `--delete-shards` deletes before verification — **SIGNIFICANT**

`src/tools/pack_layer.cpp:227-231` removes each source shard immediately after its records
are appended, inside the pack loop. `Close` and the FNV verification happen later
(`:251-263`). If `Close` or the hash check fails, the source shards are already gone. The
README says the deletion happens "after ... verified" (line 710). The orchestrator defers
deletion to after `subprocess.run(check=True)` (`build_m4_store.py:337-344`), so the safe
path is the script; the CLI flag is the dangerous one.

### G4. A build can write thousands of records then discover a structural problem — **SIGNIFICANT**

- `pack_layer` has no expected record count and no comparison to `map.json`; it writes every
  present shard's records, closes, and only then verifies hashes. A missing header yields a
  complete-flagged partial store (B3) after ~1,000 records.
- `pack_ple` streams the whole 102 GB table before sampling 44 rows. Ordering, dtype, width,
  and `--expect-rows` are checked first (good), but a systematic byte-order or per-tensor
  offset error is found only after the write. It could hash the first chunk of each tensor
  against the source before appending the rest.
- `n22_pack_globals` aborts on failures and checks record count against `packed_names`, so
  it is the strongest of the three.

### G5. "Bit-identical logits" is a self-comparison — **SIGNIFICANT**

`m4_fixes_test.cpp:318-319` and `m3_10_graph.cpp` compare two runs of the same code. They
prove determinism (I7), not correctness. There is no reference logit, hidden state, or
token sequence for the real model. The `m3_10_graph.json` `generated_text` is untokenizable
noise from random weights; it cannot validate the mixer or layer order.

### G6. The final-norm removal — verified in inventory, not in math

**Claimed.** `1c23852` removed the `final_norm_` RMS pass after the hyper-connection mixer
because the checkpoint has no final-norm tensor.

**Observed / documented:**

- `reports/m4_2_model_map.json` top-level keys are
  `model.language_model.embed_tokens.weight`,
  `model.language_model.hyper_connection_mixer.hc_norm.weight`,
  `hyper_connection_mixer.input_mix_weight_down.weight`,
  `hyper_connection_mixer.input_mix_weight_up.weight`, and `lm_head.weight`.
  There is **no** `model.language_model.norm.weight` or other top-level final norm
  (the only other `pre_fc_norm_*` entries are under `mtp.`). This is `documented` by the
  header map and matches the code's globals list (`pack_globals.cpp:122-133`).
- `graph_model.cpp:533-570` now applies the grouped RMS per branch, low-rank `silu(x/hc)`,
  sigmoid gate, and mean over four branches, then goes straight to `lm_head`. No post-mixer
  RMS remains. The removal is consistent with the checkpoint inventory.
- **But the graph is not proven to match the reference model.** The upstream
  `modeling_qwen4_exp.py` is not in the repo; `m4_fixes_test` only checks nonzero and
  deterministic; `m3_10_graph` uses synthetic random weights. The mixer formula, the
  per-branch vs full-vector RMS choice, the `silu(x/hc)` scaling, and the mean are
  `unverified`. `graph_model.h:4` still says "final norm", a stale comment.

**Conclusion:** the deleted tensor does not exist, so deleting the pass is the right move;
"the graph now matches the reference model" is **not established** by any test here.

---

## 9. BLOCKING findings (ranked)

1. **BLOCKING — QSA KV/vis buffers overflow at 513 tokens.**  
   `src/core/layer_runtime.cpp:304-307` allocates by `max_seq` (default 512,
   `graph_model.h:40`, passed at `graph_model.cpp:382`); the only guard is the 4096 LDS cap
   at `layer_runtime.cpp:520-527`. `n22_serve.cpp` has no `--max-seq`. Any prompt longer than
   512 tokens writes past `k_cache`, `v_cache`, `idx_k_raw`, and `vis_mask` in the QSA
   shader (`m2_qsa_attn.hlsl:114,145,151,195,243,245`). The QSA probe initialises
   `max_seq=4096`, so it cannot catch this.

2. **BLOCKING — the real model can be served without PLE.**  
   `src/serve/graph_model.cpp:333` silently skips the PLE injection when `--ple` is absent;
   `n22_serve.cpp:213-227` does not require it. 102.47 GB of weights (28.5%) are omitted with
   no error.

3. **BLOCKING — the accuracy bands are not on the build path and are post-hoc.**  
   `src/tools/pack_real.cpp:353-378` is the only band check; `src/tools/pack_layer.cpp`
   (`PackShard` path, `src/pack/shard_pack.cpp:105-158`) computes `rel_L2` but never checks
   it; `scripts/build_m4_store.py:296-309` invokes the layer packer with no accuracy check.
   The 241.59 GB build is therefore ungated. The no-search quantiser (Q4 `9.3016e-2`, Q3
   `2.0916e-1`) passes every band, so the gate cannot detect the 5.3%/13% regression it was
   tuned around. No downstream artifact exists.

4. **BLOCKING — `ALL M2 GATES PASS` excludes K2 and I5 and ignores the free-run error.**  
   `src/bench/m2_layer_verify.cpp:573-575,973-974,1040-1044`. The committed report contains
   `free_raw = 0.1137` with `PASS`; K2 and VRAM are computed but not ANDed in.

5. **BLOCKING — I1 is a five-value blacklist and passes with no source tree.**  
   `src/bench/m2_layer_verify.cpp:420-444`; observed E3. `m2_qsa_attn.hlsl:203,213`
   (`bk_raw[128]`, `bk[128]`) and `m2_moe_router.hlsl:25` (`s_probs[1024]`) are hardcoded
   model-shaped limits with no host-side check.

6. **BLOCKING — the 48-layer loader cannot fit Q4 in 64 GB, and whole-layer residency is not required.**  
   `src/serve/graph_model.cpp:298-327` keeps every `PackedLayerPackage`; Q4 is 72.05 GB of
   layer blobs (73.43 GB with globals), Q3 56.95 GB (58.33 GB with globals), so both are at
   or over 64 GB once Windows is included (map + code arithmetic). The per-token working set
   is 1.327/1.032 GB, so a bounded loader is possible. The Q3 decision is compensating for
   this loader, but does not cleanly fix it either.

7. **BLOCKING — the completeness flag can be set on a partial store.**  
   `src/tools/pack_layer.cpp:117-152,243-245`: `needed` comes only from headers present; a
   missing header means the shard is never required, `missing` is empty, and `--complete`
   sets `kN22FlagComplete` on a store with fewer records. No map/record-count check exists.
   The spec hash is also warn-only (`src/core/layer_runtime.cpp:193-198`).

8. **BLOCKING — unchecked TOC copy in `LoadN22File`.**  
   `src/pack/n22_pack.cpp:343-345` copies `toc_bytes` from `blob + toc_offset` with no
   bounds or `toc_bytes == num_records × 156` check; `src/pack/n22_stream.cpp:155-161` has
   the same missing relationship check on the reader. A corrupt/truncated `.n22` with a
   valid header can read/write out of bounds.

---

## 10. SIGNIFICANT findings (not repeated above)

- **No writer lock** (`n22_stream.cpp:45`); last `Close` wins; `ReadRecord` does not verify
  FNV (`:198-203`).
- **`--delete-shards` before verify** (`pack_layer.cpp:227-231` vs `:251-263`); README line
  710 says after verification.
- **PLE loader does not validate store dim/dtype** (`graph_model.cpp:359-361` vs
  `ple_store.cpp:10-12,170`); 160/BF16 assumed, not checked.
- **Partial `.pler` looks valid** (`ple_store.cpp:51-67,171-176`); no `Complete`/`Abort`
  flag.
- **`n22_m4_fixes_test` skips whole sections when artifacts are absent** (`:76-120,323-346`)
  and its `InitFromStore` check is self-comparison (`:318-319`).
- **QSA probe checks counts, not selection** (`qsa_index_probe.cpp:158-178`).
- **Heavy-tail probe is non-adversarial** (`pack_real.cpp:115-121`); measured heavy equals
  weight to within 1% for Q4/Q3 (Q4 `8.802e-2` vs `8.808e-2`; Q3 `1.802e-1` vs `1.815e-1`).
- **Layer-0 store is from an older spec (`b902…`) and a 131,072-slot TOC**, layer 1 from
  the current spec and 4,096 slots; spec mismatch is warn-only.
- **README K2 numbers do not exactly match any committed artifact** (README `0.352/245.7`,
  current `m2_layer_verify.json` `0.3751/230.68`; my rerun `0.374/231.4`); the arm-3
  `2.020/10.3/11.0` is close to the committed `2.0071/10.38/11.07`, but the README does not
  identify which run it quotes.
- **`reports/m3_10_graph.json` is invalid UTF-8** (`0xC6`), so the canary artifact cannot be
  parsed.
- **`ple_map_guard_test` counts 6 guards + 1 clean control as "7/7 guards"**.

---

## 11. What I did not run / limits

- Did not download any shard, run `scripts/build_m4_store.py --run`, run the 131-shard
  build, or start a server.
- The full QSA probe (E24) was run alone, after all other GPU work had finished; no GPU job
  overlapped it. All CPU/disk tests above were run separately.
- Did not modify sources, build files, README, memory, or rules. The only repository write
  is this report.
- The 48-layer OOM is `inferred` arithmetic; it was not executed because it would fail by
  design. The 512-token QSA overflow is `inferred` from allocations and indices; it was not
  triggered (server start forbidden).

---

## 12. Positive results worth keeping

- Layer 0/1 record counts, source bytes, packed bytes, and complete name sets reproduce
  exactly from the map (E21/E22).
- Two layer-0 expert records independently dequantise from the checkpoint at the expected
  Q4 error (E20).
- `n22_st_test` is now genuinely byte-sliced: 59/59, 2/2 negatives (E5), and the fixture
  verifier reproduces 59/59 (E15).
- PLE slice: 6/6 full SHA-256 matches (E16); 64-bit seek boundary verified (E7); ordering
  and `--expect-rows` guards are real.
- PLE decode/prefill equivalence is exact (`0.000e+00`) with a real state-persistence
  sentinel (`1.579e-01`) (E9).
- `build_m4_store.py` DAG: layer-1 `[3,4,5,37]`, shard 37 consumers `{layer_1, layer_10,
  ple}`, 0 re-downloads, 0 leaks, peak 34 live (E12/E13).
- QSA LDS guard fires with a clear message and exit 3 (E14), even though it guards the
  wrong buffer bound for the server (finding 1).
- The Q4 numbers are honest about their margin (README 769-772) and the operator identity
  is correctly stated.

---

## 13. Recommendations (no changes made)

1. **Do not build the 241.59 GB expert pool at Q3 on the current evidence.** Either keep Q4
   and fix the loader (one layer resident + hot cache), or run a downstream Q3-vs-Q4
   comparison on real text (logit KL, perplexity, top-1 agreement) before committing.
2. **Fix the seq guard** to check `pos < max_seq_` as well as `kN22QsaMaxSeq`, and expose
   `--max-seq`; add a test that runs a 513-token prompt with the default config.
3. **Make PLE mandatory** when `ple_layer_ids` is non-empty, and validate
   `ple_reader_.Header().dim/dtype` against the model.
4. **Put the accuracy check on the build path** (`pack_layer`/`build_m4_store`) and use a
   fixed quality target, not a measured-value band. A no-search config must fail.
5. **Gate K2/I5/free-run error** in `all_suites`, or stop calling the result "all gates".
6. **Fail I1 closed** (require the directories to exist) and replace the token blacklist
   with a spec-vs-code shape check, including shader LDS capacities.
7. **Add TOC bounds checks** in `LoadN22File`/`N22FileReader` and a truncated-`.n22`
   negative test.
8. **Add an expected record-count/map check** to `pack_layer` before setting
   `kN22FlagComplete`, and do not delete sources before `Close`/verify.
9. **Add a real-store reference test** for `InitFromStore` (reference logits or hidden
   states), not just nonzero/deterministic.
10. **Fix the artifact hygiene**: escape `generated_text` in `m3_10_graph.cpp`, regenerate
    the stale README K2 numbers, and commit the Q3/Q8/three-config JSON.

---

*Report length: ~430 lines. Full detail; the chat reply is the compact summary.*
