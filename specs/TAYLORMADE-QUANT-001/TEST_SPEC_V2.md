---
spec_id: TAYLORMADE-QUANT-001
version: 2
created: 2026-11-27
author: 6700XT
repo_root: C:/Users/6700XT/.gemini/antigravity/scratch/Taylormade
question: On layers 0-16 of Qwen3.8-Flash-Next, which expert-quant pack (all Q4, D1 hot/cold split, all Q3) gives the best decode rate without breaking the pre-registered layer-output fidelity gate?
hypothesis: All Q3 is fastest and least faithful; the D1 split stays within 5 percent of Q3 decode while keeping layer output inside the pre-registered M2 gate; all Q4 is slowest and most faithful. Falsifiable; unmeasured.
engine: n22_serve
engine_exe: build/n22_serve.exe
engine_sha256: 0C456C91135019FF345FE18BF8CAB2B3C5FEFA7EE00D7974DD0DDE7920B8A3A1
build_string: HEAD 947457f011d783ffb89ba0eb0ab5a43eb4beb918 (incremental GraphModel prefix cache); exe built 2026-11-27 19:45:21
packer_exe: build/n22_pack_layer.exe
packer_sha256: 5E7CC9797751742F7A3F8C9B3EF7644A0327D8CB1DBFD1A6E15FF7A18C20B95C
model_spec_sha256: FECD2F05B8CAC3859E74726B64683CDE8029ADBA265557F7571B61B728DD0952
tensor_map_sha256: A41D54BDE7D16DE6333F33C3A04081A3382D59F45CF5C1CC993A9FC17CB323A9
max_layers: 17
model_1_label: Q4
model_1_path: D:/taylormade_m4/raw/model-00001-of-00131.safetensors
model_1_sha256: 3A092D3A9A542093A9C3524023F05F9E1289CCF23324735CE32AE70BF58700EC
store_1_dir: D:/taylormade_m4/store_q4
store_1_flags: --expert-quant hot
model_2_label: D1
model_2_path: D:/taylormade_m4/raw/model-00001-of-00131.safetensors
model_2_sha256: 3A092D3A9A542093A9C3524023F05F9E1289CCF23324735CE32AE70BF58700EC
store_2_dir: D:/taylormade_m4/store_d1
store_2_flags: --expert-quant hot --cold-after 386
model_3_label: Q3
model_3_path: D:/taylormade_m4/raw/model-00001-of-00131.safetensors
model_3_sha256: 3A092D3A9A542093A9C3524023F05F9E1289CCF23324735CE32AE70BF58700EC
store_3_dir: D:/taylormade_m4/store_q3
store_3_flags: --expert-quant cold
flags: ""
reps: 3
ubatch: [1]
depth: [256]
prompt_tokens: 256
max_tokens: 64
seed: 6700
metrics: [ttft_ms, decode_tok_s, dedicated_vram_mib, shared_vram_mib, layer_cos, layer_rel_l2]
preflight: [hashes_match, no_gpu_job, canary_b_done, all_17_layers_complete_and_map_certified, globals_present, same_shards_all_three, harness_committed_and_hashed, vram_baseline]
postflight: [all_exit_codes_recorded, serve_stopped, token_counts_from_api, raw_artifacts_self_contained, deltas_only_no_verdict]
router_exe: ""
router_host: 127.0.0.1
router_port: 8199
router_cwd: C:/Users/6700XT/.gemini/antigravity/scratch/Taylormade
vram_command: ""
output_dir: specs/TAYLORMADE-QUANT-001/raw
source_1_file: reports/m4_9_probe_q4.json
source_1_role: baseline
source_1_quant: Q4
source_2_file: reports/m2_layer_verify.json
source_2_role: baseline
---

# Question

Which of the three expert-quant packs is worth carrying into the full 48-layer build? This
is Phase 1: layers 0-16 only, because those are the shards currently on `D:`. The numbers
from this spec are **relative comparisons only**. They are not evidence for `D2 = 12.0
tok/s`, which is a 48-layer target. A full-model spec will qualify D2 after the remaining
59 shards (`layers 17-47`) are built.

# Changes from v1

- **Aborted v1 run (`specs/TAYLORMADE-QUANT-001/raw/serve_q4_20261127_194100.log`):**
  v1 omitted `--max-layers 17`, so `n22_serve.exe` exited `1` on `Q4` with
  `graph model init failed: layer 17.n22 not found in store_dir/stripe_dir`. Added
  `max_layers: 17` to frontmatter and `--max-layers 17` to the serve invocation.
- **Incremental KV/GDN/PLE prefix continuation (`947457f`):** v1's `GraphModel` reset state
  and re-prefilled the entire prefix on every generated token. v2 caches `cached_ids_` and
  `cached_ple_ctx_` to continue strict prefix extensions incrementally while remaining
  bit-identical to a fresh full prefill (`n22_m4_fixes_test.exe` 43/43 PASS across 10 tokens
  + PLE; `n22_graph_canary.exe` 16 tokens `BIT-IDENTICAL`).
- **Missing-CSV crash guard in `scripts/tm_quant_bench.py`:** `vram_summary()` now returns
  zero samples instead of raising `FileNotFoundError` when `n22_serve` fails `/health` before
  `VramSampler.start()`, ensuring `cell_*.json` is written on failure.
- **Updated `packer_sha256`:** pinned to the `--map`-capable `n22_pack_layer.exe` binary
  (`5E7CC979...`) used to certify all three 17-layer stores.

# Pre-registered accuracy gate

This gate is frozen before any measurement. It is deliberately **not** the per-quant band
in `src/tools/pack_real.cpp:359-378` (Q3 < 0.25, Q4 < 0.12). Those bands were written to
catch a broken quantiser and were widened after a Q3 failure; review 2 area E found them
post-hoc and they are barred from this comparison.

The gate comes from two sources that predate this spec:

1. `src/bench/m2_layer_verify.cpp:573-574`, committed 2026-11-27 in `baafa82`:
   - dequantised-weight equivalence `rel_L2 < 1e-4`
   - matched-router layer output `rel_L2 < 0.16` and `cosine > 0.988`
   - free-router layer output `cosine > 0.988`
2. `ENDO/REPORTS/DECISION_QUANT_QWEN38_2026-11-27.md` section 6.1, AG's falsifier signed
   2026-11-27: full-layer `cosine >= 0.98` and full-layer `rel_L2` no more than 2x the
   all-Q4 value.

A cell that fails either source is recorded as failing. No threshold may be widened after
results are seen; a change requires a new spec version and a new hash.

# Hypothesis

`hypothesis`, unmeasured: all Q3 has the smallest store and best RAM coverage, so it will
decode fastest, but its layer-output error will breach the pre-registered gate. The D1 split
will land within 5% of Q3's decode rate while passing that gate, and all Q4 will be the
slowest and most faithful. The falsifier that matters most is the MoE averaging question
left open in the dossier section 4: if 10 routed experts average Q3's error down rather
than sharing its bias, all Q3 may pass the gate and this hypothesis is wrong.

# Matrix

One lever only: expert quantisation. Everything else is held fixed.

- **Same weights.** All three cells are built from the same 131 shards and the same tensor
  map (hashes above). `build_m4_store.py --no-delete` keeps the shards between passes.
- **Same packer** (`n22_pack_layer.exe` hash above), same spec file, same layer range 0-16,
  same `--with-ple --with-globals`, no striping.
- **Three store dirs**, never three shard splits. PLE is shared/hardlinked across them:
  it is BF16 and quant-independent.

Exact store-build commands, in order:

```
uv run python scripts/build_m4_store.py --run --layers 0-16 --with-ple --with-globals --expert-quant hot --no-delete --store-dir D:\taylormade_m4\store_q4
uv run python scripts/build_m4_store.py --run --layers 0-16 --with-ple --with-globals --expert-quant hot --cold-after 386 --no-delete --store-dir D:\taylormade_m4\store_d1
uv run python scripts/build_m4_store.py --run --layers 0-16 --with-ple --with-globals --expert-quant cold --no-delete --store-dir D:\taylormade_m4\store_q3
```

`--cold-after 386` is `inferred`, not measured: 386/512 = 75.4% hot and 24.6% cold, chosen
to match the locked coverage arithmetic in `SPEC-002-taylormade.md:132` (75.3% hot / 24.7%
cold tail). It is an **index-based proxy** for the locked D1 policy, which is usage-based
(top ~18,500 experts). `n22_m36_routing.exe` must produce a per-expert routing histogram
before the D1 cell may be called D1 rather than "a mixed-quant proxy". If the histogram
shows hot experts are not concentrated at low indices, this is recorded as a limitation of
the cell, not silently corrected.

Serving and timing, one cell at a time, seed fixed at 6700 by `n22_serve.cpp:270`:

```
.\build\n22_serve.exe 8199 --graph --store-dir <store_N_dir> --spec specs\qwen38_flash_next.model_spec.json --ple D:\taylormade_m4\store\ple.pler --max-layers 17 --max-tokens 128 --max-seq 512
```

The measurement harness POSTs `{"messages":[...],"max_tokens":64,"temperature":0}` to
`POST /v1/chat/completions` with `stream=true`. Time-to-first-token is the first SSE data
chunk minus request start. Decode rate is `(chunks - 1) / (last_chunk - first_chunk)`.
Prompt length and completion length are read back from the API response; they are never
assumed from the request. Three repetitions per cell, fixed prompt text frozen in the
harness, fixed 256-token depth (depth sweep deferred to full-model spec).

**Runner limitation, stated plainly.** `bench-spec-runner/scripts/run_spec.py` builds
llama-bench-shaped commands (`-m`, `-ub`, `-r`). `n22_serve` does not accept those, so
`run_spec.py` is used with `--dry-run` only, to certify hashes and write the intent record.
Execution goes through the frozen harness described below. Do not run `run_spec.py` without
`--dry-run` against this spec; it would produce invalid commands.

# Measurement harness requirement

No tool in `build/` currently emits decode tok/s for a store-backed model, and no tool
compares full-layer Q3 vs Q4 output. Both must be written, committed, and hashed **before**
GPU work:

- `scripts/tm_quant_bench.py` - starts one `n22_serve` instance, waits on `GET /health`,
  times SSE chunks, samples VRAM at 1 Hz, kills the server, and writes one JSON artifact per
  cell containing spec hash, harness hash, engine hash, exact command, all flags, store-dir
  hash manifest, token counts from the API, every metric, wall time, and exit code.
- `scripts/tm_layer_accuracy.py` or an extension to `n22_m2_verify.cpp` - runs the real
  Qwen3.8 Layer 0 and Layer 3 fixtures at all three expert quants, seed 6700, and emits
  the four pre-registered gate numbers per cell against the raw BF16 reference.

Harness hashes go into `run.json`. A raw file without a harness hash is not evidence.
Every figure in the summary is parsed from these raw files; none is hand-typed. Failed or
aborted attempts stay on disk with `STATUS: ABORTED`.

# Preflight

- Verify engine, packer, model spec, tensor map and shard SHA-256 against the values above.
- Confirm canary case B has finished and no GPU job or `n22_serve` owns the GPU.
- Confirm all 17 layer files in each store dir carry `reserved0` bit 0 = 1 (`--complete`
  plus `--map` certification) and that `globals.n22` exists.
- Confirm the three store manifests reference the same shard set and map hash.
- Confirm both harnesses are committed and their hashes recorded.
- Record VRAM baseline, driver version and current clock state.

# Postflight

- Record every exit code. A non-zero exit is data, not a silent skip.
- Stop `n22_serve` on 8199 and confirm the port is clear.
- Record actual `prompt_tokens` and `completion_tokens` from the API response.
- Keep raw artifacts self-contained: spec hash, all hashes, exact command, every flag,
  exit code, metrics.
- Report deltas with variance side by side. Apply the pre-registered gate. Do not declare
  a winner; 6700XT judges.

# Decision log

Filled in after the run. Deviations, aborted attempts and their reasons are appended here
and never rewritten to hide a failed attempt.
