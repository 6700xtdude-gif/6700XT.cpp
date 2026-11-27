# Second Adversarial Review — Project Taylormade

**Copy everything below into a fresh reviewer session.** It assumes no memory of the first
review or the conversation that produced the code.

---

## Your job

You are reviewing a from-scratch C++20 LLM inference engine for a single AMD RX 6700 XT
(RDNA 2, `gfx1031`, Windows native, DirectX 12 compute). Be adversarial. The author has a
history of writing checks that pass without testing what they claim, so **treat every green
badge as unproven until you read the code behind it**.

**Repo:** `C:\Users\6700XT\.gemini\antigravity\scratch\Taylormade`
**Range under review:** `4a81556..b4cadc9` (43 files, +4089/−751)
**Also in scope:** `README.md`, `reports/`, `scripts/`, and the invariants `I1`–`I9` as they
exist now.

Deliver `reports/CODE_REVIEW_2_<date>.md`, one verdict per area (A–G), each finding with:

- the rule that was claimed,
- what the code actually does, with `file:line`,
- a severity: **BLOCKING** / **SIGNIFICANT** / **MINOR**,
- the command and exit code you used to establish it, or the exact reasoning if static.

Label every claim `observed` (you ran it), `documented` (upstream or spec), `inferred`
(derived), or `hypothesis` (untested).

---

## Context: what changed since review 1

Review 1 raised five findings. All five are claimed closed, plus QSA work that was not in
review 1's list. Judge the closures, not the claims:

| # | Review 1 finding | Claimed fix |
|---|---|---|
| 1 | `PleLayer::Forward` was stateless, so single-token decode dropped 3 of 4 dilated conv taps | 9-position `conv_state` threaded through calls, `ResetState()` clears it |
| 2 | PLE projected `hidden` instead of `ple_embed_dim`, with an out-of-bounds write | width fixed; test drives `ple_embed_dim != hidden` |
| 3 | Packer gate `rel_L2 < 0.10` failed its own Q3 cold-tail config | per-quant bands (F32 exact, Q8 < 0.02, Q4 < 0.12, Q3 < 0.25) |
| 4 | `n22_st_test` exempted all `.mlp.experts.` tensors, hiding 4,090 corrupted bytes in `down_proj.207` | byte-slice comparison, fixture repaired, `scripts/verify_tmfx_fixture.py` reproduces it |
| 5 | `pack_roles.cpp` diverged from `LayerRuntime::BuildAndUploadLayer` | roles now mirror the runtime exactly |

New work in this range: QSA LDS sizing + a seq-cap guard, sparse-indexer coverage above the
budget, a streaming `.n22` writer and file-backed reader, a multi-shard layer assembly
driver, and a PLE row store for the 102.40 GB n-gram table.

---

## Areas

### A. Green checks that may not test their statement

`CheckInvariantI1` now audits `src/io` and `src/tools` as well as `src/core`, `src/pack` and
`shaders/m2_*.hlsl`. Attack the extension:

- Is the token list still a hand-maintained literal set? Which real model constants are still
  absent from it (`640`, `512`, `320`, `128`, `2500012`, `320001536`, `rope_theta`,
  `partial_rotary_factor`)?
- Does it still pass when run from a directory where the source trees do not exist?
- Are `shaders/m3_*.hlsl` in scope now that LDS sizes are CMake defines?
- `src/core/qsa_limits.h` is claimed to be a *kernel capacity*, deliberately outside I1.
  Decide whether that reasoning holds or is a convenient exemption.

Also: every other gate in `n22_m2_verify`. Name any that can pass with the feature broken.

### B. Store layout — **amended after review 1**

Review 1 recorded the per-layer `.n22` stores as a defect: "the 178 GB figure is one file".
The author now claims that was wrong, and that:

1. Per-layer stores of 0.5–5 GB each are the **intended** layout; the 178 GB is the sum
   across 48 layers, not a single file.
2. `LoadN22File` materialising a whole layer is **correct by design**, because split-plane
   expert dispatch needs CPU-side expert weights resident.
3. The streaming `N22FileReader` is therefore the right tool for *inspection*, not for the
   expert path, and wiring it into the runtime is not required.
4. `LoadN22File` refuses anything over a 16 GB ceiling.

**Your task:** verify or refute each. Specifically:

- Read `src/core/layer_runtime.cpp` and `src/serve/` and decide whether whole-layer
  residency is genuinely required by the expert dispatch path, or whether the reader could
  be wired in with bounded memory. State the actual resident set for one token.
- Does a per-layer store exceed the 16 GB ceiling anywhere in the real model? Check against
  `reports/m4_2_model_map.json` rather than trusting the ceiling's existence.
- Is the completeness flag (`kN22FlagComplete`) actually consulted by anything that loads a
  store, or is it written and ignored?
- `n22_pack_layer --allow-missing` clears the flag. Prove a partial store cannot be loaded
  as if complete.

### C. PLE row store and the 102.40 GB table

New in this range: `src/pack/ple_store.{h,cpp}` and `src/tools/pack_ple.cpp`.

- The table is 128 tensors `...ngram_embedding.shard_0..127.weight`, `[2500012, 160]` BF16,
  across file shards 5–37. Tensor index is *not* file shard index. Does the driver's
  ordering guard actually enforce global row order, or can a legal map defeat it?
- `PleStoreReader::Gather` opens and closes the file per row — 16 opens per token. Is that
  acceptable at decode time, and what is the measured cost?
- The 64-bit seek fix (`_fseeki64`) is covered by `n22_ple_store_test --large`. Confirm the
  boundary rows genuinely straddle 2^31 and that the test would have failed before the fix.
- `--expect-rows` is claimed as the guard against a contiguous-but-short table. Is it
  actually reachable by the full build, and is 320001536 independently derived anywhere?

### D. Streaming writer and reader

`src/pack/n22_stream.{h,cpp}`: the writer reserves a fixed TOC region and back-fills it at
close; the reader reads header and TOC only.

- What happens if the file is truncated mid-append, or the process dies before `Close`?
- Can two writers to the same path interleave into a plausible-looking file?
- Is the FNV-1a record hash checked on every read, or only in tests?
- The 20.45 MB TOC reserve is fixed. At what record count does it overflow, and does that
  fail loudly?

### E. Quantisation and the accuracy bands

- The bands are asserted per quant. Are they derived from measurement or chosen to fit the
  observed numbers? Cite `reports/m4_9_probe_q4.json`.
- Q4_G32 measures `8.83e-2` against a `1.2e-1` bound. Is that margin defensible for a model
  whose experts are 67.1% of the weights?
- The heavy-tailed generator was corrected once already. Is the current one actually
  adversarial, or does it still put outliers where group-32 absorbs them?

### F. Benchmarks and claimed numbers

Every number in `README.md` must trace to a raw artifact in `reports/`. Flag any that do not.

The layer-0 result is the headline: 1046 records, 5188.0 MB → 1502.1 MB, 1046 hashes
verified, 79.2 s. Verify against `reports/m4_12_layer0_full.json` and the shard headers.

Check the QSA indexer claim in particular: `2052 → 2048 visible`, `4096 → 2048 visible`. The
probe takes 11.4 minutes. Is that runtime plausible for the work described, or is something
quadratic hiding in it?

### G. Process and honesty

- Find any place where a test, comment, or README sentence overstates what was measured.
  This review exists because that happened before.
- `scripts/ple_map_guard_test.py` claims 7/7 guards fire. Confirm each guard fails for the
  stated reason, not for an incidental one.
- Is there any path where the build writes thousands of records and only then discovers a
  structural problem it could have checked first?

---

## Hard limits

Read-only on artifacts. You may build and run tests. Do **not** download model shards, run
the 360 GB store build, start a server, or edit `README.md`, `MEMORY/`, or rule files.
If a change looks warranted, write it up and stop.

## What "good" looks like

Not a list of style nits. The useful output is: the specific check that does not test its
rule, the specific path that is untested, or the specific claim that is false — each with
enough evidence that the author cannot argue with the method, only the conclusion.
