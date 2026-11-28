# Freeze addendum — TAYLORMADE-QUANT-001

Added 2026-11-27 after the spec was frozen. Does not modify `TEST_SPEC.md`; the frozen
spec hash stays `37E69B3A7C033C4FFC41C122990EEF07D7F02A98BE8B40EE6737A1443E91582E`.

## Correction to `build_string`

At freeze time the four QSA `max-seq` fixes were still uncommitted. Review 2 case B then
returned `exit=0`, 513 tokens, `deterministic: BIT-IDENTICAL` (raw artifact
`reports/m4_18_seq1024.json`), so those fixes were committed immediately afterwards as
`730f126`. The frozen frontmatter line reading "plus 4 uncommitted QSA max-seq files" is
therefore stale as git provenance.

The **engine identity is unchanged**: `n22_serve.exe` was not rebuilt by that commit and its
SHA-256 is still `3D95FB226FCE6673336A532C998CE6E5CCB23320697E3BEB107D227F7211AA74`,
the value the dry-run verified. No measurement in this spec depends on the git state of
the source tree; it depends on that binary hash. Version 2 will re-freeze against a clean
tree and a freshly rebuilt binary.

## Canary closure of review 2 finding #1

- Case A, 513 tokens at default `--max-seq 512`: `FATAL: QSA at position 512 exceeds the
  KV cache capacity (512)`, `exit=3`.
- Case B, 513 tokens at `--max-seq 1024`: `791199.4 ms for 513 tokens`,
  `deterministic: BIT-IDENTICAL`, `exit=0`, wall 1581.4 s.

Finding #1 is closed. Findings #3, #4 and #5 remain open.

## Measurement harnesses (2026-11-27)

- `scripts/tm_quant_bench.py`, sha256
  `2E5DE9B084613021F3497F174FDCB3C242A8E59A2BFFA79DA97DB35D2E0D9BCB` - starts one
  `n22_serve` per cell, waits on `/health`, times SSE chunks, samples VRAM at 1 Hz,
  reads token counts back from the API with one non-stream call, kills the server, and
  writes a self-contained JSON artifact. Refuses to run if the spec hash, engine hash,
  `globals.n22`, or layer completion bits disagree. Smoke-tested against a mock SSE
  server (8 events, 0.143 s span); not yet run against a real store because
  `globals.n22` did not exist at freeze time.
- `scripts/tm_accuracy_report.py`, sha256
  `DE169B8CD2847E28AA894337C5AFB9D7CDDE1CA7367BE698D2F39A9C8FCD2A84` - derives
  `accuracy_summary.md` from a raw m2 JSON artifact. No hand-typed numbers.
- `n22_m2_verify.exe` extended with four real-layer suites (AllQ4 and AllQ3 on Layer 0
  and Layer 3) via a local `ModelSpec` copy in `run_suite`; the core packer and its other
  callers are untouched. Raw artifact `reports/m2_quant_gates_20261127.json`, sha256
  `C9AF68491C16A6ECC3313ABDCCE351FA5ECDA0D9FEE009FBA488CCFE5819F00F`, `exit=0`.
  `all_m2_gates_pass` is still `true`; the new gates live in a separate object and did
  **not** fix review 2 finding #4.

## First accuracy result (`observed`, 2026-11-27)

All six cells pass the committed M2 gate. The AG falsifier fails for **all-Q3 on L3_QSA**:
free rel_L2 `0.06356` against `2 x Q4 = 0.06181`, a 2.06x ratio. Q3's cosine is fine
(`0.99801`); the ratio is what breaks it. D1 passes both gates on both layers. Full table:
`specs/TAYLORMADE-QUANT-001/accuracy_summary.md`.

Caveat: the D1 accuracy cell is the committed 80/20 mixed suite, not the 75.4/24.6
`--cold-after 386` store; the fixtures hold only 66 and 41 experts and run five seed-6700
steps. This is layer-level evidence, not a full 48-layer token test.

## Packer rebuild (2026-11-27, before any store build)

`observed`: the first attempts to build `store_d1` and `store_q3` failed at layer 0 with
`[layer] FAIL: unknown argument --map`, `exit=1`. Cause: the main orchestrator started at
17:31, before `f96c861` (17:39) added `--map` to the orchestrator and the packer, so the
main store's 17 layers were built by an older script and an older binary without map
certification. `build/n22_pack_layer.exe` had last been linked at 16:55 and an ASCII byte
scan confirmed it did not contain the string `--map`.

Fix: rebuilt `n22_pack_layer.exe` from clean current source (`ninja -C build
n22_pack_layer`, exit 0). The new binary contains both `--map` and the
`header cache and map disagree` diagnostic; its SHA-256 is
`5E7CC9797751742F7A3F8C9B3EF7644A0327D8CB1DBFD1A6E15FF7A18C20B95C`.

The frozen frontmatter's `packer_sha256` (`1B90486D...`) is therefore stale as packer
identity. Engine identity is unchanged: `n22_serve.exe` is still
`3D95FB22...`. All three stores are being rebuilt from scratch with the new packer so
each cell is `--complete --map` certified. No measurement depends on the stale hash.

## Aborted v1 timing run & clean hand-off to `TEST_SPEC_V2.md` (2026-11-27)

- **Aborted v1 attempt (`specs/TAYLORMADE-QUANT-001/raw/serve_q4_20261127_194100.log`):**
  All three 17-layer stores (`store_q4`, `store_d1`, `store_q3`) completed and certified
  `17/17` (`globals.n22` present). Running `scripts/tm_quant_bench.py` against frozen
  `TEST_SPEC.md` (v1) exited `1` on cell `Q4` because `n22_serve.exe` defaulted to 48
  layers (`graph model init failed: layer 17.n22 not found in store_dir/stripe_dir`) when
  `--max-layers 17` was omitted, and `vram_summary()` raised `FileNotFoundError` on the
  uncreated VRAM CSV before writing `cell_q4_*.json`. Both v1 `TEST_SPEC.md` and the
  aborted log remain untouched on disk.
- **Hand-off to `TEST_SPEC_V2.md`:**
  - `specs/TAYLORMADE-QUANT-001/TEST_SPEC_V2.md` (`version: 2`, `max_layers: 17`),
    SHA-256 `0C6093131A24F2E6D5827FEAC41F904E0FF3A4B6425AC13B3BDF5284153C6D64`
  - `build/n22_serve.exe` (commit `947457f`, incremental KV/GDN/PLE prefix continuation,
    verified bit-identical across 10 tokens + PLE in `n22_m4_fixes_test.exe` 43/43 PASS),
    SHA-256 `0C456C91135019FF345FE18BF8CAB2B3C5FEFA7EE00D7974DD0DDE7920B8A3A1`
  - `scripts/tm_quant_bench.py` (supports v1/v2 spec hashes, `--max-layers`, and missing-CSV
    crash guard), SHA-256 `48B17756E8C7366707DA9230FE78F26CF1637E63D2A20DA7B431780575716D12`
