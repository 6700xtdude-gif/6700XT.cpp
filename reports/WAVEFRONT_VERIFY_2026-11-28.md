# Two-token wavefront verify (2026-11-28)

The unlock from the speculation series: verify a draft with a layer wavefront
instead of two sequential forwards. `observed` on SANDBOX; every number traces to
a committed log.

## 1. What was built

- `GraphModel::LogitsPair(prefix, t1, t2)`: token 1 runs layer `l` while token 2
  runs layer `l-1`, so token 2's GPU dense pass overlaps token 1's AVX2 expert
  batch. Token 2's input is staged from its own previous layer output; token 1's
  output is copied forward before token 2 reuses that runner.
- One CPU expert batch in flight at a time (the worker has a single batch slot),
  retired just before the next `BeginExpertPass`.
- `PairCheckpoint` + `RollbackPair()`: per-GDN-layer GPU-resident snapshots taken
  at the moment token 1 finishes each layer (before token 2 touches it), plus PLE
  conv state and the PLE n-gram context. Rejected draft = restore + truncate, no
  reprocessing of token 1.
- `n22_serve --speculate` now uses this path (stream and non-stream).

Implementation trap worth recording: the first rollback attempt failed with max
logit diff 1.57. The pair checkpoint stored the PLE conv state but **not
`cached_ple_ctx_`**, so the rejected token stayed in the n-gram window. After
storing the context, diff went to 0.

## 2. Correctness gates (`reports/pair_wavefront_2026-11-28.log`)

| Gate | Result |
| --- | --- |
| logits after t1 vs sequential | bit-identical |
| logits after t2 vs sequential | bit-identical |
| cached ids | identical |
| full state readback (146,374,692 B) | identical |
| rollback → next token logits | identical (max_abs_diff 0) |
| rollback via generic Snapshot/Rollback (cross-check) | identical (0) |

The full-state compare is only meaningful because both paths processed the same
tokens; untouched KV tails are not canonical, which is why the rollback gate uses
a next-token forward instead of a byte compare.

## 3. Cost of the wavefront

| run | sequential 2 tokens | wavefront 2 tokens | ratio |
| --- | ---: | ---: | ---: |
| 1 | 313.8 ms | 224.2 ms | 0.715 |
| 2 | 322.1 ms | 219.2 ms | 0.681 |

Per token: **1.40-1.47x** cheaper than two sequential forwards. VRAM: 9,704.3 →
**9,862.6 MiB** for the 33 checkpoint slots (+158 MiB).

## 4. Speculative A/B (`reports/mtp_wave_2026-11-28.log`)

`abw` mode: warm-up, then plain / wave / plain / wave, same prompt, 24 tokens.

| pass | ms/token |
| --- | ---: |
| plain.1 | 165.0 |
| wave.1 | 149.8 |
| plain.2 | 182.9 |
| wave.2 | 139.5 |

- Mean **plain 173.97 vs wave 144.63 ms/token → 1.203x**.
- Acceptance **84.62%** (11/13), generated text identical to plain.
- Caveat: the two plain passes differ by 11% (thermal/order noise even with
  alternation), so treat 1.20x as the honest center, not a precise figure.

## 5. Server verification

- `--speculate`, non-stream, 16 tokens: `mtp_drafts=11, mtp_accepted=4`, text
  byte-identical to the monitoring run, 5.1 s wall including prefill.
- `--speculate`, stream, 12 tokens: `9/3`, clean SSE, `[DONE]`.
- `observed` `reports/wave_serve_smoke_2026-11-28.log`,
  `reports/wave_serve_stream_2026-11-28.log`.

## 6. Why 1.20x and not 1.40x

The pair itself is 1.4x cheaper per token, but each iteration also pays the draft
(~25 ms) and a last-token rollback when the cap is reached. At α = 85% the
expected tokens per pair is 1.85; measured cost per pair is ~220 ms + 25 ms draft.
`inferred`: the remaining headroom is more drafts per verify (K=2), not a cheaper
pair.

## 7. State

- Wavefront verify is exact, 1.4x cheaper per token, and 1.20x end-to-end
  speculative on this prompt. MTP is no longer a net loss.
- Checkpoint cost is 158 MiB VRAM, inside the budget at k=40 (9.86 GB total).
- `--speculate` remains opt-in; `--mtp` alone still runs monitoring only.

`~450 words | ~2 min read`
