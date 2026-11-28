# Prefill phase profile at 823 tokens: dense scales, experts do not (2026-11-28)

`observed`. The 51-token profile in `PREFILL_GEMM_PLAN_2026-11-28.md` said dense
was 54.7% and experts 31.1%. At pi's real prompt size the split is completely
different, and only one term grows.

## Method

`n22_hot_bench` gained two arguments this session: `chunk` (0 = single-token
`Logits()`, 4 = `PrefillBatched` as `n22_serve` runs it) and `max_seq` (the
default 512 aborted on a pi-sized prompt). Phase counters live in
`GraphModel::ForwardHidden`, so the split only exists for `chunk=0`; the batched
run reports wall time only.

- Prompt: `reports/prompt_842.txt`, the same 3,650-character filler the TTFT
  probe used -> 823 tokens (raw text; `n22_serve` reports 842 with the chat
  template).
- `hot_n=40`, hot set `reports/m4_routing_corpus_k48_2026-11-28_hot48.txt`,
  `max_seq 2048`, `steps=1`, `passes=1`.
- Raw: `reports/prefill_profile_842_seq_2026-11-28.log` (chunk 0),
  `reports/prefill_profile_842_2026-11-28.log` (chunk 4).

## Measured

| phase | 51 tokens (old) | 823 tokens (new) | change |
| --- | ---: | ---: | --- |
| dense (incl. QSA attention) | 91.2 ms | 302.4 ms | **+232%** |
| expert | 51.9 ms | 49.8 ms | flat |
| PLE | 23.6 ms | 23.4 ms | flat |
| combine | 0.1 ms | 0.2 ms | flat |
| **total per token** | 166.7 ms | 376.2 ms | +126% |
| throughput | 6.0 tok/s | 2.66 tok/s | |

Share at 823 tokens: dense **80.4%**, expert **13.2%**, PLE **6.2%**, combine 0.05%.

Wall clock cross-check, same process, same prompt:

| path | wall | ms/token | tok/s |
| --- | ---: | ---: | ---: |
| chunk 0 (single-token) | 309,602 ms | 376.2 | 2.66 |
| chunk 4 (`n22_serve` path) | 271,732 ms | 330.2 | 3.03 |

That 1.14x matches the serve-side measurement (2.36 cold / 3.03 warm tok/s), so
two independent binaries agree.

## What it means

`observed`: expert and PLE are flat across a 16x change in prompt length. Neither
is implicated in the TTFT wall.

`observed`: `dense_ms` wraps `EmitDenseAndRouter(pos)` plus the submit-and-wait,
and it grows ~3.3x from 51 to 823 tokens.

`inferred`: the growth inside `dense` is attention, not weight reads. Attention
work per token is linear in `pos`; dense projection weights are read once per
token regardless of `pos`. A two-point fit gives roughly
`dense ~ 77 ms + 0.274 ms x pos`, i.e. ~638 ms/token at 2048 and ~2.3 s/token at
8k. Two points do not prove linearity, but they do rule out "constant overhead".

`observed`: `indexer_budget` is 2048 in `specs/qwen38_flash_next.model_spec.json`.
Below 2048 positions the QSA indexer selects every block, so prefill is doing
full causal attention, not sparse attention.

`inferred`: this makes the current plan's ordering wrong for pi-sized prompts.
Phase 2 (dense GEMM) can only amortise the batchable part of dense, which the fit
puts at ~77-91 ms of a 302 ms bucket. Expert GEMM targets 13%. The 80% term is
per-position attention, and chunk-4 batching cannot touch it: each of the 4
tokens still reads every cached position.

## Budget diagnostic: attention is real, but it is not the 80%

`observed`. Same prompt, same binary, one field changed at a time
(raw logs: `reports/prefill_profile_842_budget64_2026-11-28.log`,
`reports/prefill_profile_842_cr16_2026-11-28.log`).

| config | wall | dense/token | expert | PLE | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| ratio 4, budget 2048 (default) | 309,602 ms | 302.4 ms | 40,972 ms | 19,254 ms | 2.66 |
| ratio 4, budget 64 | 241,812 ms | 218.7 ms | 42,074 ms | 19,262 ms | 3.40 |
| ratio 16, budget 2048 | 257,092 ms | 238.9 ms | 40,723 ms | 19,267 ms | 3.20 |

Both dials move the needle by roughly the same amount:

- Block **attention** (budget 64 vs 2048): -83.7 ms/token, -22% of total.
- Block **scoring** (compress ratio 16 vs 4, ~4x fewer blocks): -63.5 ms/token,
  -21% of total.

Expert cost rose 2.7% under budget 64 and fell 0.6% under ratio 16. `inferred`:
not noise - routing is computed from the layer input, which changes when fewer
blocks are attended, so different experts are picked. Attention settings and
expert cost are not independent.

Caveats: changing the spec changes `spec_sha256`, so all 49 layer files warn on
load. The weights do not depend on these fields; both are timing probes, not
valid model configurations, and ratio 16 / budget 64 would both hurt quality.

## Decomposition of the growth

Dense at 823 tokens is 302.4 ms/token against 91.2 at 51 tokens, so **211.2
ms/token of growth**. Attributing the two dials (`inferred`; measured separately,
not proven additive):

| component | ms/token | share of growth |
| --- | ---: | ---: |
| block scoring (indexer) | ~63.5 | 30% |
| block attention | ~83.7 | 40% |
| unattributed | ~64.0 | 30% |

So QSA accounts for roughly 70% of the context-scaling cost and the expert/PLE
terms account for none of it. The remaining 30% cannot be separated with
whole-layer timers; it needs per-dispatch GPU timestamps inside
`EmitDenseAndRouter`.

## Next measurement, not next rewrite

Both knobs are timing probes, not fixes - you cannot ship budget 64 or ratio 16.
The next instrument is per-pass GPU timestamps (or splitting the dense dispatch
into separately timed sub-passes) to place the last 64 ms/token before any kernel
is rewritten.

~640 words | ~3 min read
