# Stage profile at 823 tokens: the indexer runs on one thread (2026-11-28)

`observed`. Per-dispatch GPU timestamps inside `EmitDenseAndRouter`, using the
query heap that already existed but was never wired up. `TM_PROFILE_STAGES=1`
enables it; `GraphModel::stage_ms()` accumulates the marks.

## Measured

Same prompt and flags as `PREFILL_PROFILE_842_2026-11-28.md`
(`reports/prompt_842.txt`, 823 tokens, hot_n=40, ratio 4, budget 2048).

Dense total: 255,387.7 ms. Wall 316,386.5 ms (vs 309,602.5 without the marks, so
the queries cost ~2.2%).

| stage | total ms | per token | share of dense |
| --- | ---: | ---: | ---: |
| indexer | 112,401.3 | 136.6 | **44.0%** |
| qsa_attn | 76,436.7 | 92.9 | 29.9% |
| router | 23,032.6 | 28.0 | 9.0% |
| hc_pre + qkv gemv | 16,791.9 | 20.4 | 6.6% |
| o_proj | 9,796.3 | 11.9 | 3.8% |
| gdn_body | 2,960.5 | 3.6 | 1.2% |
| qsa_prep | 50.4 | 0.06 | 0.02% |
| unaccounted | 13,918.0 | 16.9 | 5.4% |

Unaccounted is hyper-buffer upload/copy between layer runners plus mark overhead.

## Why the indexer costs 137 ms/token

`observed` in `shaders/m2_qsa_attn.hlsl`, mode 1 (lines 192-252):

- The whole scoring loop is inside `if (tid == 0u)`. One lane of one workgroup
  does all of it; the dispatch is `Dispatch(1, 1, 1)`.
- For **every token** it recomputes, for **every compressed block**, the block
  mean, an RMS norm, and RoPE with `pow/cos/sin` per dimension:
  206 blocks x 128 dims x 3 transcendentals, serial, per token.
- Then top-k selection is another serial O(block_topk x n_blk) pass.

`inferred`: the transcendentals dominate. ~79k of them per token per layer, times
48 layers, explains the 137 ms far better than the dot products do.

Critically, block keys for positions before the current token do not change.
Recomputing them every token is pure waste.

## Two fixes, in order of payoff

1. **Cache the block keys.** Update only the block that just completed, then the
   indexer per token is dot products only. Removes the transcendentals entirely.
2. **Parallelise the scoring.** One thread becomes 256; blocks are independent
   until the top-k, which stays serial but is cheap.

Doing both should take the indexer from 137 ms/token toward single digits, which
is ~35% off total prefill on its own.

## Caveat

The selection loop preserves tie order by scanning blocks in index order. Any
parallel version must produce a bit-identical `VisMask` or `n22_pair_probe`'s
`PREFILL` parity gate will catch the difference. That gate is the acceptance
test, as usual.

~330 words | ~2 min read
