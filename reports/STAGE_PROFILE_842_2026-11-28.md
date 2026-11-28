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

## Fix applied: parallel block scoring (same session)

`observed`. The scoring loop moved out of `if (tid == 0u)` onto all 256 threads,
one block per thread, with the per-block arithmetic unchanged (same order, same
operations), so each score is bit-identical. Top-k selection stays serial on
thread 0 because it is cheap and its tie order must be preserved.

| metric | before | after | change |
| --- | ---: | ---: | ---: |
| indexer | 112,401.3 ms | 10,154.8 ms | **-91.0%** |
| dense | 255,387.7 ms | 146,282.6 ms | -42.7% |
| wall (823 tokens) | 316,386.5 ms | 206,956.2 ms | -34.6% |
| ms/token | 384.4 | 251.5 | -34.6% |
| prefill rate | 2.60 tok/s | **3.98 tok/s** | +53% |
| expert / PLE | 41,299 / 19,238 ms | 40,966 / 19,249 ms | flat |

Parity: `n22_hot_bench` with `steps=2` on the old and new shader produced the
same generated ids `[271, 248068]` (`reports/stage_profile_par_old_2026-11-28.json`
vs `_new_`). The gate covers prefill plus two decode steps; a longer generation
comparison is still worth running before this ships in `n22_serve`.

Reported earlier in this session: caching block keys would remove the remaining
recompute, but once scoring is parallel the per-token block pass costs ~12 ms
total, so caching would save a few ms and require a ninth UAV binding and root
signature change. Not worth it yet.

## New ranking after the fix (per token, 823 tokens)

| stage | ms/token | share |
| --- | ---: | ---: |
| qsa_attn | 92.0 | 36.6% |
| expert (CPU) | 49.8 | 19.8% |
| router | 27.8 | 11.1% |
| PLE | 23.4 | 9.3% |
| hc_pre + qkv | 17.6 | 7.0% |
| indexer | 12.3 | 4.9% |
| o_proj | 7.9 | 3.1% |
| gdn_body | 3.5 | 1.4% |

Attention is now the single largest term, and the router is the third largest -
also a `Dispatch(1,1,1)` workgroup, so the same class of fix applies.

## Router split: the dispatch really is slow, and it is not load latency

`observed`. Two extra marks split the old "router" interval:

| mark | total ms | per token |
| --- | ---: | ---: |
| router (combine + hc_pre + gate gemv) | 6,765.0 | 8.2 |
| moe_router (top-k dispatch) | 17,135.3 | 20.8 |
| moe_copy (6 transitions + 3 copies) | 107.5 | 0.13 |

So the dispatch is 20.8 ms/token (8.3% of prefill), and the readback staging is
noise. `m2_moe_router.hlsl` mode 0 is entirely inside `if (gtid.x == 0u)`.

`hypothesis tested and rejected`: that the cost was 512 serial global loads.
Staging the logits into groupshared in parallel while keeping the serial math in
the original order changed the dispatch from 16.2 s to 17.2 s - no gain. The
change was reverted; it added code for nothing.

`inferred`: at 433 us per layer for 512 logits, the cost is not arithmetic
(~20k cycles) and not bandwidth (~2 KB). A standalone microbench of the router
dispatch is the next step if this term ever matters more than attention.

~880 words | ~3 min read
