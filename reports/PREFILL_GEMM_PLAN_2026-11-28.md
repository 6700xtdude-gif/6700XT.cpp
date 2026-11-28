# Prefill GEMM: the plan, grounded in the measured split (2026-11-28)

`observed` phase split (3 real held-out prompts, 51 tokens, k40,
`reports/prefill_profile_2026-11-28.log`): dense 4,650 ms (54.7%), CPU expert
2,646 (31.1%), PLE 1,203 (14.1%), combine 8 (0.1%) — **167 ms per prefill token
(~6 tok/s)**.

## 1. Small-chunk batching has a low ceiling

If only dense batches (T tokens share one layer pass):
`per_token ≈ dense/T + expert + PLE`.

| chunk T | dense/token | expert | PLE | total | tok/s | speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 (today) | 91.2 | 51.9 | 23.6 | 166.7 | 6.0 | 1.00x |
| 3 | 30.4 | 51.9 | 23.6 | 105.9 | 9.4 | 1.57x |
| 8 | 11.4 | 51.9 | 23.6 | 86.9 | 11.5 | 1.92x |
| ∞ | 0 | 51.9 | 23.6 | 75.5 | 13.2 | 2.20x |

So **dense-only batching caps at ~2.2x**, i.e. ~13 tok/s. That is welcome but it
does not approach Strata's 586 tok/s.

## 2. Why large chunks change the expert term

The expert term is not fixed if experts batch across tokens. From our own routing
histogram, distinct experts per layer over 72 tokens ranged **138 to 465 of 512**
(layer prints in `reports/m4_routing_corpus_2026-11-28.log`). In a large chunk each
selected expert is reused by many tokens, so one weight fetch serves a GEMM over
all of them instead of one GEMV per token.

That is where the 100x lives: Strata's 586 tok/s at 11k tokens is a GPU GEMM path
with experts batched over a large chunk, on a model whose dense and expert weights
mostly sit in VRAM.

Measured on our routing logs (`reports/m4_chunk_reuse_2026-11-28.log`), picks per
distinct expert inside a chunk:

| chunk W | 1 | 8 | 16 | 32 | 64 | 128 | 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| picks/expert | 1.00 | 1.95 | 2.46 | 3.19 | 4.38 | 6.21 | 9.58 |

So a 64-token chunk gives ~4.4x weight reuse per expert and a 256-token chunk
~9.6x. Real but bounded: an expert GEMM over 4-10 rows is still small, which is
why the plan batches dense first (T-wide) and then experts, and why GDN/PLE
(sequential by nature) will set the floor.

Our engine cannot emulate that with the current single-token kernels. It needs a
chunked prefill scheduler plus batched kernels.

## 3. Phased plan

1. **Chunked prefill scheduler (correctness first).** Process prompt tokens in
   layer-aligned chunks (not the wavefront): all T tokens at layer `l`, then
   `l+1`. Use the existing per-token kernels; this establishes exact output
   parity and a baseline. Per-layer buffers must become T-wide.
2. **Dense GEMM (quantized).** One shader supporting Q4_G32 / Q8_G32 / Q3_G32 /
   F32 over `T × in × out`, reusing each weight row across T tokens. Targets q/k/v/o,
   shared-expert gate/up/down and the router. Expected: the dense term ÷ T.
3. **Grouped expert GEMM (GPU).** Bucket the chunk's routed picks per expert,
   run each expert once over its token list, write per-token partials. Requires a
   per-token routing table and scatter-add.
4. **Batched QSA attention** over the chunk (causal within the chunk), while
   **GDN stays sequential** (recurrent state is ordered) and **PLE conv stays
   sequential** (conv over positions). Those two set the floor.
5. Re-measure the split after each phase; stop when the next phase's share is too
   small to matter.

## 4. What we will not do

- No predictor-based expert prefetch yet (TOOLBOX card 1): its trigger is "expert
  share dominates after dense batching", which phase 2 will produce.
- No K=2 decode (measured 0.965x, closed).
- No Infinity Cache work (closed by Afterburner, no AMD pinning API).

## 5. First slice — done (2026-11-28)

`PrefillBatched` (chunks via `LogitsBurst`, no checkpoints) is bit-identical to
sequential prefill and **~2x faster** (4.2 → 8.5 tok/s on a 40-token prompt;
chunk 4 already saturates). Details in
`reports/PREFILL_BATCH_AND_SERVE_FIX_2026-11-28.md`. That completes phase 1: the
scheduler exists and the parity gate is in `n22_pair_probe` (`PREFILL chunk=...`).

Phase 2 starts with the T-wide dense path and the quantized GEMM. The parity gate
stays the acceptance test for every kernel swap.

`~420 words | ~2 min read`
