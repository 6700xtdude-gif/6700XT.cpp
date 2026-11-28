# MTP draft head: routing-ranked experts and where the 77 ms goes (2026-11-28)

`observed` on SANDBOX unless labelled. Follow-up to
`reports/M4_HOTSET_PROFILES_AND_K40_2026-11-28.md` §4, which proposed ranking the
MTP layer's own experts as the cheapest remaining lever. Result: **that lever is
closed — the draft is not expert-bound.** The profile below shows where the time
actually goes.

## 1. Observing the MTP layer

`GraphModel::SetMtpRoutingObserver` reports the draft layer's router readback with
layer index = `num_hidden_layers` (48), so it never collides with a main layer.
`n22_routing_hist` gains an MTP mode (`arg 11 = 1`) that runs a real draft after
every sampled token, which also primes the layer over the prompt.

Calibration: 48 session prompts, 48-token cap, 6 decode steps, 16,960 MTP picks
(`reports/m4_routing_mtp_2026-11-28.log`):

| MTP hot set | 3 | 10 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: |
| coverage | 13.6% | 25.2% | 30.7% | 40.5% |

Baseline lowest-id-3 covers 0.21%; 465 of 512 experts were used. The draft layer is
about as broad as a main layer, as expected from the same router shape.

## 2. Ranked MTP experts: no measurable effect

`n22_mtp_probe` now takes `mtp_hot_n` and uses the hot file's layer-48 line when
present. Four configs, same prompt, 24 tokens, `abx` mode:

| MTP hot set | VRAM MiB | draft ms (spec.1 / spec.2, 13 drafts) | speedup |
| --- | ---: | --- | ---: |
| 3, lowest ids (old) | 9,704 | 1,026.8 / 990.3 | 0.783x |
| 3, ranked | – | 1,029.6 / 989.0 | 0.787x |
| 32, ranked | 9,777 | 1,023.5 / 994.6 | 0.785x |
| 40, ranked | – | 1,020.8 / 983.2 | 0.787x |

- VRAM rises 9,704 → 9,777 MiB (+72.5 MiB), which proves the ranked list was
  actually loaded. The timing does not move.
- Draft cost is ~76-79 ms per call in every config; acceptance stays 84.6% and
  outputs stay token-identical.
- Plain decode is ~157-168 ms/token, so speculation remains 0.76-0.79x.

`observed` `reports/mtp_draft_hotset_2026-11-28.log`,
`reports/mtp_abx_*.json`.

## 3. Where the draft time goes

`GraphModel::MtpProfile` (additive instrumentation) times each stage. Over 26
drafts / 54 MTP layer steps from two spec passes:

| stage | total ms | per draft ms | share |
| --- | ---: | ---: | ---: |
| fusion (embedding + hidden projections, per-branch sum) | 1,242.0 | 47.8 | **62%** |
| mtp.layers.0 (dense, router, experts, combine) | 423.6 | 16.3 | 21% |
| shared lm_head GEMV + logits readback | 221.9 | 8.5 | 11% |
| final mixer | 121.1 | 4.7 | 6% |
| **total** | **2,008.6** | **~77** | 100% |

`observed` `reports/mtp_draft_hotset_2026-11-28.log` (profile line).

`inferred`: the fusion is 32.7M multiply-adds (fc_embedding 2560×2560 plus four
per-branch fc_hidden 2560×2560) entirely in scalar C++ loops, which is why it costs
~48 ms. The experts cost 16 ms because there are only ten of them; moving them to
VRAM cannot matter, which is exactly what the four-config table shows.

## 4. AVX2 fusion (implemented, measured)

Approved as groundwork: the fusion and MTP mixer now use AVX2 FMA. The hidden
projection reads each `fc_hidden` row once and feeds all four branches from that
load; the scalar loops remain as the fallback for non-AVX2 builds and `hc != 4`.
Nothing outside the draft head changed (main-model math untouched).

`n22_mtp_probe abx`, k=40, MTP hot 3, same prompt:

| stage | before ms (26 drafts) | after ms (26 drafts) | speedup |
| --- | ---: | ---: | ---: |
| fusion | 1,242.0 | 115.7 | 10.7x |
| final mixer | 121.1 | 25.2 | 4.8x |
| mtp.layers.0 | 423.6 | 746.7 | (variance, see note) |
| lm_head + readback | 221.9 | 160.7 | 1.4x |
| **draft per call, steady state** | **76.2** | **25.1** | **3.0x** |

- Steady state is the second spec pass (no prefix priming): 990.3 ms / 13 drafts
  before, 326.5 ms / 13 after.
- Speculative speedup: **0.758x → 0.874x** (mean of both passes; the first pass
  carries 457 ms of one-time priming). Excluding priming the overhead is
  +9% per token, i.e. ~0.92x.
- Acceptance stays 84.6% (11/13), generated text identical, and the server
  reports the same 15 drafts / 8 accepts on its smoke prompt. FMA changes draft
  logits at the last bit; it did not move a decision on these samples.
- `mtp.layers.0` shows 423.6 → 746.7 ms, which is run-to-run variance in the
  expert wait (different page-cache state), not a regression from this change:
  the steady-state draft total fell by 3x, which it could not do if the layer
  had really doubled.
- `observed` `reports/mtp_avx2_fusion_2026-11-28.log`,
  `reports/mtp_abx_avx2.json`, `reports/mtp_avx2_serve_smoke_2026-11-28.log`.

Remaining draft budget per call (~25 ms): layer ~14 ms, lm_head ~6 ms, fusion
~4.5 ms, mixer ~1 ms. Speculation is still a net loss, but the draft tax is now
small enough that a batched verify would flip it with far less headroom.

## 5. Conclusion and next lever

- Ranking MTP experts: **closed** as a lever. Keep the MTP layer at the default 3;
  the extra 72 MiB buys nothing.
- AVX2 fusion: **done**. Fusion 10.7x, mixer 4.8x, steady-state draft 76.2 →
  25.1 ms (3.0x), speculation 0.758x → 0.874x. Measured, not projected.
- The draft is no longer the dominant term. Remaining per call: layer ~14 ms,
  lm_head ~6 ms, fusion ~4.5 ms, mixer ~1 ms. Cutting those further has less
  headroom than the fusion did.
- Sequential verify still loses (~0.87x overall, ~0.92x steady state). That is
  expected: one forward per token is structural. The groundwork is banked; the
  unlock remains a batched/wavefront verify. Residency stays the real win at
  1.67x.

## 6. Artifact note

`n22_routing_hist` and `n22_mtp_probe` were writing Windows paths and prompt text
into JSON without escaping, so those files are readable but not strict JSON. The
writers are fixed; the MTP histogram was regenerated with the fixed build. Earlier
histogram JSONs keep their original (invalid-but-legible) form and are not
re-interpreted; every number quoted in the reports also appears in the matching
`.log` file.

`~650 words | ~3 min read`
