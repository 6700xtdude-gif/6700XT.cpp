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

## 4. Conclusion and next lever

- Ranking MTP experts: **closed** as a lever. Keep the MTP layer at the default 3;
  the extra 72 MiB buys nothing.
- The draft is CPU-fusion-bound. Vectorising the two fusion projections (AVX2 FMA,
  sharing each weight row across the four branches) targets the 62% directly.
  Rough estimate: 47.8 ms → single-digit ms, draft ~77 ms → ~35 ms, speculation
  0.79x → ~0.9x. `hypothesis`, not measured.
- Even at 0.9x, sequential verify still loses. The fusion work is only worth it if
  the verify path later becomes batched; otherwise it is a ~35 ms/token tax with no
  offset.
- The real unlock remains a batched/wavefront verify. Residency is banked at
  1.67x; speculation stays experimental.

## 5. Artifact note

`n22_routing_hist` and `n22_mtp_probe` were writing Windows paths and prompt text
into JSON without escaping, so those files are readable but not strict JSON. The
writers are fixed; the MTP histogram was regenerated with the fixed build. Earlier
histogram JSONs keep their original (invalid-but-legible) form and are not
re-interpreted; every number quoted in the reports also appears in the matching
`.log` file.

`~430 words | ~2 min read`
