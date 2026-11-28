# Hot sets: second profile, k=40 ceiling, and MTP at the new baseline (2026-11-28)

Follow-up to `reports/M4_ROUTING_RESIDENCY_2026-11-28.md`. `observed` on SANDBOX
unless labelled; every number traces to a committed log/JSON.

## 1. A second calibration profile (cross-user check)

`scripts/build_hot_prompts.py` now takes `--sources`, `--no-pi` and `--profile`, so
a hot set can be built from any corpus. Second profile built from the archived
**Reddit + Gmail** records — prose written by other people, 182 unique texts,
48 calibration prompts, median 287 chars
(`specs/hot_calibration/other_profile/manifest.json`).

| calibration source | routing curve k16 / k32 |
| --- | --- |
| local session prompts (48) | 33.0% / 47.1% |
| other-user prose (48) | 35.4% / 50.9% |

Breadth is stable across profiles, as before. Benchmarked on the **local** held-out
prompts (10 prompts, 32-token cap, 12 decode steps, warm pass):

| hot set (k=32) | ms/token | speedup |
| --- | ---: | ---: |
| lowest-id 3 | 231.9 | 1.00x |
| calibrated on other-user prose | 157.2 | 1.48x |
| calibrated on local prompts | **144.8** | **1.60x** |

A hot set calibrated on someone else's text keeps 92% of the gain
(1.48x vs 1.60x). Good news for shipping: the profile is not delicate, and a new
user can start from a generic file and recalibrate later.
`observed` `reports/hot_bench_holdout_other32.json`.

## 2. Pushing residency to the ceiling

Same holdout bench, ranked lists extended to top-48 (`_hot48.txt`):

| hot n | VRAM MiB | ms/token | speedup vs base |
| ---: | ---: | ---: | ---: |
| 32 | 8,741 | 144.8 | 1.60x |
| **40** | **9,704** | **138.7** | **1.67x** |
| 44 | 10,183 | 137.8 | 1.68x |

- k=40 hits the ~9.7 GB target exactly: **9,704 MiB** process usage.
- k=44 buys 0.7% for +479 MiB and lands at 10,183 MiB, with Windows/DWM usage not
  counted in that figure. Not worth it; **k=40 is the shipping default**.
- Generated ids identical to lowest-id 3 in both configs. `observed`
  `reports/hot_bench_holdout_corpus40.json`, `..._corpus44.json`.

Ship: `specs/hot_calibration/hot_sets_corpus_k48.txt` (SHA-256
`21FCBED0...95C6`), used with `--hot-experts 40`.

## 3. MTP speculative A/B at the new baseline

`n22_mtp_probe` now accepts a hot file and hot count (the MTP layer's own experts
still use the lowest-id-3 default, unchanged).

Controlled `abx` runs (warm-up, then plain/spec/plain/spec), k=40, 24 tokens, two
complete runs:

| run | plain ms/token | spec ms/token | speedup |
| --- | ---: | ---: | ---: |
| 1 | 158.8 | 209.5 | 0.758x |
| 2 | 167.5 | 219.1 | 0.765x |

Median main forward 165-171 ms in both. Acceptance **84.6%** (11/13) in both, and
generated text identical. `observed` `reports/mtp_spec_abx_k40_2026-11-28.log`,
`...json`.

Plain decode is now **~159-168 ms/token**, down from 223.5 at k=3 — the residency
win holds on the MTP path too. Speculation is **0.76x** (was 0.816x): the forward
got cheaper, the draft stayed at ~41-57 ms, so the draft is now a larger share.

Conclusion unchanged: a sequential verify spends one full forward per token, so
draft overhead is pure loss no matter how fast the forward gets. Speculation only
pays once verify is batched or overlapped. Residency does not rescue it.

## 4. Cheapest remaining MTP lever

The draft pass costs ~41-57 ms while a main forward is ~160 ms. Its own expert set
is still the three lowest ids. Ranking the MTP layer's experts from its own
routing histogram could cut the draft cost, which shrinks the speculation loss
without touching the verify architecture. Not measured yet; needs an observer on
the MTP runner (currently only main layers report).

## 5. State of play

- Ship residency default: `--hot-file specs/hot_calibration/hot_sets_corpus_k48.txt
  --hot-experts 40` (9.7 GB, 1.67x on held-out real prompts).
- Second-profile file kept at `specs/hot_calibration/other_profile/` as the
  portable starting point for another user.
- Speculative decode remains experimental (`--speculate`), slower than plain.
- Wavefront verify deferred; projected 1.1-1.25x for a much larger change.

`~440 words | ~2 min read`
