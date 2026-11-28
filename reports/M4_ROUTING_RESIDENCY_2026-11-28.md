# Expert residency: routing-ranked hot sets (2026-11-28)

`observed` on SANDBOX unless labelled. Every number traces to a committed raw
artifact.

## 1. The question

Only 3 of 512 experts per layer live in VRAM, and the loader picks the three
lowest ids (0,1,2) — not the three most used. Before building a scheduling change
(wavefront verify), test the cheaper lever: if routing is concentrated, a
frequency-ranked hot set could move real expert work onto the GPU, which M3
measured sitting idle during expert waits (4.36x idle-ramp penalty).

## 2. Concentration: premise falsified

`n22_routing_hist`, 48-layer D1 store, 3 prompts x 24 greedy tokens, 5,040 router
readbacks, 50,400 expert picks (`reports/m4_routing_hist_2026-11-28.json`):

| hot set size | 1 | 2 | 3 | 5 | 8 | 10 | 12 | 16 | 24 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| coverage % | 4.1 | 7.5 | 10.5 | 15.7 | 22.0 | 25.6 | 29.0 | 34.9 | 44.5 | 52.2 |

- The current lowest-id-3 set covers **0.70%** of picks.
- Routing is *broad*: 34.9% at 16 hot, 52.2% at 32. A small hot set cannot cover
  most traffic, so "cache the hot experts" is not the big win it looked like.
- Same VRAM, ranked instead of lowest-id: 10.5% vs 0.70% coverage — 15x better
  for free, but still only a tenth of the picks.

## 3. But residency still pays — a lot

`n22_hot_bench`, same store, 3 prompts x 16 tokens, pass 2 (warm), `reports/hot_bench_*.json`:

| config | VRAM MiB | ms/token (samples) | mean | speedup |
| --- | ---: | --- | ---: | ---: |
| lowest-id 3 (current) | 5,288 | 214.5 / 242.9 / 218.7 / 221.7 | 224.5 | 1.00x |
| ranked 3 | 5,270 | 196.5 / 197.6 | 197.1 | 1.14x |
| ranked 10 | 6,103 | 191.8 / 177.9 | 184.9 | 1.21x |
| ranked 16 | 6,816 | 157.4 / 146.8 | 152.1 | 1.48x |
| ranked 24 | 7,773 | 144.8 / 156.7 | 150.8 | 1.49x |
| ranked 32 | 8,731 | 134.1 / 136.8 | 135.5 | **1.66x** |

- Configs were run in several orders (r1..r6); the ranking held in every order,
  so this is not the cache warm-up trap that fooled the first MTP A/B.
- Two early ranked runs wrote invalid JSON (a Windows path written unescaped) and
  were discarded and re-run; failures are left in the log, not silently fixed.
- VRAM cost is linear: **2.47 MiB per resident expert per layer** (from
  5,288→8,731 MiB over 29 extra experts x 48 layers).
- k=32 sits at 8.7 GB dedicated, inside the 10.8 GB guideline with ~2 GB spare.

### Held-out prompts

The hot set was built from 3 prompts, so the table above is in-distribution.
`n22_hot_bench ... holdout` uses three different prompts (Shakespeare plot, SQL,
driver/overclock):

| config | holdout ms/token | speedup |
| --- | ---: | ---: |
| lowest-id 3 | 235.2 | 1.00x |
| ranked 32 | 156.7 | **1.50x** |

`observed` `reports/hot_bench_base3_holdout.json`,
`reports/hot_bench_rank32_holdout.json`. Some of the gain is distribution fit
(1.66x → 1.50x), but it does not collapse.

### Output identity

Generated token ids for all three calibration prompts are **identical** between
lowest-id 3, ranked 24 and ranked 32 (JSON `gen` arrays compared, `True`). Moving
an expert between the VRAM shader and the AVX2 plane does not change what the
model says on this sample. `observed`.

## 4. Why the gain is not proportional to coverage

Coverage says 34.9% of picks move at k=16, yet wall time drops 33%. `hypothesis`:
the CPU expert plane is not throughput-bound but tail-bound — each token's 48
layers wait on the last expert batch, so removing part of the batch shortens the
critical path more than its share. The k10→k16 step (25.6%→34.9% coverage,
1.21x→1.48x) looks like crossing a scheduling threshold. Not measured.

## 5. Decision

1. **Adopt routing-ranked hot sets.** It is 1.5-1.7x decode time for zero kernel,
   packer, or store change — far better than the 1.1-1.25x the wavefront verify was
   projected to give. Wavefront is deferred.
2. **Default k:** 32 on a 12 GB card (8.7 GB dedicated). k=24 (7.8 GB) is the
   conservative option; k=40 would land near 9.7 GB and was not tested.
3. **Deploy path:** `n22_serve ... --hot-file <file> --hot-experts 32`. The file
   comes from `n22_routing_hist`; the loader fails loudly if the filename is
   unreadable and falls back to lowest ids only when a layer has no ranked list.
4. **Calibration is now corpus-based** (section 7): 48 real session prompts, 16
   held out, 1.60x on unseen prompts vs 1.39x for the 3-prompt set. Rerun
   `scripts/build_hot_prompts.py` on any user's own traffic before publishing a
   default.

## 6. Artifacts

- `reports/m4_routing_hist_2026-11-28.json` + `_hot32.txt` — counts and ranked lists.
- `reports/hot_bench_*.json` — per-config timing, VRAM, generated ids.
- `reports/hot_bench_2026-11-28.log`, `reports/hot_serve_smoke_2026-11-28.log`.
- Tools: `n22_routing_hist`, `n22_hot_bench`; loader `Config::hot_set_file`;
  server `--hot-file` / `--hot-experts`.

## 7. Corpus calibration (follow-up)

The 3-prompt hot set was the weakest part of the result. Rebuilt it from a real
prompt corpus:

- Source: ENDO `CORPUS/NORMALIZED/records.jsonl` session transcripts (OpenCode,
  Gemini, Claude) plus `~/.pi/agent/sessions`. **547 user turns, 484 unique**
  after dedupe. `scripts/build_hot_prompts.py` writes 48 calibration prompts and
  16 held-out prompts with a hash split (`sha256("6700"+prompt)[:4] % 5 == 0`
  goes to holdout), plus `manifest.json` with every file hash.
- Split hashes verify (`prompts_calib.txt` `E0313751...159D`).

**Routing breadth is a model property, not a prompt artefact.** Corpus
calibration curve: k3 11.6%, k10 25.2%, k16 33.0%, k24 40.8%, k32 47.1% — within
a few points of the 3-prompt curve at every k.

Holdout bench: 10 unseen real prompts, 32-token cap, 12 decode steps, warm pass 2
(`reports/hot_bench_holdout_2026-11-28.log`):

| config | ms/token | speedup |
| --- | ---: | ---: |
| lowest-id 3 | 231.9 | 1.00x |
| ranked 32, 3-prompt hot set | 167.3 | 1.39x |
| ranked 32, corpus hot set | **144.8** | **1.60x** |

Generated ids are identical across all three configs on all 10 prompts. The
corpus hot set is 15% faster than the 3-prompt one on prompts it never saw.

**Ship:** `specs/hot_calibration/hot_sets_corpus_k32.txt` (SHA-256
`41BDF717...D32D`), used as
`n22_serve ... --hot-experts 32 --hot-file specs/hot_calibration/hot_sets_corpus_k32.txt`.
VRAM at k=32 is 8,741 MiB, unchanged from the earlier fit.

Caveat: the holdout prompts come from the same sessions and the same user, so it
is unseen text, not an unseen distribution. A public-release default should be
recalibrated on the user's own traffic, and the builder makes that a rerun.

`~700 words | ~3 min read`
