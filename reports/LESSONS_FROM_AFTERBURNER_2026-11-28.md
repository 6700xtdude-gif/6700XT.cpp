# Lessons from local repos applied to 6700XT.cpp (2026-11-28)

Read-only review of `6700XT-Afterburner` (HEAD `492671a`), `Inkling-6700XT`,
`rx6700xt-bench-dashboard`, and `6700xt-knowledge` (Strata logs), cross-checked
against this repo's measurements. `github.com/6700xtdude-gif/6700XT-Afterburner`
matches the local clone. Labels: `observed`, `documented`, `inferred`,
`hypothesis`.

## 1. Draft horizon: K=2/3 is the sweet spot — we are still at K=1

`documented` Afterburner EXP-012 and the 14B matrix: K=2 and K=3 were the best
draft horizons on Navi 22; K=4 only helped when acceptance stayed high (89.2% on
structured JSON, 1.71x) and *lost* on prose (α 51.8%, 0.86x). The mean accepted
burst at K=4 was 4.54 tokens/pass.

6700XT.cpp currently verifies **one** draft per wavefront pass (`observed`: the
new pair path, 1.20x at α = 84.6%). The wavefront and mid-pair checkpoint are the
capability that was missing before; a 3-token wavefront (two drafts, token 3
lagging two layers) is the natural next step and lines up with their best K.

`hypothesis`: at α ≈ 85%, a second draft costs ~25 ms (draft) plus ~0.7 forward
(pipeline) and adds ~0.85 token, taking ~1.20x to ~1.4x. This is the highest-value
open lever, and their K-sweep says do not go past K=3 without measuring.

## 2. The WDDM shared-memory cliff is an 80% penalty, not a warning

`documented`: with ~2 GiB spilled to shared VRAM, their 14B went 37.5 → 7.5 t/s
(-80%); speculative 63.9 → 18.9 t/s. The spill is silent — no OOM.

Current state: k=40 sits at **9,704 MiB**, and the pair checkpoint adds **158 MiB**
→ **9,863 MiB** (`observed` `reports/pair_wavefront_2026-11-28.log`). That leaves
~1 GB before the 10.8 GB guideline. k=44 (10,183) plus the checkpoint (~10,341)
would leave <500 MB for DWM. **Do not ship k44.** The k40 decision is validated by
their failure, not just by our own numbers.

Same lesson: their dashboard sampler (`dashboard/server.py`, ADL2 + per-process
dedicated/shared counters) can watch for spill *during* a bench. Our `QueryVram`
only samples at init; a live sampler would catch a spike that a snapshot misses.

## 3. Infinity Cache residency stays closed

`documented` and `observed` in their repo: the <96 MB drafter theory was
falsified — the smaller model was slower (209 vs 652 t/s), the workload never
approached the bus, and RDNA 2 exposes no API to pin a buffer in MALL. Their rule
is explicit: do not reopen it as an open hypothesis.

Our k=40 win is **VRAM vs DDR4 tiering**, which their rule calls the live,
controllable question. Same principle, different lever. Nothing to change, and no
reason to chase MALL counters for the expert hot set.

## 4. Recurrent-state rollback was the known risk — we just paid it

`documented` (their 27B bottleneck report, step A): "the 48 DeltaNet layers hold
recurrent state; rejected drafts need a state rollback." We implemented exactly
that (per-layer GDN GPU snapshots + PLE conv/context) and found the trap they
implied: **the PLE n-gram context must be rolled back too**, or the next token
diverges (`observed`: first rollback gate failed with max diff 1.57, then 0 after
storing `cached_ple_ctx_`). Worth recording in Afterburner's notes if that work
resumes.

## 5. Their dense-model arithmetic maps onto our MoE

`documented`: ~1 GiB left in DDR4 costs ~32 ms/token; the same GiB in VRAM ~3 ms.
Our measured residency gain (1.67x moving ~47% of expert picks to VRAM) is the
same effect on a different data path. `inferred`: it also predicts that further
gains need fewer bytes streamed from DDR4, not faster clocks — which is why the
wavefront (fewer passes over the same bytes) and residency stack.

## 6. Already applied, worth knowing we got it right

- **Keep the token embedding off VRAM.** Their 14B lesson: `token_embd` is a
  lookup and should never take VRAM. Our real-store path uploads only `lm_head`
  to VRAM; `embed_tokens` is read host-side from the mapped `globals.n22`
  (`observed` `graph_model.cpp` InitFromStore). No win left here.
- **Native MTP over an external drafter.** Their vocabulary-identity lesson
  (152k vs 248k) is why our native MTP head is the right choice; acceptance
  74-86% `documented` matches our 84.6% `observed`.
- **Provenance.** Their repo carries a documented provenance defect (895 t/s with
  no JSON). Every number in this repo traces to a raw `.log`/`.json`; keep it that
  way. Their rule — mark unverified in place rather than delete — is a good one.

## 7. Not reopened (with reasons)

- **Asymmetric quant of CPU-resident weights** (their approach D). Our cold-expert
  Q3 test already lost on speed and failed an L3_QSA accuracy gate (`observed`
  `reports/m2_quant_gates_20261127.json`). Revisit only with per-expert sensitivity
  data, not by analogy.
- **Layer looping / surgical pruning** (Dory). Built for sub-100 MB drafters; our
  target is a 69 GB MoE. No transfer.

## 8. Product gap their work flags: context length

`documented`: pi injects 8k+ tokens of system prompt/tools on turn one; a server
pinned at a smaller window returns HTTP 400. Our `n22_serve` defaults to
`--max-seq 512` (`observed`). The QSA KV budget is linear: 216 MiB at 4096 per the
blueprint. At 8k it is ~432 MiB, which at k40 + checkpoint (9.86 GB) lands at
~10.3 GB — too close to the cliff. The combination to test is **k=36 + 8k
context** (roughly 9.4 GB) versus **k=40 + 4k** (9.86 GB). `hypothesis`, needs the
same holdout bench with a long prompt.

## 9. Ranking

1. **3-token wavefront (K=2)** — new capability + their K-sweep; est. 1.2 → 1.4x.
2. **Prompt batching (prefill)** — Strata does 586 tok/s, we do ~6; without it an
   8k session takes ~22 minutes regardless of KV budget. Product blocker.
3. **Context 8k at k=36** — only worth it after prefill gets faster.
4. **Live WDDM sampler during benches** — cheap insurance against silent spill.
5. Nothing else transfers without new measurements.

## 10. Other local repos (survey, 2026-11-28)

**`Inkling-6700XT`** — context/KV budget on this card (`observed` their reports):
8k ctx + q4_0 KV + FA used **10,072-10,118 MiB dedicated, 228 MB shared**
(`reports/smoke_test_8k_q4kv.json`); 32k used 10,615 MB with a 19,626-token
context; a cold ~20k prompt took **3m 25s to first token**. They restate the
10.8 GB (11,059 MB) rule and found a **mmap prompt stall** (17.48 tok/s) that
`load_mode none` fixed. We memory-map every expert, so that stall is a live
suspect for us too (`hypothesis`).

**`rx6700xt-bench-dashboard`** — `telemetry.ps1` is a ready ADL2 + WDDM sampler
(250 ms default: clocks, temps, power, per-process dedicated/shared, disk I/O).
That is the live spill monitor; no new code needed, just point it at a bench.

**`6700xt-knowledge` / Strata logs** — two hard lessons (`documented`):
- **MTP drafts only run on a strictly greedy request.** Same prompt on the same
  card: 22-27 t/s with sampling fields set (drafts `0 of 0`) vs **42-44 t/s** with
  `temperature 0, top_p 1, presence/frequency 0, repetition 1` (drafts 74-81 of
  96-106). The server fills model-card defaults when the client names none, which
  silently turns speculation off.
- **Prefill throughput separates the projects.** Strata did **586 tok/s at 11k
  tokens** on a 35B MoE (HIP, batched prefill); our engine does one token per
  forward at ~160 ms → **~6 tok/s**, so an 8k prompt would take ~22 minutes.
  Context length is blocked by prefill, not by KV bytes.
- Strata keeps **20 of 256 experts per layer in VRAM (1.46 GiB)** with the rest in
  **pinned host memory** — the same ~8% residency ratio as our k40, but pinned
  rather than mmap'd. `hypothesis`: `VirtualLock`/prefault could cut DDR4 stalls.

**`dashboard`** — only `benchmarks.json` (llama-bench history) is worth a look.
**Not relevant:** `Promethevs` (HIP port, no profiling data), `gs1_scanner_test`
(barcode), `Jury_Nullification` (video), `questboard` (D&D monitor).

### Cheap win taken from this survey

`/health` now reports `speculation` and `spec_reason` (`idle`, `last-request-greedy`,
`temperature>0`, `no-mtp`, `flag-not-set`) plus `last_temperature`, and the server
logs `[serve] speculation skipped: temperature=... (greedy only)`. `observed`
`reports/spec_gate_health_2026-11-28.log`: idle → `off/idle`; after a temp-0
request → `on/last-request-greedy`; after temp 0.8 → `off/temperature>0` with the
log line. `serve` also sets stdout unbuffered, because redirected logs were losing
lines on a hard stop.

`~900 words | ~4 min read`
