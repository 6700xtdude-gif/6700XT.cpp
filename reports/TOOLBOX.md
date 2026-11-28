# Toolbox — techniques that might adapt to 6700XT.cpp

Living list. Each card: what it is, why it might fit, why it might not, the cheap
test that decides, and the trigger to revisit. No technique is adopted until a
measurement here backs it. Latest prefill phase split is at the bottom.

## 1. Expert prefetch with a routing predictor (from Inkling_expert_prefetch)

**What:** patch the engine so a small predictor guesses the next layers' expert
set and copies weights from system RAM into VRAM while the GPU computes the
intervening layers. Reported: V100, 10.32 GiB of experts in RAM, predictor 6.48/8
correct two layers ahead (81%), **6.31 → 8.20 t/s decode (+29.9%)**, lossy 20%
fallback with small quality change (KL 0.008, 32/50 vs 31/50 tasks).
Source: `github.com/taeholee1/Inkling_expert_prefetch`; related SSD variant by
jalenluorion.

**Why it might fit:** we have the same shape of problem — 61 GB of experts that
cannot all be resident, per-token expert selection, and a CPU expert plane that is
31% of prefill and roughly two thirds of decode. A predictor would also give us
something we do not have: a reason to move the *next* token's experts before the
router asks for them.

**Why it may not port 1:1:**
- Their copy target is **VRAM** (RAM→PCIe→VRAM). Ours is already full at k40
  (9.7 GB) and cold experts are read by the **CPU**, not copied to VRAM. Our
  prefetch target would be **NVMe→RAM page cache** (`PrefetchVirtualMemory` /
  overlapped reads), which is cheaper but only helps if page-in is the stall.
- The predictor is trained per model. We can generate routing data (the observer
  already logs it), but training and validating it is a project, not a patch.
- Our dense phase is 55% of prefill; theirs was a much better-optimized engine.

**Cheap test before any predictor:** sample disk read counters during decode with
the dashboard sampler (`rx6700xt-bench-dashboard/telemetry.ps1`). If per-token
disk reads are small, paging is not the stall and the technique cannot pay.
Second test, no ML: measure cross-token expert overlap from routing logs. If the
next token usually selects the same experts as the current one, "prefetch last
token's top-10" beats a trained predictor.

**Trigger to revisit:** after batched GEMM prefill lands (dense shrinks, expert
share grows), or if the disk sampler shows >1 GB/token of real reads.

## 2. Async page prefetch without ML

**What:** prefetch the *frequency-ranked* candidate experts for layers l+1..l+2
while layer l computes, using the hot-set lists we already produce.

**Why it might fit:** no model to train; uses `specs/hot_calibration/hot_sets_*`.
**Why it may not:** coverage at k32 is ~47%, so half the picks are missed; the
prefetch traffic itself competes for NVMe and RAM.
**Cheap test:** same disk sampler; then A/B prefetch of top-32 next-layer experts.
**Trigger:** same as above.

## 3. Pinned host memory for experts (Strata)

**What:** Strata keeps 20/256 experts per layer in VRAM and the rest in *pinned*
host memory instead of mmap'd file pages.
**Why it might fit:** our `cpu_views` are memory-mapped file pages; pinning
(`VirtualLock`) or copying into a locked arena can cut page-fault and TLB cost.
**Why it may not:** 61 GB of experts cannot be locked in 64 GB RAM alongside the
OS; a windowed arena would thrash.
**Cheap test:** lock only the frequency hot set (k32 = ~3.8 GB) and measure
decode. **Trigger:** if disk reads turn out significant.

## 4. Avoid mmap for the corpus stores (Inkling)

**What:** Inkling found a prefill stall (17.48 tok/s) that `load_mode none` fixed —
mmap page faults during prompt eval.
**Why it might fit:** every `.n22` layer is memory-mapped; prompt prefill touches
a large window quickly.
**Why it may not:** 69 GB will not fit in RAM; avoiding mmap means explicit reads,
which we would have to schedule.
**Cheap test:** time first-touch vs warm prefills; compare a read-into-RAM path
for one layer. **Trigger:** if first-token latency is much worse than steady state.

## 5. Live WDDM/ADL2 sampling during benches (dashboard)

**What:** `rx6700xt-bench-dashboard/telemetry.ps1` samples clocks, temps, power,
per-process dedicated/shared memory and disk I/O at 250 ms.
**Why it fits:** our `QueryVram` is a snapshot; the Afterburner spill lesson is an
80% penalty that appears mid-run.
**Cost:** zero code, just a side process. **Trigger:** any bench that pushes VRAM
past 9.5 GB.

## 6. Batched GEMM prefill (active work)

**What:** process N prompt tokens per weight read instead of one.
**Status:** `LogitsBurst` (T=3) already overlaps dense/expert across tokens for a
0.697 ratio. A true GEMM needs multi-token dense shaders and expert grouping.
**Why it matters:** see the phase split below — dense is the largest prefill cost.

## Reference: prefill phase split (`observed`, 2026-11-28)

3 held-out real prompts, 48-token cap, k40, 51 tokens total
(`reports/prefill_profile_2026-11-28.log`):

| phase | ms | share |
| --- | ---: | ---: |
| dense (incl. per-layer handoff) | 4,650 | **54.7%** |
| CPU expert pass | 2,646 | 31.1% |
| PLE gather + conv | 1,203 | 14.1% |
| residual combine | 8 | 0.1% |
| **total** | **8,507** | 100% |

That is **~167 ms per prefill token (~6 tok/s)** — the number that makes 8k
context a 22-minute wait. Dense is the first target; expert prefetch is the second.

`~600 words | ~3 min read`
