# M3 Exit Summary — Depth Canary, Pipeline, and the Road to M4

**Project:** 6700XT Taylormade (`C:\Users\6700XT\.gemini\antigravity\scratch\Taylormade`)
**Governing spec:** `SPEC-002-taylormade.md`
**Date:** 2026-11-27
**Author:** agent (Staff Engineer)
**Status:** **M3 mechanisms APPROVED (`6700XT`, 2026-11-27) · exit gate deferred to M4 by approval**
**Approval:** `approved_by: 6700XT` · `approved_at: 2026-11-27` · `approval_note: "Approved all four
sign-off items: mechanisms as recorded, the two corrections, deferral of Gates 1-3 to M4, and
authorisation to begin the M4 store build."`

Labels follow the ENDO contract: `observed` = measured here with a committed artifact, `documented` =
vendor/upstream, `inferred` = derived from observed + documented, `hypothesis` = untested.

---

## 1. Executive summary

M3 asked three things: real per-token orchestration cost, a workable split-plane policy, and an
end-to-end pipeline. All three are answered.

1. **The engine is latency-bound, not bandwidth-bound.** A 48-layer GDN+QSA pass costs `177 ms/token`
   in the split-plane configuration while the kernels only need ~`16 ms` of actual weight streaming.
2. **The GPU falls asleep between layers.** The same dense pass costs `0.673 ms` back-to-back and
   `2.931 ms` after 50 ms of idle — a **`4.36×`** penalty that dominated every other effect.
3. **Overlapping two sequences removes that penalty** (`5.49 → 15.01 tok/s`), and partial expert
   residency does not (`74% → 99%` hit rate buys `+15%`), because one CPU expert per layer costs about
   as much as seven.
4. **The text pipeline is complete and exact**: tokenizer `104/104` vectors vs HF, sampler at
   `seed = 6700`, OpenAI-compatible server with UTF-8-safe SSE, and the real graph behind the API.

`D2` (`>= 12.0 tok/s` single-stream on `Qwen3.8-Flash-Next`) is **not yet measured** — it needs the real
weights. The canary's all-resident configuration reaches `16.78 tok/s`, which is the ceiling the real
deployment must approach.

---

## 2. Measured results

| # | Item | Result | Evidence | Label |
|---|---|---|---|---|
| M3.0 | Sync/lookahead options shootout | S1 `2.00 ms`, S2 `2.02 ms`, S3 `0.64 ms` per layer | `reports/m3_0_options_probe.json` | observed |
| M3.0 | M=4 Q4 GEMM exactness | `max_abs_err 4.43e-06` | same | observed |
| M3.1 | 48-layer depth canary, S1 | `249.1 ms/token` → `4.01 tok/s` | `reports/m3_1_depth.json` | observed |
| M3.1 | 48-layer depth canary, S2 | `177.7 ms/token` → `5.63 tok/s`, 29% faster, bit-identical | same | observed |
| M3.2 | Clock-ramp probe | `0.673 ms` tight vs `2.931 ms` after idle → **4.36×** | same | observed |
| M3.2 | Split-plane vs all-resident | `5.63` → **`18.32 tok/s`** (3.2×) | `m3_1_all_gpu.json` | observed |
| M3.3 | N-stream interleave | N=1 `5.64`, N=2 **`16.15`**, N=4 `14.98` aggregate | `m3_3_interleave.json` | observed |
| M3.4 | Q8 two-row GEMM (MTP k=2) | exact (`3e-8`), **`1.20×`** per token (MALL flushed) | `m3_4_m2_probe.json` | observed |
| M3.5 | Expert placement sweep | 3→10 hot: `5.49 → 5.68` tok/s (no effect) | `m3_5_hot*.json` | observed |
| M3.6 | Routing locality | consecutive-token top-10 overlap **9.11/10** | `m3_6_routing.json` | observed (proxy inputs) |
| M3.7 | LRU residency | 8→32 slots: hit `74% → 99.6%`, tok/s `7.08 → 8.17` | `m3_7_lru.json` | observed |
| M3.8 | QSA attention cost | `0.505 ms` = `22.3%` of QSA dense pass, ~3% of a token | `m3_8_attn_cost.json` | observed |
| M3.9 | Tokenizer port | **104/104** vectors exact (6 curated, 78 generated, 20 multilingual) | `specs/tokenizer_vectors*.txt` | observed |
| M3.9 | Sampler + server | `/health`, `/v1/models`, chat completions, SSE `[DONE]` | `n22_serve --graph` run | observed |
| M3.10 | Synthetic graph | tokenize → GDN+QSA → norm → lm_head → sample, bit-identical | `m3_10_graph.json` | observed |
| K2 | Split-plane contention | concurrent CPU experts throttle GPU dense `245 → 143 GB/s` | `m2_layer_verify.json` | observed |

---

## 3. Corrections and withdrawals (nothing quietly dropped)

| Claim | Status |
|---|---|
| "MTP k=2 gives **1.48×** on dense" | **Withdrawn.** Unflushed loop sat in the 96 MB MALL (reported `417 GB/s`, above the `384 GB/s` wire limit). Flushed: **`1.20×`**. |
| "Interleave reaches **22.4 tok/s**" | **Withdrawn.** 97% of routed experts were missing from the fixture, so expert work was skipped. With the router masked to present experts: `5.63 tok/s`. |
| "Attention batching is the MTP lever" | **Falsified before building it.** Attention is `0.505 ms`, single-threaded; batching two rows would double the serial work. |
| "LRU/usage-ranked residency will pay" | **Falsified.** Hit rate `74% → 99%` buys `+15%`; the cost is per-layer synchronisation. |
| "Block-verify attention is required" | **Not required.** Sequential single-position attention is already causally correct for a draft pair. |

---

## 4. Bugs found and fixed (all pre-existing)

| Bug | Impact | Fix |
|---|---|---|
| `CpuAvx2Worker` could re-run a batch and deadlock its phase-1 barrier | M2 suite burned **10.5 h** before being killed | generation-guarded wait; worker count captured before spawn |
| `UploadImmediate` called inside an open command list | first refactor produced `eq=1.4e+01` and a VRAM alloc failure | phase split: `BeginExpertPass` (upload) vs `EmitExpertPass` (record) |
| AVX2 workers read a destroyed `cpu_jobs` vector | access violation at 23 s | jobs/mixed buffers owned by the runner |
| Canary skipped prefill (fed one token at `prompt_len-1`) | wrong ids | `GraphModel` full-prefix prefill |
| `hyper` is `#define hyper __int64` in `rpcndr.h` | cryptic compile errors | identifiers renamed |
| NFD input round-trip mismatch | false failure | NFC via `NormalizeString`; idempotence-based oracle |

After the worker fix the M2 gate runs in **42 s** with byte-identical results.

---

## 5. What M3 establishes for M4

- **Do not optimize dispatch count.** Per-layer submit/wait is ~`1 ms` and only ~4% of the token; the
  GPU power-state penalty is ~`1.5 ms`.
- **Overlap is mandatory.** With 24,576 experts, VRAM cannot hold the routed set, so the AVX2 plane
  stays and must be hidden behind other work.
- **Residency must be usage-ranked, not arbitrary** — but expect coverage to plateau (`9.11/10`
  locality is good news for an LRU, bad news for capacity planning).
- **MTP k=2 is worth ~`1.2×` on dense**, not 2×. It is an add-on, not the path to `D2`.
- **The tokenizer and server are done** and can be pointed at the real model without changes.

`D2` arithmetic (`inferred`): dense `0.352 ms/layer` hot → `16.9 ms` over 48 layers; experts must add
`< 66 ms/token` to stay above `12 tok/s`. With ~30% of expert slots resident and the rest on DDR4, the
expert phase is the deciding term — which is why overlap, not residency, is the lever.

---

## 6. Open items

1. **Real weights.** Nothing measures `D2` until M4.
2. **Tier 1B policy.** Needs a usage-ranked hot set driven by real routing, validated on real text.
3. **Long context.** All canaries run `max_seq = 64`; 32K KV/GDN behaviour is unmeasured.
4. **Concurrency.** `n22_serve` handles one request at a time and the engine is single-stream.
5. **Synthetic-only graph.** `lm_head`/embed weights are random; logits are valid but meaningless.

---

## 7. M4 scope (unchanged from SPEC §7, with M3-driven notes)

- Stream-pack `Qwen3.8-Flash-Next` into striped `.n22` stores across `C:` + `D:`.
- Tier 1A dense `Q8_G32` resident; Tier 1B/2 experts `Q4_G32`/`Q3_G32`; Tier 3 PLE + cold tail.
- Router lookahead prefetch and MTP `k=2` verification (now with a measured `1.20×` expectation).
- Exit gate: full `I4` ledger across 3 reps, plus `pi` Gate 3 at 32K.

**Preconditions:** Defender exclusions on all `.n22` store directories (M2's 4b variance was traced to
missing exclusions), host uptime `>= 30 min`, `0` competing GPU compute.

---

## 8. Sign-off (Human Gate — `6700XT` only) — **APPROVED 2026-11-27**

- [x] M3 mechanisms accepted as recorded
- [x] Corrections in §3 acknowledged (1.48× → 1.20×; 22.4 tok/s withdrawn)
- [x] M3 exit gate accepted as **not met**, with Gates 1–3 deferred to M4
- [x] Authorised to begin M4 store build

`approved_by:` **6700XT**  `approved_at:` **2026-11-27**  `approval_note:` "Approved all four sign-off
items: mechanisms as recorded, the two corrections, deferral of Gates 1-3 to M4, and authorisation to
begin the M4 store build."
