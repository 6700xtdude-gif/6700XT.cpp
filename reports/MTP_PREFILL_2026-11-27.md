# MTP draft head — prefix priming + true accept tracking (2026-11-27, continued)

Everything below is `observed` on SANDBOX unless labelled otherwise. Figures come from
the raw logs committed beside this file; none are hand-typed from memory.

## 1. Where the previous session stopped

`observed` HEAD at session start: `384f43f` ("feat(serve): wire live MTP draft
tracking and metrics into n22_serve"). At that point:

- MTP draft head implemented (`3438720`), `n22_mtp_probe` added and "verified"
  (`0261d8f`), rollback API + test (`44e31ec`), serve metrics wired (`384f43f`).
- `mtp_globals.n22` (40,251,392 B, 7 records) and `mtp_layer0.n22`
  (1,418,297,344 B, 1,046 records) packed and certified in `D:\taylormade_m4\store_d1`.
- Working tree had one dirty artifact: `reports/m3_10_graph.json` (canary rerun,
  deterministic, ms only).

## 2. Gaps found in the draft path

1. **No MTP prefill.** `DraftLogits` ran `mtp.layers.0` once at the draft position.
   Its own QSA KV slots for the prompt were never written, so attention read
   uninitialised slots. `MTP_ROLLBACK_AND_SEMANTICS` §A.3 already says a full-prefix
   MTP prefill is required; nothing implemented it. `observed` (code read).
2. **Serve pairing was a same-position agreement check, not accept rate.** The old
   code drafted with `ids.back()` (`x[L-1]`) and compared against the token just
   sampled (`x[L]`). Upstream (`sglang Qwen4ExpForCausalLMMTP.forward`) fuses the
   *shifted* token id with the previous hidden: input token at position L, hidden
   from L-1, predicting L+1. `documented` + `inferred`.

## 3. Changes (this session)

- `src/serve/graph_model.{h,cpp}`
  - Capture per-token pre-mixer hstates during prefill (`mtp_hstate_hist_`) when MTP
    is enabled; still one readback per token, no extra dispatches.
  - `PrimeMtp(pos)`: fills `mtp.layers.0` for positions `[1, pos)` with
    `(h[j-1], embed(token[j]))`, idempotent, monotonic; called lazily by
    `DraftLogits`; state cleared by `ResetState`.
  - `MtpStep(...)`: fusion + layer extracted from `DraftLogits` so priming does not
    run the mixer or the 248k-vocab lm_head GEMV per prefill token.
- `src/serve/n22_serve.cpp`: both stream and non-stream loops now keep one pending
  draft and score it against the *next* main token (`ids.size() == pending_pos`),
  which is a true 1-step accept rate. `/health` and the response `usage` object are
  unchanged in shape.
- `src/bench/mtp_probe.cpp`: greedy loop (`steps`, default 8) instead of a single
  pair, so acceptance is measured over several positions with the primed history.

No shader, spec, packer, or store change.

## 4. Verification (`observed`)

| Check | Command | Result |
| --- | --- | --- |
| Build | `powershell -File .\build.ps1` | exit 0, 15 targets, all link |
| Graph canary | `n22_graph_canary.exe %TEMP%\m3_10_check.json 16` | 16 tokens, `deterministic: BIT-IDENTICAL`, 94.9 ms |
| Rollback regression | `n22_rollback_test.exe` | `40/40 checks passed`, exit 0 |
| Real-store MTP probe | `n22_mtp_probe.exe ... "The capital of France is" 8` | exit 0, see below |
| Serve smoke | `n22_serve.exe 8199 --graph --mtp ...` + `/health` + one completion | exit 0, metrics present |

Engine identity: `build/n22_mtp_probe.exe` SHA-256
`51ADE2974B068089FF5120BCE5724932172327AA30E973B9E36F721965C5FC6C`;
`build/n22_serve.exe` SHA-256
`B0DF679943728207AAF1FFAC5217F1C3C719691520FC277DEB356E6EF61CECD8`.

### 4.1 Probe, 48-layer D1 store (`reports/mtp_probe_prefill_2026-11-27.log`)

- Init 9.44 s (`has_mtp=1`, 48 layers), prompt 5 tokens, 8 greedy steps.
- Text: `" Paris. Paris is a beautiful city."`
- Per-step: accept at 1, 3, 4, 7; reject at 2, 5, 6.
- Summary: `accepted=4 drafted=7 accept_rate_pct=57.14`, `mtp_prefilled=13`,
  main 4,560 ms total (570 ms/token average), draft 473 ms total (~59 ms/call,
  including the one-time 5-position prime on the first call).

### 4.2 Serve smoke (`reports/mtp_serve_smoke_2026-11-27.log`)

- Startup line: `[serve] MTP Draft Head loaded and active`.
- `/health` before: `mtp:true, mtp_drafts:0`.
- One non-stream completion, `max_tokens=8`: response `usage` carried
  `mtp_drafts:7, mtp_accepted:3, mtp_accuracy_pct:42.86`; `/health` then matched.
  The run was repeated; both runs returned exactly 7 drafts / 3 accepts.
- The chat template turned the bare prompt into 3 tokens, so these 7 drafts are a
  different prompt from the probe; not comparable to 4/7. The assistant text is
  template noise at 8 tokens — plumbing evidence only.

## 5. Reading the numbers

- `observed`: the draft head produces correct-form predictions (accepts "Paris"
  twice and two following tokens), so fusion math and the shared lm_head path work
  on real weights.
- `inferred`: a 57% accept rate on 7 samples has a wide interval (rough 95% range
  ~25-84%); it is a direction, not a measured rate. A 32-64 token run is needed
  before quoting it.
- `inferred`: draft cost ~59 ms/call vs 570 ms/main token (~10%). With 2-token
  verify at ~0.7x per m3_3, the break-even is well below 57% acceptance — but S2's
  `ForwardHidden` is still strictly sequential, so the bonus token is not yet free.
- `hypothesis`: MTP prefill extent (whole prompt vs checkpoint) is still not proven
  upstream; this implementation primes the whole prefix, matching §A.3's reading.

## 6. Still open

- No accept/reject speculation yet: the server scores drafts but does not use them
  to skip a main forward, and no bonus token is emitted.
- Reject path needs `RollbackSpeculativeState` wired into the decode loop plus MTP
  KV rollback (MTP runner snapshot is not part of `SpeculativeCheckpoint`).
- 2-token verify still needs the M3.3 schedule (dense of token 2 overlapping experts
  of token 1) before any tok/s gain is real.
- `reports/m3_10_graph.json` regenerated (deterministic ids unchanged, ms only) and
  committed with this work.

`~520 words | ~2 min read`
