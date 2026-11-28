# TTFT probe: 842-token prefill is 3-5 minutes, not 105 seconds (2026-11-28)

`observed`. First direct measurement of time-to-first-token at pi's real prompt
size, taken with the new phase instrumentation in `n22_serve`.

## Method

- Server: `n22_serve 8199 --graph --store-dir D:\taylormade_m4\store_d1
  --spec specs\qwen38_flash_next.model_spec.json --ple D:\taylormade_m4\store\ple.pler
  --max-seq 2048 --max-tokens 32
  --hot-file reports\m4_routing_corpus_k48_2026-11-28_hot48.txt --hot-experts 40`
- Client: `uv run python scripts/ttft_probe.py --runs 2 --max-tokens 32 --chars 3650`
  (3,756 prompt bytes -> 842 tokens; streaming; temperature 0).
- Raw server log: `reports/ttft_probe_2026-11-28.log` (not hand-edited).
- No speculation (`--speculate` off) in this run.

## Measured

| run | prefill | prefill tok/s | ms/token | TTFT | decode tok/s | total |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 (cold) | 357,095 ms | 2.36 | 424.1 | 379.1 s | 1.15 | 407.8 s |
| 2 (repeat) | 277,773 ms | 3.03 | 329.9 | 298.5 s | 1.45 | 320.9 s |

## What this overturns

`reports/PI_E2E_2026-11-28.md` states "~105 s prefill" for 889 tokens
(~8.5 tok/s). That number does not reproduce at the real prompt size: prefill is
**2.36-3.03 tok/s**, i.e. 3.4-5.0 minutes for 842 tokens.

`inferred` cause of the gap: the earlier 8.5 tok/s came from a 40-token prompt.
Per-token cost grows with context because attention spans every cached position
and the routed experts are no longer a small working set. 167 ms/token (the
51-token profile) becomes 330-424 ms/token at 842 tokens.

## Run 2 did not hit the prefix cache

`observed`: run 2 re-prefilled the whole prompt (277.8 s) instead of returning
instantly.

`inferred`: after run 1 the cache held 842 prompt tokens **plus** the 32 generated
tokens, so the incoming 842-token prefix was shorter than the cache
(`cached_ids_.size() > ids.size()`), which correctly triggers `ResetState()`.
An exact-repeat fast path only helps when no generation happened in between, so
it cannot rescue pi's retry pattern or a second identical turn.

The cache does still help the normal agent loop: turn N+1 re-sends the previous
conversation, which contains the generated reply, so the new request extends the
cache and only the new suffix needs prefill. That path is untested end to end.

## Why this blocks pi

pi caps a request at `httpIdleTimeoutMs` = 300,000 ms, implemented as one
`AbortSignal.timeout()` around all retries, so heartbeats cannot extend it.
Measured TTFT (298-379 s) lands at or past that cap, which is exactly the
"three identical requests then ECONNRESET" pattern in
`reports/pi_e2e_2048_2026-11-28.log`.

`hypothesis`: with `httpIdleTimeoutMs` raised to 900,000 a single first turn
would complete. That unblocks the tool loop but leaves every turn
minutes-slow; it is a probe, not the fix.

## Next lever, unmeasured

The 424 ms/token needs a phase split at 842 tokens (dense / expert / PLE) before
any kernel work. The existing profile harness only covered 51 tokens.
`hypothesis`: the expert term dominates, because run 2's warm-cache pass was 22%
faster with identical flags.

~430 words | ~2 min read
