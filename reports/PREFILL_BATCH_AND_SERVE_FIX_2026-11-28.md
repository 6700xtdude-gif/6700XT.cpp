# Batched prefill + the serve parser bug (2026-11-28)

`observed` on SANDBOX. Two things landed: batched prefill through `LogitsBurst`
(phase 1 of the GEMM plan), and a fix for a server bug that had been silently
dropping every prompt body from PowerShell clients.

## 1. Batched prefill, chunk sweep

`GraphModel::PrefillBatched(ids, chunk)` processes new prompt tokens in chunks via
`LogitsBurst` (no checkpoints), which runs token k one layer behind token k-1.
Exactness and speed on a 40-token prompt, k40
(`reports/prefill_burst_2026-11-28.log`):

| chunk | parity logits | parity state | ms | tok/s | speedup |
| ---: | :---: | :---: | ---: | ---: | ---: |
| sequential | — | — | 9,493 | 4.21 | 1.00x |
| 4 | yes | yes | 4,671 | 8.56 | **2.03x** |
| 8 | yes | yes | 4,686 | 8.54 | 2.03x |
| 16 | yes | yes | 4,702 | 8.51 | 2.02x |
| 32 | yes | yes | 4,743 | 8.43 | 2.00x |

- **Chunk 4 already saturates.** More tokens in flight only add state; the
  limiting resource is the per-token dense/hand-off work, not overlap depth.
  `kPrefillChunk = 4`.
- Parity is bit-identical for logits and for the full 146 MB state readback at
  every chunk size.
- No extra VRAM (prefill uses no checkpoints).

This is the phase-1 result of `PREFILL_GEMM_PLAN_2026-11-28.md`: the scheduler is
the wavefront with T tokens, and it already banks ~2x. The GEMM work (phase 2) is
what moves the dense term next.

## 2. Serve was dropping prompt bodies from PowerShell

Every earlier serve smoke reported **3 prompt tokens** no matter what was sent,
and the replies were chat-template noise. curl worked (`prompt_tokens=30`,
coherent output). The cause:

- `ParseMessages` searched for `"role"` and then `"content"` **after** it.
- PowerShell's `ConvertTo-Json` **sorts keys alphabetically**, so the body arrives
  as `"content"` then `"role"`. The content search failed, `ParseMessages`
  returned zero messages, and `BuildChatPrompt` produced only
  `<|im_start|>assistant\n` — three tokens of template.
- Diagnostics: request dump showed `body_bytes=317` with `msgs=0`; the raw body
  confirmed the key order (`reports/serve_parser_fix_2026-11-28.log`).

Fix: order-agnostic, quote-aware message parsing (scan each `{...}` in the
`messages` array, respect strings/escapes, read `role`/`content` in any order).
Also added HTTP chunked-body decoding and case-insensitive header parsing, which
.NET clients can use even though this failure turned out to be the key order.

First semantic serve run (`--speculate`, k40, 51-token prompt): coherent output
(`<think> 1. "The capital of...`), `prompt_tokens=51`, **`mtp_drafts=8,
mtp_accepted=8`**, 13.8 s wall including first-request warm-up. The shortest
prompt now tokenises to 13 tokens instead of 3.

**Correction to earlier evidence:** every previous serve smoke in this repo was
template-only for the same reason (the server never saw the prompt). Those runs
still prove the plumbing, the SSE framing and the counters, but not output
quality. This run supersedes them for semantics.

## 3. State

- Prefill: ~2x (4.2 → 8.5 tok/s on a 40-token prompt), parity exact.
- Serve: parses real prompts; `/health` speculation gate from the previous commit
  stays; MTP acceptance on a real 51-token prompt was 8/8.
- Next: phase 2 of the GEMM plan — a T-wide dense path, starting with the
  quantized dense GEMM, then grouped experts.
- Debug telemetry left in place: one `[serve] req_bytes=...` line and one
  `[serve] msgs=... tokens=...` line per request.

`~500 words | ~2 min read`
