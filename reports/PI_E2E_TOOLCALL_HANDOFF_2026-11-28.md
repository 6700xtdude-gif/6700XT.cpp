# pi tool-calling handoff / wrap-up note — 2026-11-28

Created: `2026-11-28T19:25:50.3200669-06:00` (`observed`: `Get-Date -Format o`).

Scope from the operator: build a genuinely usable pi agent on the Taylormade
`qwen38_flash_next` server — it must use a real tool to discover the Windows
hostname and report `SANDBOX`, not guess `DESKTOP-6700XT`. Work from repo files
and the prompt only. Skip ENDO validator/digest. Do not edit `GEMINI.md`,
`SOUL.md`, `MEMORY/DIGEST.md`, or `MEMORY/FACTS.jsonl`. No commit without explicit
approval.

## Bottom line

- `observed` — **Test #1 PASSES** end to end: one real `powershell` tool call,
  then pi printed exactly `SANDBOX`. Numeric confirmation: `PI_EXIT=0`,
  `WALL_S=479.3850508`.
- `observed` — **Test #2 first attempt FAILED**: the model emitted Qwen's
  `<function=...>` tool markup as visible text, so no server-side tool call was
  emitted and pi did not execute it.
- `observed` — parser was extended to accept both Qwen tool forms; rebuild exit 0.
- `observed` — **Test #2 rerun also FAILED as a human-facing answer**: the first
  tool call fired, pi followed up with the tool result, but the final turn was an
  unterminated raw `<tool_call>{...}` block, so no error summary reached the
  operator. `PI_EXIT=0`, `WALL_S=748.6595308`.
- `observed` — **Test #3 was not run**. The operator redirected the session to
  wind up and move on.
- `observed` — Do **not** claim Gate 3 `3/3`, D2, or K4 as passed. Only Test #1 is
  proven.

## What changed in code

`observed`: only `src/serve/n22_serve.cpp` was edited for this lever.

Added / changed:

- `ParseToolNames()` reads the OpenAI `tools` array sent by pi.
- `struct ToolCall` plus `ParseToolCall()` normalises two Qwen outputs:
  1. `<tool_call>{"name":"powershell","arguments":{...}}</tool_call>`
  2. `<tool_call><function=powershell><parameter=command>...</parameter></function></tool_call>`
- `CleanToolAnswer()` strips trailing literal ChatML (`<|im_end|>` and friends)
  from tool-enabled answers.
- `BuildChatPrompt()` injects a `<tool_calling>` block listing available tools
  and wraps role=`tool` messages as `<tool_response>...</tool_response>`.
- Streaming path emits a single OpenAI-compatible `delta.tool_calls` chunk and
  `finish_reason:"tool_calls"` when a tool call is decoded; otherwise it keeps
  the old text path.
- Non-streaming path emits the same `tool_calls` structure.
- Fixed a malformed-SSE bug: `arguments` must be a JSON **string** containing
  the JSON argument object, not raw JSON dropped into the field.
- Added `#include <cctype>` and a small `TrimWs()` helper for the second parser
  form.

`observed`: `specs/qwen38_flash_next.model_spec.json` was not edited.
`eos_token_id` is still `248044` (grep at line 47).

## Build and server commands

Stop old server before rebuild (file lock caused `LNK1104` earlier):

```powershell
Get-Process n22_serve -ErrorAction SilentlyContinue | Stop-Process -Force
powershell -ExecutionPolicy Bypass -File build.ps1
```

`observed`: build completed successfully each time, ending with:

```
[2/2] Linking CXX executable n22_serve.exe
Build OK -> C:\Users\6700XT\.gemini\antigravity\scratch\Taylormade\build\n22_probe.exe
```

Server command used for the toolcall runs:

```powershell
powershell -NoProfile -Command "build\n22_serve.exe 8199 --graph --speculate --hot-file reports\m4_routing_hist_2026-11-28_hot32.txt --hot-experts 32 --store-dir D:\taylormade_m4\store_d1 --spec specs\qwen38_flash_next.model_spec.json --ple D:\taylormade_m4\store\ple.pler --max-tokens 512 --max-seq 4096 --no-think 2>&1 | Tee-Object -FilePath reports\pi_e2e_toolcall4_2026-11-28.log"
```

Logs:

- `reports/pi_e2e_toolcall_2026-11-28.log` — first attempt; malformed SSE, pi
  exit 1. Fixed by quoting `arguments`.
- `reports/pi_e2e_toolcall2_2026-11-28.log` — first working tool call; pi printed
  `SANDBOX` plus leaked ChatML markers. Fixed by `CleanToolAnswer()`.
- `reports/pi_e2e_toolcall3_2026-11-28.log` — clean Test #1 pass.
- `reports/pi_e2e_toolcall4_2026-11-28.log` — current server after the
  two-format parser; Test #2 rerun log target.
- `reports/pi_e2e_16k_parserfix2_2026-11-28.log` — pre-existing modified file;
  an unidentified external process kept appending `/health` probe lines. Not
  authored by this work.

## Test #1 — PASS (`observed`)

Exact command:

```powershell
$sw=[System.Diagnostics.Stopwatch]::StartNew(); pi --provider taylormade --model taylormade-qwen38-flash-next -p 'Using PowerShell, check the exact computer name (hostname) of this Windows machine and reply with only the hostname.' --no-session; $e=$LASTEXITCODE; $sw.Stop(); "PI_EXIT=$e WALL_S=$($sw.Elapsed.TotalSeconds)"
```

Output:

```
SANDBOX
PI_EXIT=0 WALL_S=479.3850508
```

Server evidence from `reports/pi_e2e_toolcall3_2026-11-28.log`:

```
[serve] tools=4 names=read,powershell,edit,write
[serve] msgs=2 prompt_bytes=4129 prompt_head=<|im_start|>system
[serve] tool_call name=powershell args_bytes=22 gen=16
[serve] stream_done gen=16 client_gone=0 total_ms=265428 decode_tok_s=0.00
[serve] tools=4 names=read,powershell,edit,write
[serve] msgs=4 prompt_bytes=4232 prompt_head=<|im_start|>system
[serve] stream_done gen=8 client_gone=0 total_ms=241806 decode_tok_s=0.00
```

Interpretation (`observed` + `inferred`): `msgs=2` is the first request;
`tool_call name=powershell` is the real tool call; `msgs=4` is pi's follow-up
with the tool result; final visible text was exactly `SANDBOX`. Actual host
name was independently observed as `SANDBOX` from `hostname` and
`[System.Net.Dns]::GetHostName()`.

## Test #2 — both attempts FAIL as final answers

First corrected command (apostrophe doubled so PowerShell accepts `doesn''t`):

```powershell
$sw=[System.Diagnostics.Stopwatch]::StartNew(); pi --provider taylormade --model taylormade-qwen38-flash-next -p 'Using PowerShell, inspect up to the last 50 Error-level events (Level 2) from the Windows System and Application event logs only. List the 3 most recent unique error messages with: Timestamp, Log, Source, Event ID, and a 1-sentence summary of each. Keep command output short so it doesn''t flood context.' --no-session; $e=$LASTEXITCODE; $sw.Stop(); "PI_EXIT=$e WALL_S=$($sw.Elapsed.TotalSeconds)"
```

`observed` output began:

```
<tool_call>
<function=powershell>
<parameter=command>
$logs='System','Application'; ...
```

and ended `PI_EXIT=0 WALL_S=315.2745373`. The server log had `stream_done gen=128`
but **no** `tool_call` line. Root cause: old parser only accepted JSON-form
`<tool_call>`. The fix was additive and rebuild exit 0.

Before that, an uncorrected single-quoted version containing `doesn't` produced
a PowerShell parser error and exit 1 before any GPU work. Failure recorded, not
hidden.

### Rerun after the two-format parser fix — `observed` FAIL

Same corrected command was rerun as shell ID
`sh_224e42b79001pYQd1WVlstglp5`. Full pi output:

```
<tool_call>
{"name":"powershell","arguments":{"command":"$a=Get-WinEvent -FilterHashtable @{LogName='Application';Level=2} -MaxEvents 50 -EA SilentlyContinue;$s=Get-WinEvent -FilterHashtable @{LogName='System';Level=2} -MaxEvents 50 -EA SilentlyContinue;$all=@($a)+@($s)|Sort-Object TimeCreated -Descending;$all|Group-Object Message|Sort-Object {-($_.Group[0].TimeCreated)}|Select-Object -First 3|ForEach-Object{$e=$_.Group[0];\"{0} | {1} | {2} | {3} | {4}\"-f $e.TimeCreated,$e.LogName,$e.ProviderName,$e.Id,($e.Message -split \"`n\")[0]}}
PI_EXIT=0 WALL_S=748.6595308
```

Server evidence from `reports/pi_e2e_toolcall4_2026-11-28.log`:

```
[serve] tools=4 names=read,powershell,edit,write
[serve] msgs=2 prompt_bytes=4316 prompt_head=<|im_start|>system
[serve] prefill_ms=273210 prompt=1051 tok_s=3.85
[serve] tool_call name=powershell args_bytes=331 gen=128
[serve] stream_done gen=128 client_gone=0 total_ms=358700 decode_tok_s=0.00
[serve] tools=4 names=read,powershell,edit,write
[serve] msgs=4 prompt_bytes=4785 prompt_head=<|im_start|>system
[serve] prefill_ms=274592 prompt=1155 tok_s=4.21
[serve] stream_done gen=183 client_gone=0 total_ms=388831 decode_tok_s=0.00
```

Interpretation:

- `observed` — the two-format parser fix worked: a real `powershell` tool call
  was emitted and pi executed it, because `msgs=4` followed with the tool
  result.
- `observed` — the final turn did **not** produce the required three-item error
  summary. It emitted a second raw `<tool_call>{...}` block with **no closing
  `</tool_call>`**, and the server logged no second `tool_call` line.
- `hypothesis` — the final attempt likely hit the visible-text path because the
  closing tag was missing; the parser currently requires both `<tool_call>` and
  `</tool_call>`. This was not tested further because the operator called for
  wrap-up.
- `observed` — `PI_EXIT=0` here only means pi did not crash. It is **not** a
  Test #2 pass.

## Test #3 — not run (`observed`)

User asked to wind up after the Test #2 round. No Test #3 GPU job was started.
Command was prepared but not executed:

```powershell
$sw=[System.Diagnostics.Stopwatch]::StartNew(); pi --provider taylormade --model taylormade-qwen38-flash-next -p 'Using PowerShell, run a concise local hardware and driver health check on this PC: (1) list the CPU, GPU(s), and total RAM; (2) report any Plug-and-Play devices with a non-OK status or missing/problem driver (Get-PnpDevice where Status is not OK); (3) list the 5 oldest or unsigned installed drivers (DeviceName, DriverVersion, DriverDate, IsSigned) from Win32_PnPSignedDriver. Cap command output to keep context small, and do not guess online latest driver versions.' --no-session; $e=$LASTEXITCODE; $sw.Stop(); "PI_EXIT=$e WALL_S=$($sw.Elapsed.TotalSeconds)"
```

## Hashes captured (`observed`)

Captured with:

```powershell
Get-FileHash -Algorithm SHA256 src\serve\n22_serve.cpp,specs\qwen38_flash_next.model_spec.json,reports\pi_e2e_toolcall3_2026-11-28.log | Select-Object Path,Hash | Format-List
```

```
src\serve\n22_serve.cpp
AF0E8DD982B3624F8A0DF5F28C6172531AF16D31605C56AC70D1EF40C275CA37

specs\qwen38_flash_next.model_spec.json
FECD2F05B8CAC3859E74726B64683CDE8029ADBA265557F7571B61B728DD0952

reports\pi_e2e_toolcall3_2026-11-28.log
9208AC22EFC2700F42BA21E0A8FD53DDDC24F65755E4280A281A3AF5779FC15C
```

## Git state before this note was written (`observed`)

```
 M reports/pi_e2e_16k_parserfix2_2026-11-28.log
 M src/serve/n22_serve.cpp
?? .github/
?? reports/pi_e2e_toolcall2_2026-11-28.log
?? reports/pi_e2e_toolcall3_2026-11-28.log
?? reports/pi_e2e_toolcall4_2026-11-28.log
?? reports/pi_e2e_toolcall_2026-11-28.log
```

`.github/` is untracked and not ours. This note is new, so it will appear as
another untracked file. **No commit was made.**

## Final operator test drive and hold status

- `documented` (operator report, 2026-11-28): after a real pi window was opened
  against the running server, the operator got a response and reported: "it
  works so far, slow, but works." No numeric speed figure was supplied, so
  "slow" is qualitative only.
- `documented` (operator direction, 2026-11-28): **6700XT.cpp is on hold until
  further notice.**
- `observed`: the pi window was closed and `n22_serve.exe` stopped after that
  direction. Final verification showed no `n22_serve.exe` process and
  `PORT_8199_FREE`.
- `observed`: the test-drive server log is
  `reports/pi_testdrive_2026-11-28.log`; it shows `tools=4`,
  `tool_call name=powershell args_bytes=22 gen=16`, and a follow-up `msgs=6`
  request during the operator's session.

## Wrap-up checklist for the next agent

1. Done: Test #2 rerun result appended above with exact output, exit code, wall
   time, and `tool_call` / `msgs` lines.
2. Done: server stopped and GPU freed. Command used:
   `Get-Process n22_serve -ErrorAction SilentlyContinue | Stop-Process -Force; Start-Sleep -Seconds 2; if (Get-Process n22_serve -ErrorAction SilentlyContinue) { 'STILL_RUNNING' } else { 'STOPPED' }`
   First check printed `STILL_RUNNING` during shutdown; immediate follow-up with
   `Get-CimInstance Win32_Process -Filter "name='n22_serve.exe'"` returned no
   process. Final verify printed `NO_PROCESS` and `PORT_8199_FREE`.
3. Do not run Test #3 in this session; user redirected to other work.
4. Do not commit unless `6700XT` explicitly approves.
5. Do not touch ENDO validator/digest or the four forbidden memory/rule files.
6. If Gate 3 resumes later, start from Test #2 rerun result and then Test #3;
   change one lever at a time.
