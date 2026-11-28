# Session wrap-up - 2026-11-27 (pre-reboot)

Everything below is `observed` on SANDBOX unless labelled otherwise. No figure in
this file is hand-typed from memory: each traces to a command output, a committed
artifact, or a derived summary of a raw JSON artifact. `hypothesis` items are
explicitly marked and are not used as a decision basis.

## 1. Repository state

- HEAD: `35d1c37` (`spec: addendum - rebuild packer with --map before three certified store builds`).
- Prior commits this session: `730f126` (QSA max-seq fix) -> `45673d7` (frozen spec)
  -> `69a8597` (freeze addendum) -> `6c45507` (measurement harnesses) -> `35d1c37`.
- Frozen spec `specs/TAYLORMADE-QUANT-001/TEST_SPEC.md` SHA-256
  `37E69B3A7C033C4FFC41C122990EEF07D7F02A98BE8B40EE6737A1443E91582E`, unchanged.
- Cell order confirmed with 6700XT: keep frozen **Q4 -> D1 -> Q3**. No spec or harness edit.
- Nothing pushed.

## 2. Identity / hashes (verified this session)

| Artifact | SHA-256 |
| --- | --- |
| `build/n22_serve.exe` (engine) | `3D95FB226FCE6673336A532C998CE6E5CCB23320697E3BEB107D227F7211AA74` |
| `build/n22_pack_layer.exe` (rebuilt, `--map` capable) | `5E7CC9797751742F7A3F8C9B3EF7644A0327D8CB1DBFD1A6E15FF7A18C20B95C` |
| `scripts/tm_quant_bench.py` | `2E5DE9B084613021F3497F174FDCB3C242A8E59A2BFFA79DA97DB35D2E0D9BCB` |
| `scripts/tm_accuracy_report.py` | `DE169B8CD2847E28AA894337C5AFB9D7CDDE1CA7367BE698D2F39A9C8FCD2A84` |
| `reports/m2_quant_gates_20261127.json` (raw accuracy) | `C9AF68491C16A6ECC3313ABDCCE351FA5ECDA0D9FEE009FBA488CCFE5819F00F` |

The frozen frontmatter's `packer_sha256` (`1B90486D...`) is stale as packer identity;
recorded in `FREEZE_ADDENDUM.md`. No measurement depends on it. The harness records
the actual engine hash and spec hash in every raw cell artifact.

## 3. Downloads - complete for this phase

- 72 / 131 shards on `D:`, 187.8 GB. No `.part` files remain.
- The 72 shards are exactly the layers-0-16 + PLE + globals set: orchestrator final
  split reported `kept 19 task(s), dropped 31, 72 shard(s)` and
  `ALL SCHEDULED TASKS COMPLETE`.
- Last shard (00131) finished at 100% of 1.18 GB, curl average 2.28 MB/s, `exit 0`
  on the script (`main()` returns 0; the shell wrapper's `Exit code: 1` had no
  FAIL/ERROR line in the log and is a stderr-merging artifact - `hypothesis`).
- `globals.n22`: 1,377,132,544 bytes, 5 records, `hashes 5 ok / 0 bad`, `marked: COMPLETE -> PASS`.
- Remaining 59 shards (layers 17-47) deliberately deferred until after tonight's
  reboots and the 3D2A split.

## 4. Packer rebuild (blocking fault, fixed)

- First D1 and Q3 store attempts failed at layer 0 with
  `[layer] FAIL: unknown argument --map`, packer `exit=2`, orchestrator `exit=1`.
- Root cause: the original orchestrator started before `f96c861` added `--map`, so
  it used a script and binary without map certification; an ASCII byte scan of the
  old `n22_pack_layer.exe` confirmed no `--map` string.
- Rebuilt with `ninja -C build n22_pack_layer` (`exit 0`); new binary contains both
  `--map` and `header cache and map disagree`. All three stores rebuilt from scratch.

## 5. Accuracy gate result (pre-registered)

Raw: `reports/m2_quant_gates_20261127.json`; derived, no hand-typed figures:
`specs/TAYLORMADE-QUANT-001/accuracy_summary.md`.

- All six layer/cell combinations pass the committed M2 gate
  (`rel_L2 dequant < 1e-4`, `matched rel < 0.16`, `matched cos > 0.988`, `free cos > 0.988`).
- AG's pre-registered falsifier fails for **all-Q3 on L3_QSA**: free rel_L2
  `0.06356` against `2 x Q4 = 0.06181`, a 2.06x ratio. Cosine is fine (`0.99801`).
- D1 passes both gates on both layers.
- Caveat: the D1 accuracy cell is the committed 80/20 mixed suite, not the
  75.4/24.6 `--cold-after 386` store; fixtures hold 66 and 41 experts over five
  seed-6700 steps. This is layer-level evidence, not a full 48-layer token test.
- `all_m2_gates_pass` in the raw file remains `true` and review 2 finding #4 is
  deliberately still open; the new gate object is separate.

## 6. Store builds - stopped cleanly for reboot

Three certified builds were launched with the rebuilt packer:

- `store_q4`: `--expert-quant hot`
- `store_d1`: `--expert-quant hot --cold-after 386`
- `store_q3`: `--expert-quant cold`

All used `--run --layers 0-16 --no-delete --store-dir <dir>`. Each had `globals.n22`
hardlinked from `D:\taylormade_m4\store` (hardlinks verified on `D:` without elevation).
PLE is shared by path from the spec (`--ple`), so no copy was needed.

At the reboot boundary they were stopped deliberately (packers first, then
orchestrators). Final certified counts and completion bits:

| Store | Certified layers | layer7 complete bit | State |
| --- | ---: | ---: | --- |
| `store` (original) | 19 tasks (17 layers + PLE + globals) | n/a | complete, pre-`--map` |
| `store_q4` | 8 (0-7) | 1 | resumable |
| `store_d1` | 7 (0-6) | n/a | partial layer7 removed, resumable |
| `store_q3` | 7 (0-6) | n/a | partial layer7 removed, resumable |

The forced stop surfaced as `CalledProcessError ... exit status 4294967295`
(unsigned -1) for D1/Q3 and `exit=-1` for Q4 - expected from the deliberate
`Stop-Process -Force`, not a packer defect. Q4's layer 7 had actually completed
and verified (`1046 hashes verified, 0 bad`, `marked: COMPLETE`, `PASS`) just
before the stop.

**Resume after reboot** - re-run the same three commands; `build_state.json`
skips certified layers and repacks the rest:

```
uv run --no-project python scripts\build_m4_store.py --run --layers 0-16 --expert-quant hot --no-delete --store-dir D:\taylormade_m4\store_q4
uv run --no-project python scripts\build_m4_store.py --run --layers 0-16 --expert-quant hot --cold-after 386 --no-delete --store-dir D:\taylormade_m4\store_d1
uv run --no-project python scripts\build_m4_store.py --run --layers 0-16 --expert-quant cold --no-delete --store-dir D:\taylormade_m4\store_q3
```

Then run the frozen timing harness and keep every raw artifact and exit code:

```
uv run --no-project python scripts\tm_quant_bench.py specs\TAYLORMADE-QUANT-001\TEST_SPEC.md
```

## 7. Still open

- No real-store timing measurement yet; the harness is mock-tested only
  (8 events over 0.143 s against a mock SSE server).
- Review 2 findings #4 (`ALL M2 GATES PASS` excludes K2/I5) and #5 (I1 five-value
  blacklist, unguarded `bk[128]` / `s_probs[1024]`) remain open.
- 3D2A unreachable until after the reboots (SSH :22 timeout, SMB denied).
- D2 = 12.0 tok/s needs a v2 full 48-layer spec; these numbers are relative only.
- ENDO candidate fact 56 remains unapproved in Pending Human Gate at 6700XT's
  instruction ("Leave pending").

`~900 words | ~5 min read`
