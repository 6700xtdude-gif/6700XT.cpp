# Q8 M=4 GEMM probe — precise, but below the gate (2026-11-28)

Follow-up to `DENSE_GEMM_ASSESSMENT_2026-11-28.md`. A four-row Q8_G32 GEMM was
written and measured at the real shape; it clears exactness but **misses the
pre-registered 1.6x bar**, so it is not integrated.

## What was built

- `shaders/m3_gemm_q8_m4.hlsl`: Q8_G32, 4 activation rows, Wave32, float4 LDS
  (4 × 32 × 9 quads = 18 KiB), per-32-block scale applied before the horizontal
  sum so results match the M=1 GEMV.
- `n22_gemm_m4_probe`: packs layer 0 from the fixture, picks the largest Q8
  matrix (`linear_attn.in_proj_qkv.weight`, N=10240, K=2560), runs four M=1 GEMVs
  vs one M=4 GEMM with a 102 MB MALL flush before every arm, and checks output.

## Results (`reports/gemm_m4_2026-11-28.log`, `reports/m4_gemm_probe.json`)

| arm | 4 tokens (ms) | per token (ms) | arm traffic | arm GiB/s |
| --- | ---: | ---: | ---: | ---: |
| 4 × M=1 GEMV | 0.5138 | 0.1284 | 4 × 27.8 MB | 216.8 |
| 1 × M=4 GEMM | 0.4452 | 0.1113 | 27.8 MB | **62.6** |

- Speedup: **1.154x per token**.
- Exactness: max abs 3.07e-08, max rel 2.6e-3, device healthy.
- First version hung the GPU (`0x887a0006`) because the LDS staging loop read the
  9th quad of the last K block, four floats past a raw root SRV. Fixed by zeroing
  the padding quad; recorded here as a trap.

## Why it is slow

The M=4 kernel moves 4x fewer weight bytes but runs at **62.6 GiB/s**, against
216.8 for the M=1 arm. It is ALU/LDS-bound: for every 32-weight block each lane
does 4 LDS float4 reads and 128 multiply-adds (4 rows × 4 tokens × 32 weights),
plus 32 int8 sign-extends. The byte saving is eaten by a 3.5x efficiency loss.

The M=2 shader shows the same trend (222 GiB/s, 1.22x). Two data points now say
the simple "compute M tokens per thread-block iteration" approach is not enough.

## Verdict

- Pre-registered bar: **≥1.6x per token with matching output**. Measured 1.15x.
  **Do not integrate.** No layer-runtime changes were made for this.
- What would clear it: a properly tiled GEMM — register-blocked X reuse across
  rows, LDS double-buffering, and fewer per-weight ALU ops (vectorised int8
  unpack or a dp4a-style path). That is a real kernel project, and the ceiling is
  bounded: even a perfect GEMM takes dense from 91 to ~25 ms, i.e. prefill from
  ~118 ms (batched wavefront) to ~52 ms (~19 tok/s), before expert (52 ms) and
  PLE (24 ms) set the floor.
- The shader and probe are kept as the baseline for that future tiled kernel.

## Where the prefill work stands

- Batched wavefront prefill: **2.03x**, bit-identical (already banked).
- Dense GEMM: 1.15-1.22x as implemented; not integrated; needs a tiled kernel.
- Next real lever for prefill remains expert throughput, not dense batching.

`~420 words | ~2 min read`
