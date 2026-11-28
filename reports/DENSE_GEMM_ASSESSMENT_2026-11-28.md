# Dense GEMM phase-2 assessment (2026-11-28)

`observed` evidence first: the repo already measured a Q8 M=2 dense GEMM on this
card (`reports/m3_4_m2_probe.json`, 2026-11-27, two largest GDN projections).

| path | ms per pair | ms per token | weight GiB/s | exact |
| --- | ---: | ---: | ---: | :---: |
| two M=1 GEMV passes | 0.2548 | 0.1274 | 349.8 | — |
| one M=2 GEMM (v1) | 0.2156 | 0.1078 | 206.7 | yes |
| one M=2 GEMM (v2 float4) | 0.2117 | 0.1059 | 210.5 | yes |

**Per-token gain: 1.20x, not 2x.** The GEMM reads each weight once (half the bytes
of two GEMVs) but only sustains ~207 GiB/s against 350 for the GEMV, so most of
the traffic saving is lost to lower efficiency.

## What that means for prefill

Dense is 91 ms/token of the measured 167 ms. With the current GEMM:

- as-is: 91 → 76 ms → total 152 ms (~6.6 tok/s, **1.1x**).
- if a tuned shader hits ~350 GiB/s at M=2 and scales to M=8: dense ~45 ms →
  total ~120 ms (~8.3 tok/s, 1.4x).

Either way this is **incremental** next to the batched wavefront already banked
(4.2 → 8.5 tok/s, 2.03x). The remaining floor is expert (52 ms) + PLE (24 ms),
which GEMM does not touch.

## Recommendation

Write one tuned Q8 GEMM (M=8) and gate it with a probe at the *real* shapes
(`shared_expert` 640, GDN `in_proj_qkv/z` 2048-6144) before touching the layer
runtime. Acceptance bar: ≥1.6x per token at M=4 or M=8 over the M=1 GEMV, with
bit-identical output. Below that, integrate nothing — the layer-wide refactor is
not worth a 1.2x.

The integration itself (T-wide buffers per layer, layer-aligned prefill) is
already scaffolded by `PrefillBatched`; only the kernel swap would be new.

`~330 words | ~2 min read`
