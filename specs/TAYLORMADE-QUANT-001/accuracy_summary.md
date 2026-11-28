# Pre-registered accuracy result - TAYLORMADE-QUANT-001

Derived from `m2_quant_gates_20261127.json` (sha256 `C9AF68491C16A6ECC3313ABDCCE351FA5ECDA0D9FEE009FBA488CCFE5819F00F`). No figure is hand-typed.

Gate sources: `m2_layer_verify.cpp:573-574 in baafa82 (2026-11-27); AG falsifier in DECISION_QUANT_QWEN38_2026-11-27.md section 6.1`.

Barred: `pack_real.cpp:359-378 per-quant sanity bands are not a quality gate`.

Limitation: `Mixed_D1B suites are 80/20 by index; the store under test uses --cold-after 386 (75.4/24.6)`.

Overall: **at least one pre-registered gate failed**.

| Layer | Cell | matched rel_L2 | matched cos | free rel_L2 | free cos | M2 gate | AG falsifier |
| --- | --- | ---: | ---: | ---: | ---: | :---: | :---: |
| L0_GDN | Q4 | 0.05237 | 0.99863 | 0.11217 | 0.99371 | PASS | PASS |
| L0_GDN | D1 | 0.07538 | 0.99716 | 0.11372 | 0.99353 | PASS | PASS |
| L0_GDN | Q3 | 0.11286 | 0.99364 | 0.12459 | 0.99221 | PASS | PASS |
| L3_QSA | Q4 | 0.03091 | 0.99952 | 0.03091 | 0.99952 | PASS | PASS |
| L3_QSA | D1 | 0.04909 | 0.99881 | 0.04909 | 0.99881 | PASS | PASS |
| L3_QSA | Q3 | 0.06356 | 0.99801 | 0.06356 | 0.99801 | PASS | FAIL |

The AG falsifier is `free cos >= 0.98` and `free rel_L2 <= 2 x Q4 free rel_L2`.
Q4 reference free rel_L2: L0_GDN = 0.11217, L3_QSA = 0.03091.

`all_m2_gates_pass` in the raw file is a separate aggregate and is not changed by
this report (review 2 finding #4 remains open).
