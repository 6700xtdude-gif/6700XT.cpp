# 6700XT Taylormade

Clean-slate, zero-ML-framework C++20 LLM inference engine specialized for the **AMD Radeon RX 6700 XT (`gfx1031` / Navi 22 / RDNA 2)** on native Windows 11.

Governing specification: [SPEC-002-taylormade.md](SPEC-002-taylormade.md).

## Build & Run Milestone 1 Verification Suite

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1
.\build\n22_probe.exe     reports\m1_1_device_probe.json
.\build\n22_m12_cache.exe reports\m1_2_cache_sweep.json
python .\scripts\m1_2_hip_slc_probe.py reports\m1_2_hip_slc_probe.json
.\build\n22_m13_gemv.exe  reports\m1_3_gemv_bench.json
.\build\n22_m14_io.exe    reports\m1_4_io_bench.json
```

**Toolchain (`observed` 2026-11-26):** VS 2022 Build Tools 17.14 (`cl.exe` 19.44.35230), CMake 4.4.4, Ninja 1.12.1 (VS-bundled), Windows SDK `10.0.26100.0` (`dxc.exe` 1.9.2602.17), local `Microsoft.Direct3D.DirectStorage` 1.3.0 in `packages/DirectStorage/` (gitignored).

## Milestone 1 Results (`4/4` Stages PASS — `Observed` 2026-11-26)

| Stage | Target | Key Measured Result (`SANDBOX`) | Evidence |
| :--- | :--- | :--- | :--- |
| **M1.1** | DX12 Device Lock (`0x1002:0x73DF`), Caps, WDDM Residency, Wave32 Proof | **6/6 PASS.** Adapter `#1` locked (skipping `#0` Basic Render Driver under RDP); FL `12_2`, **SM `6.8`**, **ReBAR `GPUUploadHeap = 1`**; WDDM `LOCAL` budget `11,474 MiB`, reservable `5,865 MiB`; `256/256` threads confirmed in 32-lane waves. | `reports/m1_1_device_probe.json` |
| **M1.2a** | Multi-Point Infinity Cache (`MALL`) Sweep (`4..512 MiB`) | **`1,425.8 GB/s`** at `48–64 MiB` (**3.77×** GDDR6) -> **`736.1 GB/s`** at `96 MiB` cliff -> **`377.9 GB/s`** (`98.4%` of `384 GB/s` wire limit) at `160–512 MiB`. | `reports/m1_2_cache_sweep.json` |
| **M1.2b** | Windows HIP `gfx1031` `SLC=1` Cache-Protection Falsification | 48 MiB KV Pass-1: `1,438.1 GB/s` (no weights) -> **`398.5 GB/s`** (temporal 512 MiB weights) vs **`396.9 GB/s`** (`asm slc`) vs **`395.7 GB/s`** (`asm glc slc dlc`). **Falsifies cross-layer KV pinning; confirms DX12 HLSL loses nothing vs. HIP.** | `reports/m1_2_hip_slc_probe.json` |
| **M1.3** | Wave32 `Q4_G32` GEMV (`4.5 bpw`) + WDDM 48-Layer Dispatch Wall | `max_abs_err = 0.0` vs FP64 ref (`seed=6700`). Padded `33`-stride LDS + 4-row tiling jumped speed from `209 GB/s` (32-way LDS bank conflict) to **`566.6 GB/s` Hot MALL** and **`320.8–333.0 GB/s` Cold GDDR6 (`86.7%` peak)**. Single batched cmdlist cut 48-layer WDDM overhead from `2.961 ms` -> **`0.053 ms`**. | `reports/m1_3_gemv_bench.json` |
| **M1.4** | Dual-NVMe -> VRAM Expert DMA (`2.765 MB` Qwen 3.8 Q4 Experts) | Striped `C:+D:` into VRAM: **DirectStorage 1.3.0 = `4.65 GB/s`** (`0.59 ms/expert`, `GDeflate GPU_OPT=1`); **Win32 + CopyQueue = `4.61 GB/s`**; **Win32 `ReadFile` direct into ReBAR `GPU_UPLOAD` ptr = `4.59 GB/s`** (`ok=1, winerr=0`, zero queues!). | `reports/m1_4_io_bench.json` |

## Build & Run Milestone 2 Verification Suite

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1
.\build\n22_m2_verify.exe reports\m2_layer_verify.json
```

*(Note: `test_data/qwen38_m2/` slices for real Layer 0 GDN and Layer 3 QSA can be refreshed via `uv run python .\scripts\fetch_m2_qwen38_slice.py`.)*

## Milestone 2 Results (`ALL GATES PASS` — `Observed` 2026-11-27)

- **Gate `I1` (Zero Hardcoded Model Constants):** **PASS** (`0` dimension literals across `src/core/`, `src/pack/`, and `shaders/m2_*.hlsl`).
- **Equivalence Suites (`6/6 PASS`, `seed = 6700`):**
  - Compute exactness (`vs_dequant` GPU/AVX2 vs CPU FP32 reference): **`4.26e-7` to `5.71e-7`** relative L2 (`cos = 1.000000`) across all 6 synthetic and real `Qwen/Qwen3.8-Flash-Next` Layer 0 (GDN) + Layer 3 (QSA) suites.
  - Continuous BF16 match (`Q8_G32` + `F32` router/gating): **`0.0131`** rel L2 (`cos = 0.99991`) on Layer 0 and **`0.0146`** (`cos = 0.99989`) on Layer 3.
  - Mixed `D1 = Option B` (`Q8 + F32 + 80% Q4_G32 + 20% Q3_G32`): `0.0754` matched / `0.1137` free (`cos = 0.9935`) on Layer 0; `0.0491` (`cos = 0.9988`) on Layer 3.
- **`K2` / `I6` Split-Plane 100-Rep Benchmark (`Qwen3.8` Layer 0, 3 GPU Q4 + 4 CPU Q4 + 3 CPU Q3):**
  - **GPU Dense Alone:** `0.352 ms/layer` (`245.7 GB/s`, `59.2 tok/s` 48L ceiling).
  - **Arm 1 (GPU-Only ReBAR Upload):** `2.652 ms/layer` => `7.9 tok/s` (48L).
  - **Arm 2 (Sequential GPU -> CPU AVX2):** `2.213 ms/layer` (`gpu 1.432 + cpu 0.777`) => `9.4 tok/s` (48L).
  - **Arm 3 (Concurrent Split-Plane):** `2.020 ms/layer` (`fused 1.891 ms`) => **`10.3 tok/s`** (**`11.0 tok/s` fused**) — **+31% faster than Arm 1 ReBAR upload (`K2 PASS`)**.
  - **Concurrent DDR4 Bandwidth (`I6`):** `26.1 GB/s` standalone -> `26.1 GB/s` concurrent with active GPU dispatches (`0` CPU slowdown; concurrent GPU+CPU 1-list step completed in `0.670 ms`). Evidence: `reports/m2_layer_verify.json`.
