# 6700XT.cpp

A clean-slate, zero-ML-framework **C++20 + DirectX 12 + AVX2** inference engine built natively on Windows 11 for the **AMD Radeon RX 6700 XT** (`gfx1031` / Navi 22 / RDNA 2, 12 GB VRAM) paired with consumer DDR4 RAM.

No PyTorch. No CUDA. No ROCm runtime required for inference. Just hand-written HLSL compute shaders (Wave32), AVX2 CPU split-plane workers, memory-mapped `.n22` stores, and an OpenAI-compatible HTTP/SSE server (`n22_serve.exe`).

> **Why `6700XT.cpp`?** Built first to squeeze every drop out of a 5-year-old 12 GB RX 6700 XT on Windows 11. The weight format (`.n22`) and binaries (`n22_*`) are already built around Navi 22—if someone tunes this for an adjacent card (RX 6700, 6750 XT, or other RDNA 2 silicon), merging into a broader `navi22.cpp` is wide open.

---

## Target & Current Status

- **Reference Rig:** AMD RX 6700 XT 12 GB (PowerColor Fighter, ReBAR on), Ryzen 5 5600 (6C/12T), 64 GB DDR4-3200, dual PCIe 3.0 x4 NVMe SSDs, Windows 11 Pro.
- **Target Model:** `Qwen/Qwen3.8-Flash-Next` (`qwen4_exp` 48-layer MoE: 36 GDN linear-attention + 12 QSA sparse-attention layers, 512 routed experts top-10, 4-stream hyper-connections, 102.4 GB PLE n-gram table; 360 GB raw BF16).
- **Build Stage (M4 — 48-Layer First Light achieved):**
  - M1 hardware probes, M2 shape-agnostic DX12 + AVX2 layer kernels, M3 orchestration + tokenizer (`104/104` oracle vectors exact) + OpenAI SSE server (`n22_serve`), and M4 safetensors-to-`.n22` / `.pler` packers are all built and verified (`seed = 6700`).
  - Full 48-layer **D1** store (`69.74 GB` / `64.95 GiB`, `50,222` records, `48/48` complete + `102.4 GB` PLE row store) loaded cleanly in `16.61 s` and generated coherent full-model text (`"Paris"`) on the RX 6700 XT with `5,195 MiB` dedicated VRAM and `15.73 MiB` shared memory.

---

## Verified Hardware & Engine Highlights (`Observed`, `seed = 6700`)

| Milestone | What Was Measured | Result on RX 6700 XT + R5 5600 |
| :--- | :--- | :--- |
| **M1.2** | 96 MB Infinity Cache (MALL) bandwidth cliff | **`1,425.8 GB/s`** at `48–64 MiB` (3.77× GDDR6) → **`736.1 GB/s`** at `96 MiB` → **`377.9 GB/s`** cold GDDR6 (`98.4%` of 384 GB/s wire limit) |
| **M1.3** | Wave32 `Q4_G32` GEMV + WDDM batching | **`566.6 GB/s`** hot MALL / **`333.0 GB/s`** cold GDDR6 (`max_abs_err = 0.0` vs FP64); 1 batched DX12 list cuts 48-layer WDDM overhead `2.961 ms → 0.053 ms` |
| **M1.4** | Dual-NVMe → VRAM expert DMA (`2.76 MB` experts) | DirectStorage 1.3.0: **`4.65 GB/s`** · Zero-DLL Win32 `ReadFile` straight into ReBAR `GPU_UPLOAD` VRAM: **`4.59 GB/s`** (`0.60 ms/expert`) |
| **M2** | Concurrent DX12 + AVX2 Split-Plane (real Layer 0) | **`10.3 tok/s`** (`11.0 tok/s` fused) — **+31%** over GPU-only ReBAR upload; `0%` DDR4 slowdown under active GPU dispatches |
| **M3** | 48-layer orchestration & GPU clock-ramp finding | Discovered a **`4.36×` GPU idle-ramp penalty** between split-plane layers; 2-stream interleave recovers **`16.15 tok/s`** aggregate (`2.86×` solo, bit-identical) |
| **M4** | 17-layer (`0–16`) real-weight shootout (`409` prompt / `64` decode tok, incremental KV/GDN/PLE) | **Q4:** `5.43 ± 0.14 tok/s` (`26.93 GB`) · **D1:** `5.31 ± 0.14 tok/s` (`25.61 GB`, `-2.05%`) · **Q3:** `4.68 ± 0.20 tok/s` (`21.58 GB`, `-13.78%`, failed `2×` L3_QSA error guardrail) |
| **M4 (48L)** | **48-layer First Light** (`store_d1`, `69.74 GB`, `max_seq=512`, `max_tokens=32`, `temp=0`) | Coherent full-model output (`"Paris"`) · **`1.43 tok/s`** decode · **`22.01 s`** TTFT · **`16.61 s`** load · **`5,195 MiB`** VRAM (`15.7 MiB` shared) · **`24.2 GiB`** host WS |

Full milestone telemetry, adversarial code reviews, and raw JSON artifacts live in [`reports/ENGINEERING_LOG_M1_M4.md`](reports/ENGINEERING_LOG_M1_M4.md), [`reports/`](reports/), and [`specs/TAYLORMADE-QUANT-001/`](specs/TAYLORMADE-QUANT-001/).

---

## Architecture at a Glance

- **Zero hardcoded model dimensions (Invariant I1):** Every tensor shape and quant role comes from `specs/*.model_spec.json`, never literals in kernels or packers.
- **Memory-mapped per-layer `.n22` stores:** Read-only OS file mappings (`src/pack/n22_stream.{h,cpp}`) with FNV-1a verification and `--complete --map` header certification so partial packs cannot masquerade as whole layers.
- **Row-addressed `.pler` PLE store:** Flattens the 128-shard, 102.4 GB n-gram table into direct 320-byte row gathers (~5 KB/token).
- **Split-plane execution:** Dense projections, GDN/QSA attention, routers, and hot experts run in DirectX 12 Wave32 compute shaders (`shaders/`); warm/cold routed experts execute concurrently on AVX2 CPU worker threads (`src/core/cpu_avx2_worker.cpp`).
- **Bit-exact incremental server (`n22_serve.exe`):** Serves `/health`, `/v1/models`, and `/v1/chat/completions` (JSON + UTF-8-safe SSE) with incremental KV/GDN/PLE prefix continuation verified bit-identical against fresh full prefills.

---

## Build on Windows 11

**Requirements:** VS 2022 Build Tools (`cl.exe`), CMake 3.25+, Ninja, Windows 11 SDK (`dxc.exe`), and an AMD DX12 GPU (Shader Model 6.6+, Wave32).

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1
```

### Quick Smoke Checks (No Model Download Required)

```powershell
.\build\n22_probe.exe        reports\m1_1_device_probe.json
.\build\n22_m12_cache.exe    reports\m1_2_cache_sweep.json
.\build\n22_m13_gemv.exe     reports\m1_3_gemv_bench.json
.\build\n22_graph_canary.exe reports\m3_10_graph.json 16
.\build\n22_serve.exe 8199 --graph
```

### Serving a Built `.n22` Store

```powershell
.\build\n22_serve.exe 8199 --graph `
  --store-dir D:\taylormade_m4\store_d1 `
  --spec specs\qwen38_flash_next.model_spec.json `
  --ple D:\taylormade_m4\store\ple.pler `
  --max-tokens 128 --max-seq 512
```

---

## Windows 11 Security & Practical Setup Notes

Running locally compiled C++20/DX12 binaries and packing multi-hundred-gigabyte stores on native Windows 11 runs into a few OS guardrails worth knowing up front:

- **Smart App Control (`SAC`):** Windows 11 Smart App Control blocks locally compiled unsigned `.exe` and `.dll` binaries (`WinError 4551`). SAC must be OFF (`VerifiedAndReputablePolicyState = 0`) to build and run `n22_*.exe` reliably.
- **Windows Defender Exclusions:** Real-time AV scanning will chew CPU and slow down multi-GB shard packing and `.n22` reads. In an elevated PowerShell, exclude your `build\` directory and your store directory (for example `D:\taylormade_m4`):
  ```powershell
  Add-MpPreference -ExclusionPath "C:\path\to\6700XT.cpp\build", "D:\taylormade_m4"
  ```
- **UAC / Admin Privileges:** Compiling (`build.ps1`), packing (`n22_pack_*`), and serving (`n22_serve.exe`) all run under a standard non-admin account. UAC elevation is only needed once if you add the Defender exclusions above.
- **Remote Desktop (RDP) GPU Order:** Under Windows RDP, DXGI adapter `#0` is `Microsoft Basic Render Driver` (`0x1414:0x008C`). `6700XT.cpp` scans adapters and locks onto the hardware AMD RX 6700 XT (`0x1002:0x73DF`).

---

## Model Sources & Credits

- **[`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** (Alibaba Qwen team): Target 360 GB BF16 `qwen4_exp` checkpoint, `tokenizer.json`, and 102.4 GB PLE n-gram table. No model weights are bundled in this repository; weights stay under Qwen's upstream license and terms and are downloaded directly from Hugging Face (optional `HF_TOKEN` speeds up pulls).
- **`transformers/models/qwen4_exp/modeling_qwen4_exp.py`:** Upstream reference implementation used to verify the 16-head PLE n-gram hashing, `layer_multipliers`, and dilated conv layer math.
- **`Microsoft.Direct3D.DirectStorage` 1.3.0:** Optional NuGet dependency used only for the M1.4 DirectStorage DMA benchmark (`n22_m14_io.exe`, not bundled). The zero-DLL Win32 ReBAR I/O path requires no extra SDK.

---

## Related 6700 XT Projects

- [6700XT-Afterburner](https://github.com/6700xtdude-gif/6700XT-Afterburner) — Speculative decoding & Infinity Cache experiments (Vulkan)
- [rx6700xt-bench-dashboard](https://github.com/6700xtdude-gif/rx6700xt-bench-dashboard) — Live 4 Hz ADL2/WDDM oscilloscope + benchmark cockpit
- [6700xt-knowledge](https://github.com/6700xtdude-gif/6700xt-knowledge) — Source-cited RX 6700 XT local LLM knowledge base

---

## License & Transparency

**MIT License** — see [`LICENSE`](LICENSE).

Open source, free for anyone to use for any reason. Just think of **`6700XT`** when you download it.

*Built with AI-assisted coding and verified directly on native Windows 11 RX 6700 XT hardware (`seed = 6700`); every reported figure traces to a committed raw artifact.*
