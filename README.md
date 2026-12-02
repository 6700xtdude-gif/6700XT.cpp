![6700XT.cpp on AMD Radeon RX 6700 XT](assets/6700xt_cpp_banner.png)

# 6700XT.cpp

**A clean-slate C++20 + DirectX 12 + AVX2 inference engine built natively on Windows 11 to run giant 360 GB-scale Mixture-of-Experts models on a 2021 12 GB AMD Radeon RX 6700 XT (`gfx1031` / Navi 22).**

No PyTorch. No CUDA. No Linux dual-boot or ROCm runtime required. Just hand-written DirectX 12 HLSL compute shaders (`Wave32`), AVX2 CPU workers, custom memory-mapped weight stores, and an OpenAI-compatible HTTP/SSE server (`n22_serve.exe`).

> **Why build a whole new engine?** Tools like `llama.cpp` are fantastic for models that fit in VRAM or simple splits (like our [Inkling 2 Mini](https://github.com/6700xtdude-gif/Inkling-6700XT) guide). `6700XT.cpp` tackles a different problem: what does it take to run **`Qwen3.8-Flash-Next`** (`360 GB` raw 16-bit weights, `48` layers, `512` experts per layer, `102.4 GB` n-gram table) on a 5-year-old `12 GB` gaming card + `64 GB` DDR4—and squeeze every drop of silicon bandwidth out of Navi 22?
>
> *(And while the binary/store format `.n22` was built first around Navi 22 / RX 6700 XT, expanding into a broader `navi22.cpp` for RX 6700 / 6750 XT cards is wide open.)*

---

## Plain-English Glossary (How This Engine Works)

New to low-level inference engines? Here is what the five core pieces actually do:

| Term | Plain-English Meaning |
| :--- | :--- |
| **DirectX 12 Wave32 Shaders** | Custom GPU math programs written directly for Windows 11's native graphics driver and RDNA 2's 32-lane compute groups—skipping heavy ML frameworks altogether. |
| **Split-Plane GPU + CPU Execution** | Dividing each layer's work in parallel: the **6700 XT** crunches dense attention math and the hottest experts in fast `12 GB` GDDR6, while the **CPU (`AVX2`)** simultaneously processes the remaining experts sitting in `64 GB` DDR4 system RAM. |
| **`.n22` & `.pler` Weight Stores** | Instead of loading one giant 360 GB file, we pack the model into pre-verified per-layer `.n22` files (`69.74 GB` total for all 48 layers) plus a flat `.pler` lookup table for the `102.4 GB` n-gram table—so each word only reads **`~5 KB`** from disk instead of scanning gigabytes. |
| **Routing-Ranked Residency (`k=40`)** | Tracking which of the `512` experts per layer actually get picked most often in real chats and pinning those top `40` per layer inside fast VRAM (`9,704 MiB` dedicated), rather than keeping the first `40` by ID number. |
| **One-Draft Speculation (`--speculate`)** | Using the model's built-in 1-layer mini predictor (`7.2×` faster than the full 48 layers) to guess the next token ahead of time, then checking both tokens together in a staggered wavefront. |

---

## Target Rig & Current Status (Milestone 5)

- **Reference Rig:** AMD Radeon RX 6700 XT 12 GB (PowerColor Fighter, ReBAR on), Ryzen 5 5600 (6C/12T), `64 GB` DDR4-3200, dual PCIe 3.0 x4 NVMe SSDs, Windows 11 Pro.
- **Target Model:** `Qwen/Qwen3.8-Flash-Next` (`qwen4_exp` 48-layer MoE: `36` GDN linear-attention + `12` QSA sparse-attention layers, `512` routed experts top-10, 4-stream hyper-connections, `102.4 GB` PLE n-gram table; `360 GB` raw BF16).
- **Where the Build Stands (M1–M5 Complete):**
  - **M1–M4:** Hardware probes, DX12 + AVX2 layer kernels, tokenizer (`104/104` exact match), OpenAI SSE server (`n22_serve.exe`), and verified `.n22` / `.pler` packers are complete (`seed = 6700`).
  - **48-Layer First Light:** Loaded the entire `69.74 GB` (`64.95 GiB`, `50,222` records, `48/48` layers + `102.4 GB` PLE row store) on the 12 GB card in `16.61 s` (`5,195 MiB` VRAM + `15.73 MiB` shared) and generated coherent full-model text (`"Paris"`).
  - **M5 Optimizations:** Added routing-ranked expert residency (**`1.67×`** faster decode at `k=40`), one-draft speculative decoding (**`1.20×`** at `84.6%` acceptance), and batched prompt prefill (**`2.03×`**, bit-identical).

---

## Verified Hardware & Engine Benchmarks (`Observed`, `seed = 6700`)

Before touching any test, we lock the random seed to `6700`, keep greedy runs at `temp = 0`, and check math accuracy against 64-bit references. Every figure below traces to committed logs and JSON artifacts in [`reports/`](reports/) and [`specs/TAYLORMADE-QUANT-001/`](specs/TAYLORMADE-QUANT-001/).

| Milestone | What Was Measured | Result on RX 6700 XT + Ryzen 5 5600 |
| :--- | :--- | :--- |
| **M1.2** | `96 MB` Infinity Cache (MALL) bandwidth cliff | **`1,425.8 GB/s`** at `48–64 MiB` (`3.77×` GDDR6) -> **`736.1 GB/s`** at `96 MiB` -> **`377.9 GB/s`** cold GDDR6 (`98.4%` of `384 GB/s` wire limit) |
| **M1.3** | Wave32 `Q4_G32` GEMV + DX12 command batching | **`566.6 GB/s`** hot cache / **`333.0 GB/s`** cold GDDR6 (`0.0` error vs FP64); batching 48 layers into 1 list cuts Windows driver overhead `2.961 ms -> 0.053 ms` |
| **M1.4** | Dual-NVMe -> VRAM expert streaming (`2.76 MB` experts) | DirectStorage 1.3.0: **`4.65 GB/s`** · Zero-DLL Win32 `ReadFile` straight into ReBAR `GPU_UPLOAD` VRAM: **`4.59 GB/s`** (`0.60 ms/expert`) |
| **M2** | Concurrent DX12 + AVX2 Split-Plane (real Layer 0) | **`10.3 tok/s`** (`11.0 tok/s` fused) — **`+31%`** over GPU-only ReBAR upload; `0%` DDR4 slowdown during active GPU shaders |
| **M3** | 48-layer orchestration & GPU idle-ramp penalty | Found a **`4.36×` GPU power-ramp penalty** between split-plane layers; 2-stream interleaving hits **`16.15 tok/s`** aggregate (`2.86×` solo, bit-identical) |
| **M4 (17L)** | 17-layer (`0–16`) real-weight quant shootout (`409` prompt / `64` decode tok) | **Q4:** `5.43 ± 0.14 tok/s` (`26.93 GB`) · **D1 (Q4/Q3 mix):** `5.31 ± 0.14 tok/s` (`25.61 GB`, `-2.05%`) · **Q3:** `4.68 ± 0.20 tok/s` (`21.58 GB`, `-13.78%` due to split bit-plane unpacking; failed `2×` error check) |
| **M4 (48L)** | **Full 48-layer First Light** (`store_d1`, `69.74 GB`, `max_seq=512`, `temp=0`) | Coherent full-model output (`"Paris"`) · **`1.43 tok/s`** decode · **`22.01 s`** first token · **`16.61 s`** load · **`5,195 MiB`** VRAM (`15.7 MiB` shared) |
| **M5** | Routing-ranked VRAM residency (`k=40`, 10 held-out prompts) | **`138.7 ms/token`** vs `231.9 ms` (`1.67×` faster) · `9,704 MiB` dedicated VRAM · generated tokens bit-identical |
| **M5** | One-draft speculative decode (`--speculate`, `temp=0`) | **`144.6 ms/token`** vs `174.0 ms` (`1.20×` faster) · **`84.6%`** draft acceptance · two-token wavefront costs `0.70×` of two sequential passes |
| **M5** | Batched prompt prefill (`PrefillBatched`, chunk 4) | **`8.56 tok/s`** vs `4.21 tok/s` (**`2.03×`** faster) · bit-identical logits and state |

Full milestone write-ups: [`reports/ENGINEERING_LOG_M1_M4.md`](reports/ENGINEERING_LOG_M1_M4.md) · [`reports/M4_ROUTING_RESIDENCY_2026-11-28.md`](reports/M4_ROUTING_RESIDENCY_2026-11-28.md) · [`reports/WAVEFRONT_VERIFY_2026-11-28.md`](reports/WAVEFRONT_VERIFY_2026-11-28.md) · [`reports/PREFILL_BATCH_AND_SERVE_FIX_2026-11-28.md`](reports/PREFILL_BATCH_AND_SERVE_FIX_2026-11-28.md) · [`reports/GEMM_M4_PROBE_2026-11-28.md`](reports/GEMM_M4_PROBE_2026-11-28.md).

---

## Architecture Highlights

- **Zero hardcoded model dimensions:** Every tensor shape and quant role is loaded from `specs/*.model_spec.json`—zero model literals inside [`shaders/`](shaders/) or packers.
- **Memory-mapped per-layer `.n22` stores:** Read-only OS file mappings ([`src/pack/n22_stream.h`](src/pack/n22_stream.h)) with FNV-1a checksums and `--complete --map` header certification so partial packs can't silently pass as complete layers.
- **Row-addressed `.pler` n-gram table:** Flattens the 128-shard, `102.4 GB` PLE table into direct 320-byte row gathers (`~5 KB/token`).
- **Concurrent DX12 + AVX2 split-plane:** Dense projections, attention, routers, and hot experts execute in DX12 Wave32 shaders; warm/cold experts run simultaneously on AVX2 CPU threads ([`src/core/cpu_avx2_worker.cpp`](src/core/cpu_avx2_worker.cpp)).
- **Wavefront speculation + free rollback:** Token `k` runs one layer behind token `k-1`, overlapping the next token's dense math with the current token's experts; lightweight per-boundary snapshots make rejected drafts free to discard.
- **Bit-exact incremental server (`n22_serve.exe`):** Serves `/health`, `/v1/models`, and `/v1/chat/completions` (JSON + UTF-8-safe SSE) with incremental context continuation verified bit-identical to fresh full prefills.

---

## Build & Run on Windows 11

**Requirements:** VS 2022 Build Tools (`cl.exe`), CMake 3.25+, Ninja, Windows 11 SDK (`dxc.exe`), and an AMD DX12 GPU (Shader Model 6.6+, Wave32).

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1
```

### Quick Hardware & Graph Smoke Checks (No Model Download Required)

```powershell
.\build\n22_probe.exe        reports\m1_1_device_probe.json
.\build\n22_m12_cache.exe    reports\m1_2_cache_sweep.json
.\build\n22_m13_gemv.exe     reports\m1_3_gemv_bench.json
.\build\n22_graph_canary.exe reports\m3_10_graph.json 16
.\build\n22_serve.exe 8199 --graph
```

### Serving a Built `.n22` Store

```powershell
.\build\n22_serve.exe 8199 --graph --speculate `
  --store-dir D:\taylormade_m4\store_d1 `
  --spec specs\qwen38_flash_next.model_spec.json `
  --ple D:\taylormade_m4\store\ple.pler `
  --hot-file specs\hot_calibration\hot_sets_corpus_k48.txt --hot-experts 40 `
  --max-tokens 128 --max-seq 512
```

- `--hot-file` + `--hot-experts N` pin the `N` most-used experts per layer in VRAM (`k=40` uses `9,704 MiB` dedicated; lower to `32` or `24` for extra Windows headroom). Build your own list from real prompts with `n22_routing_hist.exe`, or use the included 48-prompt set in [`specs/hot_calibration/hot_sets_corpus_k48.txt`](specs/hot_calibration/hot_sets_corpus_k48.txt).
- `--speculate` enables one-draft MTP speculation on greedy requests (`temperature <= 0`); `/health` reports live `speculation`, `spec_reason`, and `last_temperature` status.
- Prompt prefill batches 4 tokens at a time automatically (`~2×` faster, bit-identical).

### Reproducing the M5 Numbers

```powershell
# 1. Hot-set calibration from session prompts
uv run --no-project python scripts\build_hot_prompts.py
.\build\n22_routing_hist.exe D:\taylormade_m4\store_d1 specs\qwen38_flash_next.model_spec.json `
  D:\taylormade_m4\store\ple.pler tokenizer 6 reports\routing.json `
  specs\hot_calibration\prompts_calib.txt 48 48 48

# 2. Residency A/B (warm pass 2 is the comparable one)
.\build\n22_hot_bench.exe D:\taylormade_m4\store_d1 specs\qwen38_flash_next.model_spec.json `
  D:\taylormade_m4\store\ple.pler tokenizer `
  reports\routing_hot48.txt 40 16 2 reports\hot_bench.json

# 3. Wavefront + batched-prefill parity and cost
.\build\n22_pair_probe.exe D:\taylormade_m4\store_d1 specs\qwen38_flash_next.model_spec.json `
  D:\taylormade_m4\store\ple.pler tokenizer specs\hot_calibration\hot_sets_corpus_k48.txt 40 2
```

---

## Windows 11 Practical Setup Notes

- **Smart App Control (`SAC`):** Windows 11 Smart App Control blocks locally compiled unsigned `.exe` and `.dll` files (`WinError 4551`). SAC must be OFF (`VerifiedAndReputablePolicyState = 0`) to build and run `n22_*.exe` reliably.
- **Windows Defender Exclusions:** Real-time AV scanning slows down multi-GB packing and `.n22` reads. In an elevated PowerShell, exclude your `build\` and store directories:
  ```powershell
  Add-MpPreference -ExclusionPath "C:\path\to\6700XT.cpp\build", "D:\taylormade_m4"
  ```
- **No Admin Needed Day-to-Day:** Building (`build.ps1`), packing, and serving (`n22_serve.exe`) all run as a normal user once exclusions are set.
- **Remote Desktop (RDP) Adapter Order:** Under RDP, Windows lists `Microsoft Basic Render Driver` (`0x1414:0x008C`) as adapter `#0`. `6700XT.cpp` scans adapters and locks onto the physical AMD RX 6700 XT (`0x1002:0x73DF`).

---

## Model Sources & Credits

- **[`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** (Alibaba Qwen team): Target `360 GB` BF16 `qwen4_exp` checkpoint, `tokenizer.json`, and `102.4 GB` PLE n-gram table. No model weights are bundled in this repo; weights stay under Qwen's upstream license.
- **`transformers/models/qwen4_exp/modeling_qwen4_exp.py`:** Reference model math used to verify 16-head PLE hashing, `layer_multipliers`, and dilated conv state.
- **`Microsoft.Direct3D.DirectStorage` 1.3.0:** Optional NuGet package used only for the M1.4 DirectStorage DMA benchmark (`n22_m14_io.exe`). The zero-DLL Win32 ReBAR I/O path needs no extra SDK.

---

## The RX 6700 XT Local AI Suite

- **[6700xt-knowledge](https://github.com/6700xtdude-gif/6700xt-knowledge)** — The front-door field manual for running local LLMs on an RX 6700 XT on Windows 11
- **[Inkling-6700XT](https://github.com/6700xtdude-gif/Inkling-6700XT)** — Running Thinking Machines Lab's 26.5B looped MoE at 32K context (`14–19.4 tok/s`) on standard `llama.cpp`
- **[6700XT-Afterburner](https://github.com/6700xtdude-gif/6700XT-Afterburner)** — Speculative decoding up to `95.3 tok/s` (`+32.5%`) & Infinity Cache negative results
- **[rx6700xt-bench-dashboard](https://github.com/6700xtdude-gif/rx6700xt-bench-dashboard)** — Live 4 Hz Windows GPU oscilloscope & benchmark cockpit (`Troglodyte` + `NeckBeard`)
- **[6700XT.cpp](https://github.com/6700xtdude-gif/6700XT.cpp)** — Custom C++20 + DirectX 12 + AVX2 engine for 360 GB-class MoEs *(this repo)*

---

## License & Transparency

**MIT License** — see [`LICENSE`](LICENSE).

Open source, free for anyone to use for any reason. Just think of **`6700XT`** when you download it.

*Built with AI-assisted coding and verified directly on native Windows 11 RX 6700 XT hardware (`seed = 6700`); every reported figure traces to a committed raw artifact.*
