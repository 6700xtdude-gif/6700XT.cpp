# 6700XT Taylormade

A C++20 LLM inference engine with no ML framework underneath, built for the AMD Radeon RX 6700 XT (RDNA 2 / Navi 22 / `gfx1031`).
First backend: Windows 11 + DirectX 12 (HLSL SM 6.6 `[WaveSize(32)]`) + DirectStorage.

## Build

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1
.\build\n22_probe.exe reports\m1_1_device_probe.json
```

Toolchain (observed 2026-11-26): VS 2022 Build Tools 17.14 (MSVC 19.44.35230), CMake 4.4.4, Ninja 1.12.1 (VS-bundled), Windows SDK 10.0.26100, dxc 1.9.2602.17.

## Milestone 1 status

| Stage | What it proves | Status |
|---|---|---|
| M1.1 | DX12 device locked by ID (`0x1002:0x73DF`), feature caps, WDDM residency telemetry, Wave32 actually runs | **PASS** 6/6 gates (`reports/m1_1_device_probe.json`) |
| M1.2 | Infinity Cache bandwidth sweep, 16 MB to 256 MB working set | not started |
| M1.3 | Wave32 Q4 block-dequantize GEMV micro-benchmark | not started |
| M1.4 | DirectStorage DMA queue (NVMe → VRAM) | blocked: DirectStorage SDK not installed |

## M1.1 findings that change the design

- **The VRAM you can reserve is about half the VRAM budget.** WDDM `LOCAL` budget is 11,474 MiB, but `AvailableForReservation` is only 5,865 MiB. Windows can demote anything above the reservation under pressure, so the plan needs a guaranteed tier (≤ ~5.7 GiB) and a best-effort tier (up to the budget).
- **Under RDP, DXGI adapter #0 is `Microsoft Basic Render Driver` (software), not the Remote Display Adapter.** The AMD card sits at #1. Selecting by vendor/device ID is required, and it works.
- **This driver already picks wave32 by default** for a simple compute shader. `[WaveSize(32)]` turns that into a guarantee instead of a change.
- Caps: feature level 12_2, shader model 6.8, wave lanes 32..64, 2,560 total lanes, native 16-bit ops, int64, enhanced barriers, GPU upload heap (ReBAR) supported.
- `Evict`/`MakeResident` on 1 GiB return in ~0.01 ms. That only marks the change; the actual paging happens lazily, so this number is **not** a paging cost.
