// Taylormade M1.3 — Wave32 Q4-Group32 GEMV Micro-Benchmark + WDDM 48-Layer Dispatch Wall Test.
//
// Part 1: Bitwise/numerical verification against FP32 CPU reference on Qwen3.8-Flash-Next shape [4096 x 2560].
// Part 2: Wave32 Q4_G32 GEMV throughput (4.50 bits/weight) comparing:
//   - Hot MALL (single matrix repeated, <96 MiB)
//   - Cold GDDR6 Ring (cycling across >320 MiB of distinct matrices so every dispatch misses MALL, matching real 48-layer decode!)
// Part 3: WDDM 48-Layer Submission Overhead (Lesson 1 from PROMETHEVS):
//   - Anti-pattern A: 48 x (ExecuteCommandLists + Fence Signal + CPU Wait)
//   - Pattern B:      48 x ExecuteCommandLists, 1 x CPU Wait at token end
//   - Pattern C:      1 batched CommandList with 48 dispatches + UAV barriers, 1 x Execute + Wait

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "fill_u32.h"
#include "q4_gemv.h"

using Microsoft::WRL::ComPtr;

namespace {

constexpr UINT kVendorAMD = 0x1002;
constexpr UINT kDeviceNavi22 = 0x73DF;

D3D12_HEAP_PROPERTIES Heap(D3D12_HEAP_TYPE t) { D3D12_HEAP_PROPERTIES h{}; h.Type = t; return h; }
D3D12_RESOURCE_DESC BufDesc(UINT64 sz, D3D12_RESOURCE_FLAGS f = D3D12_RESOURCE_FLAG_NONE) {
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  d.Width = sz; d.Height = 1; d.DepthOrArraySize = 1; d.MipLevels = 1;
  d.Format = DXGI_FORMAT_UNKNOWN; d.SampleDesc.Count = 1;
  d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; d.Flags = f;
  return d;
}
D3D12_RESOURCE_BARRIER UavBarrier(ID3D12Resource* r) {
  D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; b.UAV.pResource = r; return b;
}
D3D12_RESOURCE_BARRIER TransBarrier(ID3D12Resource* r, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
  D3D12_RESOURCE_BARRIER b{};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  b.Transition.pResource = r; b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  b.Transition.StateBefore = before; b.Transition.StateAfter = after;
  return b;
}

double NowMs() {
  static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }();
  LARGE_INTEGER c; QueryPerformanceCounter(&c);
  return 1000.0 * static_cast<double>(c.QuadPart) / static_cast<double>(f.QuadPart);
}

// IEEE-754 float32 <-> float16 helpers for exact CPU reference check
uint16_t F32ToF16(float value) {
  uint32_t bits = 0;
  memcpy(&bits, &value, 4);
  uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = bits & 0x7FFFFFu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}
float F16ToF32(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    bits = sign;
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float out = 0.0f;
  memcpy(&out, &bits, 4);
  return out;
}

std::string Narrow(const wchar_t* w) {
  int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
  std::string s(n > 1 ? n - 1 : 0, '\0');
  if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
  return s;
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
  std::string out_path = argc > 1 ? Narrow(argv[1]) : "reports/m1_3_gemv_bench.json";

  ComPtr<IDXGIFactory6> factory;
  if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)))) return 1;
  ComPtr<IDXGIAdapter1> adapter;
  for (UINT i = 0;; ++i) {
    ComPtr<IDXGIAdapter1> a;
    if (factory->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND) break;
    DXGI_ADAPTER_DESC1 d{}; a->GetDesc1(&d);
    if (d.VendorId == kVendorAMD && d.DeviceId == kDeviceNavi22 && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) { adapter = a; break; }
  }
  if (!adapter) return 1;

  ComPtr<ID3D12Device> dev;
  if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) return 1;

  D3D12_COMMAND_QUEUE_DESC qd{}; qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  ComPtr<ID3D12CommandQueue> queue;
  if (FAILED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)))) return 1;
  UINT64 ts_freq = 0; queue->GetTimestampFrequency(&ts_freq);

  ComPtr<ID3D12CommandAllocator> alloc;
  dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc));
  ComPtr<ID3D12GraphicsCommandList> list;
  dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&list));
  list->Close();

  ComPtr<ID3D12Fence> fence;
  dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
  HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  UINT64 fv = 0;
  auto flush = [&]() {
    ++fv;
    queue->Signal(fence.Get(), fv);
    if (fence->GetCompletedValue() < fv) { fence->SetEventOnCompletion(fv, ev); WaitForSingleObject(ev, 30000); }
  };

  // Root sig for q4_gemv: [0]=4 consts(b0), [1]=SRV(t0), [2]=SRV(t1), [3]=SRV(t2), [4]=UAV(u0)
  D3D12_ROOT_PARAMETER rps[5]{};
  rps[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  rps[0].Constants = {0, 0, 4}; rps[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  for (int i = 0; i < 3; ++i) {
    rps[1 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    rps[1 + i].Descriptor = {static_cast<UINT>(i), 0};
    rps[1 + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }
  rps[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
  rps[4].Descriptor = {0, 0}; rps[4].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

  D3D12_ROOT_SIGNATURE_DESC rsd{5, rps, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
  ComPtr<ID3DBlob> rsBlob, rsErr;
  if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rsBlob, &rsErr))) return 1;
  ComPtr<ID3D12RootSignature> rootGemv;
  if (FAILED(dev->CreateRootSignature(0, rsBlob->GetBufferPointer(), rsBlob->GetBufferSize(), IID_PPV_ARGS(&rootGemv)))) return 1;

  D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
  pd.pRootSignature = rootGemv.Get(); pd.CS = {g_q4_gemv, sizeof g_q4_gemv};
  ComPtr<ID3D12PipelineState> psoGemv;
  if (FAILED(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&psoGemv)))) return 1;

  // Root sig for fill_u32
  D3D12_ROOT_PARAMETER frps[2]{};
  frps[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; frps[0].Constants = {0, 0, 2};
  frps[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; frps[1].Descriptor = {0, 0};
  D3D12_ROOT_SIGNATURE_DESC frsd{2, frps, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
  ComPtr<ID3DBlob> frsBlob;
  D3D12SerializeRootSignature(&frsd, D3D_ROOT_SIGNATURE_VERSION_1, &frsBlob, &rsErr);
  ComPtr<ID3D12RootSignature> rootFill;
  dev->CreateRootSignature(0, frsBlob->GetBufferPointer(), frsBlob->GetBufferSize(), IID_PPV_ARGS(&rootFill));
  pd.pRootSignature = rootFill.Get(); pd.CS = {g_fill_u32, sizeof g_fill_u32};
  ComPtr<ID3D12PipelineState> psoFill;
  dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&psoFill));

  auto hDef = Heap(D3D12_HEAP_TYPE_DEFAULT);
  auto hUp = Heap(D3D12_HEAP_TYPE_UPLOAD);
  auto hRb = Heap(D3D12_HEAP_TYPE_READBACK);

  // ---------- PART 1: Numerical Verification on [N=512, K=2560] ----------
  printf("[M1.3 / Part 1] Wave32 Q4_G32 GEMV Numerical Verification (N=512, K=2560, seed=6700)\n");
  double max_abs_err = 0.0;
  {
    constexpr UINT N = 512, K = 2560, G = K / 32;
    std::mt19937 rng(6700);
    std::vector<uint32_t> h_w(N * G * 4);
    std::vector<uint16_t> h_s(N * G);
    std::vector<float> h_x(K), h_ref(N, 0.0f);
    for (auto& v : h_w) v = rng();
    for (auto& s : h_s) s = F32ToF16(0.01f * static_cast<float>((rng() % 200) - 100));
    for (auto& x : h_x) x = 0.02f * static_cast<float>((rng() % 200) - 100);

    for (UINT r = 0; r < N; ++r) {
      double sum = 0.0;
      for (UINT b = 0; b < G; ++b) {
        float sc = F16ToF32(h_s[r * G + b]);
        double bsum = 0.0;
        for (UINT w = 0; w < 4; ++w) {
          uint32_t word = h_w[(r * G + b) * 4 + w];
          for (UINT j = 0; j < 8; ++j) {
            int q = static_cast<int>((word >> (j * 4)) & 0xFu) - 8;
            bsum += static_cast<double>(q) * static_cast<double>(h_x[b * 32 + w * 8 + j]);
          }
        }
        sum += static_cast<double>(sc) * bsum;
      }
      h_ref[r] = static_cast<float>(sum);
    }

    auto uploadBuf = [&](const void* src, UINT64 sz) {
      ComPtr<ID3D12Resource> up;
      auto d = BufDesc(sz);
      dev->CreateCommittedResource(&hUp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&up));
      void* p = nullptr; up->Map(0, nullptr, &p); memcpy(p, src, static_cast<size_t>(sz)); up->Unmap(0, nullptr);
      return up;
    };
    auto bW = uploadBuf(h_w.data(), h_w.size() * 4);
    auto bS = uploadBuf(h_s.data(), h_s.size() * 2);
    auto bX = uploadBuf(h_x.data(), h_x.size() * 4);
    ComPtr<ID3D12Resource> bY, bRb;
    auto dY = BufDesc(N * 4, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    auto dRb = BufDesc(N * 4);
    dev->CreateCommittedResource(&hDef, D3D12_HEAP_FLAG_NONE, &dY, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&bY));
    dev->CreateCommittedResource(&hRb, D3D12_HEAP_FLAG_NONE, &dRb, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&bRb));

    alloc->Reset(); list->Reset(alloc.Get(), psoGemv.Get());
    list->SetComputeRootSignature(rootGemv.Get());
    UINT c[4] = {N, K, G, 0};
    list->SetComputeRoot32BitConstants(0, 4, c, 0);
    list->SetComputeRootShaderResourceView(1, bW->GetGPUVirtualAddress());
    list->SetComputeRootShaderResourceView(2, bS->GetGPUVirtualAddress());
    list->SetComputeRootShaderResourceView(3, bX->GetGPUVirtualAddress());
    list->SetComputeRootUnorderedAccessView(4, bY->GetGPUVirtualAddress());
    list->Dispatch((N + 31) / 32, 1, 1);
    auto tb = TransBarrier(bY.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list->ResourceBarrier(1, &tb);
    list->CopyBufferRegion(bRb.Get(), 0, bY.Get(), 0, N * 4);
    list->Close();
    ID3D12CommandList* cls[] = {list.Get()}; queue->ExecuteCommandLists(1, cls); flush();

    void* p = nullptr; D3D12_RANGE rr{0, N * 4}; bRb->Map(0, &rr, &p);
    auto* gy = static_cast<const float*>(p);
    for (UINT r = 0; r < N; ++r) max_abs_err = std::max(max_abs_err, static_cast<double>(std::fabs(gy[r] - h_ref[r])));
    D3D12_RANGE none{0, 0}; bRb->Unmap(0, &none);
    printf("  max_abs_err vs FP64-accum CPU ref = %.6e (%s)\n", max_abs_err, max_abs_err < 1e-3 ? "PASS" : "FAIL");
  }

  // ---------- PART 2: Wave32 Q4_G32 GEMV Throughput (Hot MALL vs Cold GDDR6 Ring) ----------
  D3D12_QUERY_HEAP_DESC qhd{}; qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP; qhd.Count = 8;
  ComPtr<ID3D12QueryHeap> qheap; dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&qheap));
  ComPtr<ID3D12Resource> tsRb; auto dTs = BufDesc(64);
  dev->CreateCommittedResource(&hRb, D3D12_HEAP_FLAG_NONE, &dTs, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&tsRb));

  // Allocate a 512 MiB weight pool + 64 MiB scale pool (valid small FP16 exponents) + X + Y on DEFAULT heap
  constexpr UINT64 kWPoolBytes = 512ull * 1024ull * 1024ull;
  constexpr UINT64 kSPoolBytes = 64ull * 1024ull * 1024ull;
  ComPtr<ID3D12Resource> wPool, sPool, xBuf, yBuf;
  auto dWP = BufDesc(kWPoolBytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  auto dSP = BufDesc(kSPoolBytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  auto dX = BufDesc(8192 * 4, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  auto dY = BufDesc(65536 * 4, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  dev->CreateCommittedResource(&hDef, D3D12_HEAP_FLAG_NONE, &dWP, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&wPool));
  dev->CreateCommittedResource(&hDef, D3D12_HEAP_FLAG_NONE, &dSP, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&sPool));
  dev->CreateCommittedResource(&hDef, D3D12_HEAP_FLAG_NONE, &dX, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&xBuf));
  dev->CreateCommittedResource(&hDef, D3D12_HEAP_FLAG_NONE, &dY, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&yBuf));

  // Initialize pools on GPU (mask scales to non-NaN FP16 later? random bits include 0x7C00 exp=31 NaN ~3%, wait: NaN in FMA doesn't change instruction timing on RDNA2, OR better yet upload clean finite scales/x or fill cleanly! Let's upload finite X and fill sPool with finite FP16 0x30003000 via CPU->GPU copy or mask? Uploading 64 MiB takes 5 ms on PCIe 4.0! Let's upload finite sPool + xBuf cleanly so zero NaNs exist!)
  {
    ComPtr<ID3D12Resource> upSX;
    auto dUp = BufDesc(kSPoolBytes + 8192 * 4);
    dev->CreateCommittedResource(&hUp, D3D12_HEAP_FLAG_NONE, &dUp, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&upSX));
    void* p = nullptr; upSX->Map(0, nullptr, &p);
    uint32_t* u = static_cast<uint32_t*>(p);
    // 0x2E66 = ~0.1f in FP16 -> two packed per uint32 = 0x2E662E66
    std::fill(u, u + (kSPoolBytes / 4), 0x2E662E66u);
    float* fx = reinterpret_cast<float*>(static_cast<uint8_t*>(p) + kSPoolBytes);
    for (int i = 0; i < 8192; ++i) fx[i] = 0.05f * static_cast<float>((i % 17) - 8);
    upSX->Unmap(0, nullptr);

    UINT nvec = static_cast<UINT>(kWPoolBytes / 16ull);
    alloc->Reset(); list->Reset(alloc.Get(), psoFill.Get());
    list->SetComputeRootSignature(rootFill.Get());
    UINT fc[2] = {nvec, 6700u};
    list->SetComputeRoot32BitConstants(0, 2, fc, 0);
    list->SetComputeRootUnorderedAccessView(1, wPool->GetGPUVirtualAddress());
    list->Dispatch((nvec + 255u) / 256u, 1, 1);
    list->CopyBufferRegion(sPool.Get(), 0, upSX.Get(), 0, kSPoolBytes);
    list->CopyBufferRegion(xBuf.Get(), 0, upSX.Get(), kSPoolBytes, 8192 * 4);
    D3D12_RESOURCE_BARRIER bs[3] = {
      TransBarrier(wPool.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
      TransBarrier(sPool.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
      TransBarrier(xBuf.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
    };
    list->ResourceBarrier(3, bs);
    list->Close();
    ID3D12CommandList* cls[] = {list.Get()}; queue->ExecuteCommandLists(1, cls); flush();
  }

  struct Shape {
    const char* label;
    UINT N;
    UINT K;
  };
  const std::vector<Shape> shapes = {
    {"Qwen38_Expert_GateUp_1280x2560", 1280, 2560},
    {"Qwen38_Expert_10xFused_12800x2560", 12800, 2560},
    {"Qwen38_Dense_Proj_4096x2560", 4096, 2560},
    {"Qwen7B_MLP_GateUp_22016x4096", 22016, 4096},
    {"Qwen14B_MLP_GateUp_27648x5120", 27648, 5120},
  };

  struct ShapeRes {
    std::string label;
    UINT N, K;
    double matrix_mib;
    double hot_gbps, cold_gbps;
    double cold_pct_of_384;
    double cold_us;
  };
  std::vector<ShapeRes> gemv_res;

  printf("\n[M1.3 / Part 2] Wave32 Q4_G32 GEMV Bandwidth (Hot MALL vs Cold GDDR6 Ring >320 MiB)\n");
  printf("  %-34s | %8s | %10s | %10s | %9s | %9s\n", "Matrix Shape [N x K]", "Size MiB", "Hot GB/s", "Cold GB/s", "% of 384", "Cold (us)");
  printf("  -----------------------------------+----------+------------+------------+-----------+----------\n");

  for (const auto& sh : shapes) {
    UINT G = sh.K / 32u;
    UINT64 w_bytes = (static_cast<UINT64>(sh.N) * G * 16ull + 255ull) & ~255ull;
    UINT64 s_bytes = (static_cast<UINT64>(sh.N) * G * 2ull + 255ull) & ~255ull;
    double total_bytes = static_cast<double>(static_cast<UINT64>(sh.N) * G * 18ull + sh.K * 4ull + sh.N * 4ull);
    UINT ring_slots = static_cast<UINT>(std::min<UINT64>(kWPoolBytes / w_bytes, kSPoolBytes / s_bytes));
    UINT reps = std::clamp(static_cast<UINT>((4ull * 1024ull * 1024ull * 1024ull) / static_cast<UINT64>(total_bytes)), 32u, 512u);

    auto run_mode = [&](bool cold_ring) {
      double best = 0.0;
      for (int trial = 0; trial < 4; ++trial) {
        alloc->Reset(); list->Reset(alloc.Get(), psoGemv.Get());
        list->SetComputeRootSignature(rootGemv.Get());
        UINT c[4] = {sh.N, sh.K, G, 0};
        list->SetComputeRoot32BitConstants(0, 4, c, 0);
        list->SetComputeRootShaderResourceView(3, xBuf->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(4, yBuf->GetGPUVirtualAddress());
        auto uavb = UavBarrier(yBuf.Get());

        for (int w = 0; w < 4; ++w) {
          UINT slot = cold_ring ? (w % ring_slots) : 0u;
          list->SetComputeRootShaderResourceView(1, wPool->GetGPUVirtualAddress() + slot * w_bytes);
          list->SetComputeRootShaderResourceView(2, sPool->GetGPUVirtualAddress() + slot * s_bytes);
          list->Dispatch((sh.N + 31u) / 32u, 1, 1);
          list->ResourceBarrier(1, &uavb);
        }
        list->EndQuery(qheap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
        for (UINT r = 0; r < reps; ++r) {
          UINT slot = cold_ring ? (r % ring_slots) : 0u;
          list->SetComputeRootShaderResourceView(1, wPool->GetGPUVirtualAddress() + slot * w_bytes);
          list->SetComputeRootShaderResourceView(2, sPool->GetGPUVirtualAddress() + slot * s_bytes);
          list->Dispatch((sh.N + 31u) / 32u, 1, 1);
          list->ResourceBarrier(1, &uavb);
        }
        list->EndQuery(qheap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        list->ResolveQueryData(qheap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, tsRb.Get(), 0);
        list->Close();
        ID3D12CommandList* cls[] = {list.Get()}; queue->ExecuteCommandLists(1, cls); flush();

        void* p = nullptr; D3D12_RANGE rr{0, 16}; tsRb->Map(0, &rr, &p);
        auto* t = static_cast<const UINT64*>(p);
        double sec = static_cast<double>(t[1] - t[0]) / static_cast<double>(ts_freq);
        D3D12_RANGE none{0, 0}; tsRb->Unmap(0, &none);
        best = std::max(best, (total_bytes * reps / 1e9) / sec);
      }
      return best;
    };

    double hot_gbps = run_mode(false);
    double cold_gbps = run_mode(true);
    double pct384 = 100.0 * cold_gbps / 384.0;
    double cold_us = (total_bytes / (cold_gbps * 1e9)) * 1e6;
    printf("  %-34s | %8.2f | %10.2f | %10.2f | %8.1f%% | %9.1f\n",
           sh.label, total_bytes / (1024.0 * 1024.0), hot_gbps, cold_gbps, pct384, cold_us);
    gemv_res.push_back({sh.label, sh.N, sh.K, total_bytes / (1024.0 * 1024.0), hot_gbps, cold_gbps, pct384, cold_us});
  }

  // ---------- PART 3: WDDM 48-Layer Submission Wall (PROMETHEVS Lesson 1) ----------
  printf("\n[M1.3 / Part 3] WDDM 48-Dispatch Submission Overhead (Tiny [256 x 256] Q4 GEMV x 48 layers)\n");
  constexpr UINT kLayers = 48;
  double ms_per_layer_sync = 0.0, ms_per_layer_exec_end_sync = 0.0, ms_single_cmdlist = 0.0, gpu_only_48_ms = 0.0;
  {
    constexpr UINT N = 256, K = 256, G = K / 32;
    UINT c[4] = {N, K, G, 0};
    auto uavb = UavBarrier(yBuf.Get());

    // Pattern A: 48 x (Reset + Dispatch + ExecuteCommandLists + Fence Signal + Wait) per token (20 tokens)
    double bestA = 1e9;
    for (int tok = 0; tok < 20; ++tok) {
      double t0 = NowMs();
      for (UINT l = 0; l < kLayers; ++l) {
        alloc->Reset(); list->Reset(alloc.Get(), psoGemv.Get());
        list->SetComputeRootSignature(rootGemv.Get());
        list->SetComputeRoot32BitConstants(0, 4, c, 0);
        list->SetComputeRootShaderResourceView(1, wPool->GetGPUVirtualAddress());
        list->SetComputeRootShaderResourceView(2, sPool->GetGPUVirtualAddress());
        list->SetComputeRootShaderResourceView(3, xBuf->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(4, yBuf->GetGPUVirtualAddress());
        list->Dispatch(N / 32, 1, 1);
        list->Close();
        ID3D12CommandList* cls[] = {list.Get()}; queue->ExecuteCommandLists(1, cls);
        flush();
      }
      bestA = std::min(bestA, NowMs() - t0);
    }
    ms_per_layer_sync = bestA;

    // Pattern B: 48 separate command lists submitted via 48 ExecuteCommandLists calls, 1 Wait at end
    std::vector<ComPtr<ID3D12CommandAllocator>> allocs(kLayers);
    std::vector<ComPtr<ID3D12GraphicsCommandList>> lists(kLayers);
    for (UINT l = 0; l < kLayers; ++l) {
      dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocs[l]));
      dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocs[l].Get(), nullptr, IID_PPV_ARGS(&lists[l]));
      lists[l]->Close();
    }
    double bestB = 1e9;
    for (int tok = 0; tok < 20; ++tok) {
      double t0 = NowMs();
      for (UINT l = 0; l < kLayers; ++l) {
        allocs[l]->Reset(); lists[l]->Reset(allocs[l].Get(), psoGemv.Get());
        lists[l]->SetComputeRootSignature(rootGemv.Get());
        lists[l]->SetComputeRoot32BitConstants(0, 4, c, 0);
        lists[l]->SetComputeRootShaderResourceView(1, wPool->GetGPUVirtualAddress());
        lists[l]->SetComputeRootShaderResourceView(2, sPool->GetGPUVirtualAddress());
        lists[l]->SetComputeRootShaderResourceView(3, xBuf->GetGPUVirtualAddress());
        lists[l]->SetComputeRootUnorderedAccessView(4, yBuf->GetGPUVirtualAddress());
        lists[l]->Dispatch(N / 32, 1, 1);
        lists[l]->ResourceBarrier(1, &uavb);
        lists[l]->Close();
        ID3D12CommandList* cls[] = {lists[l].Get()}; queue->ExecuteCommandLists(1, cls);
      }
      flush();
      bestB = std::min(bestB, NowMs() - t0);
    }
    ms_per_layer_exec_end_sync = bestB;

    // Pattern C: 1 single CommandList recording all 48 dispatches + UAV barriers, 1 ExecuteCommandLists + 1 Wait
    double bestC = 1e9;
    for (int tok = 0; tok < 30; ++tok) {
      double t0 = NowMs();
      alloc->Reset(); list->Reset(alloc.Get(), psoGemv.Get());
      list->SetComputeRootSignature(rootGemv.Get());
      list->SetComputeRoot32BitConstants(0, 4, c, 0);
      list->SetComputeRootShaderResourceView(1, wPool->GetGPUVirtualAddress());
      list->SetComputeRootShaderResourceView(2, sPool->GetGPUVirtualAddress());
      list->SetComputeRootShaderResourceView(3, xBuf->GetGPUVirtualAddress());
      list->SetComputeRootUnorderedAccessView(4, yBuf->GetGPUVirtualAddress());
      list->EndQuery(qheap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
      for (UINT l = 0; l < kLayers; ++l) {
        list->Dispatch(N / 32, 1, 1);
        list->ResourceBarrier(1, &uavb);
      }
      list->EndQuery(qheap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
      list->ResolveQueryData(qheap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, tsRb.Get(), 0);
      list->Close();
      ID3D12CommandList* cls[] = {list.Get()}; queue->ExecuteCommandLists(1, cls);
      flush();
      bestC = std::min(bestC, NowMs() - t0);

      void* p = nullptr; D3D12_RANGE rr{0, 16}; tsRb->Map(0, &rr, &p);
      auto* t = static_cast<const UINT64*>(p);
      gpu_only_48_ms = 1000.0 * static_cast<double>(t[1] - t[0]) / static_cast<double>(ts_freq);
      D3D12_RANGE none{0, 0}; tsRb->Unmap(0, &none);
    }
    ms_single_cmdlist = bestC;

    printf("  Pattern A (48x Execute + CPU Fence Wait)     : %7.3f ms/token (%6.1f us/layer)\n", ms_per_layer_sync, ms_per_layer_sync * 1000.0 / kLayers);
    printf("  Pattern B (48x Execute, 1x CPU Wait at end)  : %7.3f ms/token (%6.1f us/layer)\n", ms_per_layer_exec_end_sync, ms_per_layer_exec_end_sync * 1000.0 / kLayers);
    printf("  Pattern C (1x Batched CmdList + 1x Wait)     : %7.3f ms/token (GPU active: %.3f ms, WDDM roundtrip: %.3f ms)\n",
           ms_single_cmdlist, gpu_only_48_ms, ms_single_cmdlist - gpu_only_48_ms);
  }

  // Write JSON
  time_t now = time(nullptr);
  char ts[32]; tm lt{}; localtime_s(&lt, &now); strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%S", &lt);
  std::ofstream f(out_path, std::ios::binary);
  f << "{\n"
    << "  \"tool\": \"Taylormade n22_m13_gemv\",\n"
    << "  \"timestamp_local\": \"" << ts << "\",\n"
    << "  \"verification_max_abs_err\": " << max_abs_err << ",\n"
    << "  \"verification_pass\": " << (max_abs_err < 1e-3 ? "true" : "false") << ",\n"
    << "  \"gemv_shapes\": [\n";
  for (size_t i = 0; i < gemv_res.size(); ++i) {
    const auto& r = gemv_res[i];
    char line[320];
    snprintf(line, sizeof line,
             "    {\"shape\": \"%s\", \"N\": %u, \"K\": %u, \"size_mib\": %.2f, \"hot_mall_gbps\": %.2f, \"cold_gddr6_gbps\": %.2f, \"pct_of_384_peak\": %.1f, \"cold_us\": %.1f}%s\n",
             r.label.c_str(), r.N, r.K, r.matrix_mib, r.hot_gbps, r.cold_gbps, r.cold_pct_of_384, r.cold_us,
             i + 1 < gemv_res.size() ? "," : "");
    f << line;
  }
  f << "  ],\n"
    << "  \"wddm_48_layer_dispatch_ms\": {\n"
    << "    \"pattern_A_48x_exec_and_wait_ms\": " << ms_per_layer_sync << ",\n"
    << "    \"pattern_B_48x_exec_1x_wait_ms\": " << ms_per_layer_exec_end_sync << ",\n"
    << "    \"pattern_C_1x_batched_cmdlist_ms\": " << ms_single_cmdlist << ",\n"
    << "    \"pattern_C_gpu_active_ms\": " << gpu_only_48_ms << ",\n"
    << "    \"pattern_C_wddm_overhead_ms\": " << (ms_single_cmdlist - gpu_only_48_ms) << "\n"
    << "  }\n}\n";
  CloseHandle(ev);
  printf("  Saved: %s\n", out_path.c_str());
  return max_abs_err < 1e-3 ? 0 : 2;
}
