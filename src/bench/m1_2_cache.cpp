// Taylormade M1.2 — DX12 Wave32 Multi-Point Infinity Cache (MALL) Bandwidth Sweep (4 MiB .. 512 MiB).
// Falsification test for ENDO `hyp.infinity_cache_draft` and Taylormade KV-in-MALL claim.
// Uses hardware GPU timestamps (100 MHz tick on Navi 22) inside a batched command list.

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <string>
#include <vector>

#include "fill_u32.h"
#include "cache_bw.h"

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
  D3D12_RESOURCE_BARRIER b{};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  b.UAV.pResource = r;
  return b;
}

D3D12_RESOURCE_BARRIER TransBarrier(ID3D12Resource* r, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
  D3D12_RESOURCE_BARRIER b{};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  b.Transition.pResource = r;
  b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  b.Transition.StateBefore = before;
  b.Transition.StateAfter = after;
  return b;
}

std::string Narrow(const wchar_t* w) {
  int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
  std::string s(n > 1 ? n - 1 : 0, '\0');
  if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
  return s;
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
  std::string out_path = argc > 1 ? Narrow(argv[1]) : "reports/m1_2_cache_sweep.json";

  ComPtr<IDXGIFactory6> factory;
  if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)))) return 1;

  ComPtr<IDXGIAdapter1> adapter;
  for (UINT i = 0;; ++i) {
    ComPtr<IDXGIAdapter1> a;
    if (factory->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND) break;
    DXGI_ADAPTER_DESC1 d{}; a->GetDesc1(&d);
    if (d.VendorId == kVendorAMD && d.DeviceId == kDeviceNavi22 && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
      adapter = a;
      break;
    }
  }
  if (!adapter) { fprintf(stderr, "RX 6700 XT (0x1002:0x73DF) not found\n"); return 1; }

  ComPtr<ID3D12Device> dev;
  if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) return 1;

  // Note: TIMESTAMP queries require DIRECT or COMPUTE queue with timestamp support; DIRECT always supports timestamps on WDDM.
  D3D12_COMMAND_QUEUE_DESC qd{};
  qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  ComPtr<ID3D12CommandQueue> queue;
  if (FAILED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)))) return 1;

  UINT64 ts_freq = 0;
  if (FAILED(queue->GetTimestampFrequency(&ts_freq)) || ts_freq == 0) {
    fprintf(stderr, "Timestamp queries unsupported\n");
    return 1;
  }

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
    if (fence->GetCompletedValue() < fv) {
      fence->SetEventOnCompletion(fv, ev);
      WaitForSingleObject(ev, 30000);
    }
  };

  // Root signature: param 0 = 2 root 32-bit constants (b0), param 1 = SRV (t0), param 2 = UAV (u0)
  D3D12_ROOT_PARAMETER rps[3]{};
  rps[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  rps[0].Constants.ShaderRegister = 0;
  rps[0].Constants.Num32BitValues = 2;
  rps[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

  rps[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
  rps[1].Descriptor.ShaderRegister = 0;
  rps[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

  rps[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
  rps[2].Descriptor.ShaderRegister = 0;
  rps[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

  D3D12_ROOT_SIGNATURE_DESC rsd{3, rps, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
  ComPtr<ID3DBlob> rsBlob, rsErr;
  if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rsBlob, &rsErr))) return 1;
  ComPtr<ID3D12RootSignature> root;
  if (FAILED(dev->CreateRootSignature(0, rsBlob->GetBufferPointer(), rsBlob->GetBufferSize(), IID_PPV_ARGS(&root)))) return 1;

  D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
  pd.pRootSignature = root.Get();
  pd.CS = {g_fill_u32, sizeof g_fill_u32};
  ComPtr<ID3D12PipelineState> psoFill;
  if (FAILED(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&psoFill)))) return 1;

  pd.CS = {g_cache_bw, sizeof g_cache_bw};
  ComPtr<ID3D12PipelineState> psoBw;
  if (FAILED(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&psoBw)))) return 1;

  // Allocate one 512 MiB buffer + sink + timestamp query heap + readback
  constexpr UINT64 kMaxMiB = 512;
  constexpr UINT64 kMaxBytes = kMaxMiB * 1024ull * 1024ull;
  auto hDef = Heap(D3D12_HEAP_TYPE_DEFAULT);
  auto hRb = Heap(D3D12_HEAP_TYPE_READBACK);
  auto dSrc = BufDesc(kMaxBytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  auto dSink = BufDesc(256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  auto dTsRb = BufDesc(64);

  ComPtr<ID3D12Resource> srcBuf, sinkBuf, tsRb;
  if (FAILED(dev->CreateCommittedResource(&hDef, D3D12_HEAP_FLAG_NONE, &dSrc, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&srcBuf)))) return 1;
  if (FAILED(dev->CreateCommittedResource(&hDef, D3D12_HEAP_FLAG_NONE, &dSink, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&sinkBuf)))) return 1;
  if (FAILED(dev->CreateCommittedResource(&hRb, D3D12_HEAP_FLAG_NONE, &dTsRb, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&tsRb)))) return 1;

  D3D12_QUERY_HEAP_DESC qhd{};
  qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
  qhd.Count = 8;
  ComPtr<ID3D12QueryHeap> qheap;
  if (FAILED(dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&qheap)))) return 1;

  // Fill 512 MiB buffer on GPU
  {
    UINT num_vec4 = static_cast<UINT>(kMaxBytes / 16ull);
    UINT groups = (num_vec4 + 255u) / 256u;
    alloc->Reset();
    list->Reset(alloc.Get(), psoFill.Get());
    list->SetComputeRootSignature(root.Get());
    UINT c[2] = {num_vec4, 6700u};
    list->SetComputeRoot32BitConstants(0, 2, c, 0);
    list->SetComputeRootUnorderedAccessView(2, srcBuf->GetGPUVirtualAddress());
    list->Dispatch(groups, 1, 1);
    auto b = TransBarrier(srcBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    list->ResourceBarrier(1, &b);
    list->Close();
    ID3D12CommandList* cls[] = {list.Get()};
    queue->ExecuteCommandLists(1, cls);
    flush();
  }

  const std::vector<UINT> sizes_mib = {4, 8, 16, 32, 48, 64, 80, 88, 96, 104, 112, 128, 160, 192, 256, 512};

  struct Point {
    UINT size_mib;
    UINT reps;
    double best_gbps;
    double median_gbps;
    double best_gibps;
    double pass_ms;
  };
  std::vector<Point> results;

  printf("[M1.2] DX12 Wave32 Infinity Cache (MALL) Bandwidth Sweep (timestamp freq = %.1f MHz)\n", ts_freq / 1e6);
  printf("  %8s | %5s | %10s | %10s | %10s | %9s\n", "Size MiB", "Passes", "Best GB/s", "Med GB/s", "Best GiB/s", "Pass (ms)");
  printf("  ---------+-------+------------+------------+------------+----------\n");

  for (UINT sz_mib : sizes_mib) {
    UINT64 bytes = static_cast<UINT64>(sz_mib) * 1024ull * 1024ull;
    UINT num_vec4 = static_cast<UINT>(bytes / 16ull);
    UINT groups = num_vec4 / 2048u;  // 2048 uint4 = 32 KiB per group
    // Read ~8 GiB per trial (clamped 16..512 passes) so every trial spans ~8..25 ms on GPU
    UINT reps = std::clamp(8192u / sz_mib, 16u, 512u);

    std::vector<double> trial_gbps;
    for (int trial = 0; trial < 5; ++trial) {
      alloc->Reset();
      list->Reset(alloc.Get(), psoBw.Get());
      list->SetComputeRootSignature(root.Get());
      UINT c[2] = {num_vec4, 0xDEADBEEFu};
      list->SetComputeRoot32BitConstants(0, 2, c, 0);
      list->SetComputeRootShaderResourceView(1, srcBuf->GetGPUVirtualAddress());
      list->SetComputeRootUnorderedAccessView(2, sinkBuf->GetGPUVirtualAddress());

      auto uavb = UavBarrier(sinkBuf.Get());
      // 4 warm-up passes inside the same command list to prime MALL for working sets <= 96 MiB
      for (int w = 0; w < 4; ++w) {
        list->Dispatch(groups, 1, 1);
        list->ResourceBarrier(1, &uavb);
      }

      list->EndQuery(qheap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
      for (UINT r = 0; r < reps; ++r) {
        list->Dispatch(groups, 1, 1);
        list->ResourceBarrier(1, &uavb);
      }
      list->EndQuery(qheap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
      list->ResolveQueryData(qheap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, tsRb.Get(), 0);
      list->Close();

      ID3D12CommandList* cls[] = {list.Get()};
      queue->ExecuteCommandLists(1, cls);
      flush();

      void* p = nullptr;
      D3D12_RANGE rr{0, 16};
      tsRb->Map(0, &rr, &p);
      auto* t = static_cast<const UINT64*>(p);
      UINT64 ticks = t[1] - t[0];
      D3D12_RANGE none{0, 0};
      tsRb->Unmap(0, &none);

      double sec = static_cast<double>(ticks) / static_cast<double>(ts_freq);
      double total_bytes = static_cast<double>(bytes) * static_cast<double>(reps);
      trial_gbps.push_back((total_bytes / 1e9) / sec);
    }
    std::sort(trial_gbps.begin(), trial_gbps.end());
    double best = trial_gbps.back();
    double med = trial_gbps[trial_gbps.size() / 2];
    double best_gib = best * 1e9 / (1024.0 * 1024.0 * 1024.0);
    double pass_ms = (static_cast<double>(bytes) / (best * 1e9)) * 1000.0;
    printf("  %8u | %5u | %10.2f | %10.2f | %10.2f | %9.4f\n", sz_mib, reps, best, med, best_gib, pass_ms);
    results.push_back({sz_mib, reps, best, med, best_gib, pass_ms});
  }

  // Emit JSON report
  time_t now = time(nullptr);
  char ts[32]; tm lt{}; localtime_s(&lt, &now); strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%S", &lt);
  std::ofstream f(out_path, std::ios::binary);
  f << "{\n"
    << "  \"tool\": \"Taylormade n22_m12_cache\",\n"
    << "  \"timestamp_local\": \"" << ts << "\",\n"
    << "  \"gpu\": \"AMD Radeon RX 6700 XT (0x1002:0x73DF)\",\n"
    << "  \"timestamp_hz\": " << ts_freq << ",\n"
    << "  \"points\": [\n";
  for (size_t i = 0; i < results.size(); ++i) {
    const auto& pt = results[i];
    char line[256];
    snprintf(line, sizeof line,
             "    {\"size_mib\": %u, \"passes\": %u, \"best_gbps\": %.2f, \"median_gbps\": %.2f, \"best_gibps\": %.2f, \"single_pass_ms\": %.4f}%s\n",
             pt.size_mib, pt.reps, pt.best_gbps, pt.median_gbps, pt.best_gibps, pt.pass_ms,
             i + 1 < results.size() ? "," : "");
    f << line;
  }
  f << "  ]\n}\n";
  CloseHandle(ev);
  printf("  Saved: %s\n", out_path.c_str());
  return 0;
}
