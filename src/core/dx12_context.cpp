#include "core/dx12_context.h"

#include <immintrin.h>

#include <algorithm>
#include <cstring>

#include "m2_gemv_f32.h"
#include "m2_gemv_q8.h"
#include "m2_gemv_q4.h"
#include "m2_gemv_q3.h"
#include "m2_swiglu.h"
#include "m2_norms.h"
#include "m2_hc_residual.h"
#include "m2_gdn_decode.h"
#include "m2_qsa_attn.h"
#include "m2_moe_router.h"
#include "m3_gemm_q4_m4.h"

using Microsoft::WRL::ComPtr;

namespace tmade {

namespace {
constexpr UINT kVendorAMD = 0x1002;
constexpr UINT kDeviceNavi22 = 0x73DF;
constexpr double kMiB = 1024.0 * 1024.0;

D3D12_HEAP_PROPERTIES MakeHeap(D3D12_HEAP_TYPE t) {
  D3D12_HEAP_PROPERTIES h{};
  h.Type = t;
  return h;
}
D3D12_RESOURCE_DESC MakeBufDesc(uint64_t sz, D3D12_RESOURCE_FLAGS f) {
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  d.Width = std::max<uint64_t>(sz, 256ull);
  d.Height = 1;
  d.DepthOrArraySize = 1;
  d.MipLevels = 1;
  d.Format = DXGI_FORMAT_UNKNOWN;
  d.SampleDesc.Count = 1;
  d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  d.Flags = f;
  return d;
}
}  // namespace

Dx12Context::~Dx12Context() {
  if (ev) { CloseHandle(ev); ev = nullptr; }
}

bool Dx12Context::Init(uint64_t reserve_bytes_cap, std::string& err) {
  ComPtr<IDXGIFactory6> factory;
  if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)))) {
    err = "CreateDXGIFactory2 failed";
    return false;
  }

  ComPtr<IDXGIAdapter1> a1;
  for (UINT i = 0;; ++i) {
    ComPtr<IDXGIAdapter1> cand;
    if (factory->EnumAdapters1(i, &cand) == DXGI_ERROR_NOT_FOUND) break;
    DXGI_ADAPTER_DESC1 d{};
    cand->GetDesc1(&d);
    if (d.VendorId == kVendorAMD && d.DeviceId == kDeviceNavi22 && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
      a1 = cand;
      break;
    }
  }
  if (!a1 || FAILED(a1.As(&adapter))) {
    err = "Target RX 6700 XT (0x1002:0x73DF) not found";
    return false;
  }

  if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) {
    err = "D3D12CreateDevice failed";
    return false;
  }

  D3D12_FEATURE_DATA_D3D12_OPTIONS16 o16{};
  if (SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS16, &o16, sizeof o16))) {
    rebar_supported = (o16.GPUUploadHeapSupported != FALSE);
  }

  DXGI_QUERY_VIDEO_MEMORY_INFO loc{};
  adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &loc);
  budget_mib = loc.Budget / kMiB;
  uint64_t want = std::min<uint64_t>(reserve_bytes_cap, loc.AvailableForReservation);
  if (want > 0) {
    adapter->SetVideoMemoryReservation(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, want);
    adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &loc);
  }
  reserved_mib = loc.CurrentReservation / kMiB;

  D3D12_COMMAND_QUEUE_DESC qd{};
  qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  if (FAILED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)))) {
    err = "CreateCommandQueue failed";
    return false;
  }
  queue->GetTimestampFrequency(&ts_freq);
  if (FAILED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc))) ||
      FAILED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&list)))) {
    err = "CommandAllocator/CommandList creation failed";
    return false;
  }
  list->Close();
  if (FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)))) {
    err = "CreateFence failed";
    return false;
  }
  ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  if (!ev) { err = "CreateEventW failed"; return false; }

  // Shared root signature: [0]=12 root constants (b0), [1..8]=t0..t7 SRV, [9..16]=u0..u7 UAV
  D3D12_ROOT_PARAMETER rps[17]{};
  rps[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  rps[0].Constants = {0, 0, 12};
  rps[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  for (UINT i = 0; i < 8; ++i) {
    rps[1 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    rps[1 + i].Descriptor = {i, 0};
    rps[1 + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rps[9 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    rps[9 + i].Descriptor = {i, 0};
    rps[9 + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }
  D3D12_ROOT_SIGNATURE_DESC rsd{17, rps, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
  ComPtr<ID3DBlob> rs_blob, rs_err;
  if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rs_blob, &rs_err)) ||
      FAILED(dev->CreateRootSignature(0, rs_blob->GetBufferPointer(), rs_blob->GetBufferSize(), IID_PPV_ARGS(&root_sig)))) {
    err = "RootSignature creation failed";
    return false;
  }

  auto make_pso = [&](const unsigned char* bc, size_t sz, ComPtr<ID3D12PipelineState>& out_pso) -> bool {
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = root_sig.Get();
    pd.CS = {bc, sz};
    return SUCCEEDED(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&out_pso)));
  };
  if (!make_pso(g_m2_gemv_f32, sizeof g_m2_gemv_f32, pso_gemv_f32) ||
      !make_pso(g_m2_gemv_q8, sizeof g_m2_gemv_q8, pso_gemv_q8) ||
      !make_pso(g_m2_gemv_q4, sizeof g_m2_gemv_q4, pso_gemv_q4) ||
      !make_pso(g_m2_gemv_q3, sizeof g_m2_gemv_q3, pso_gemv_q3) ||
      !make_pso(g_m2_swiglu, sizeof g_m2_swiglu, pso_swiglu) ||
      !make_pso(g_m2_norms, sizeof g_m2_norms, pso_norms) ||
      !make_pso(g_m2_hc_residual, sizeof g_m2_hc_residual, pso_hc) ||
      !make_pso(g_m2_gdn_decode, sizeof g_m2_gdn_decode, pso_gdn) ||
      !make_pso(g_m2_qsa_attn, sizeof g_m2_qsa_attn, pso_qsa) ||
      !make_pso(g_m2_moe_router, sizeof g_m2_moe_router, pso_moe) ||
      !make_pso(g_m3_gemm_q4_m4, sizeof g_m3_gemm_q4_m4, pso_gemm_q4_m4)) {
    err = "Compute PSO creation failed";
    return false;
  }

  D3D12_QUERY_HEAP_DESC qhd{};
  qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
  qhd.Count = 32;
  if (FAILED(dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&ts_heap)))) {
    err = "CreateQueryHeap failed";
    return false;
  }
  ts_rb = CreateBuffer(32 * sizeof(uint64_t), D3D12_HEAP_TYPE_READBACK,
                       D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
  return ts_rb.res != nullptr;
}

GpuBuffer Dx12Context::CreateBuffer(uint64_t size, D3D12_HEAP_TYPE heap_type,
                                    D3D12_RESOURCE_FLAGS flags,
                                    D3D12_RESOURCE_STATES init_state) {
  GpuBuffer b{};
  auto h = MakeHeap(heap_type);
  auto d = MakeBufDesc(size, flags);
  if (SUCCEEDED(dev->CreateCommittedResource(&h, D3D12_HEAP_FLAG_NONE, &d, init_state, nullptr, IID_PPV_ARGS(&b.res)))) {
    b.size = d.Width;
    b.va = b.res->GetGPUVirtualAddress();
    if (heap_type == D3D12_HEAP_TYPE_UPLOAD || heap_type == D3D12_HEAP_TYPE_READBACK ||
        static_cast<int>(heap_type) == 5 /* D3D12_HEAP_TYPE_GPU_UPLOAD */) {
      D3D12_RANGE none{0, 0};
      b.res->Map(0, (heap_type == D3D12_HEAP_TYPE_READBACK) ? nullptr : &none, &b.mapped);
    }
  }
  return b;
}

bool Dx12Context::UploadImmediate(const GpuBuffer& dst_default, const void* src, uint64_t bytes,
                                  D3D12_RESOURCE_STATES final_state) {
  if (bytes == 0) return true;
  GpuBuffer stg = CreateBuffer(bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                               D3D12_RESOURCE_STATE_GENERIC_READ);
  if (!stg.res || !stg.mapped) return false;
  std::memcpy(stg.mapped, src, static_cast<size_t>(bytes));
  BeginList();
  list->CopyBufferRegion(dst_default.res.Get(), 0, stg.res.Get(), 0, bytes);
  if (final_state != D3D12_RESOURCE_STATE_COPY_DEST) {
    Transition(dst_default, D3D12_RESOURCE_STATE_COPY_DEST, final_state);
  }
  SubmitAndWait();
  return true;
}

bool Dx12Context::ReadbackImmediate(const GpuBuffer& src_default, void* dst, uint64_t bytes,
                                    D3D12_RESOURCE_STATES cur_state) {
  if (bytes == 0) return true;
  GpuBuffer rb = CreateBuffer(bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                              D3D12_RESOURCE_STATE_COPY_DEST);
  if (!rb.res) return false;
  BeginList();
  if (cur_state != D3D12_RESOURCE_STATE_COPY_SOURCE) {
    Transition(src_default, cur_state, D3D12_RESOURCE_STATE_COPY_SOURCE);
  }
  list->CopyBufferRegion(rb.res.Get(), 0, src_default.res.Get(), 0, bytes);
  if (cur_state != D3D12_RESOURCE_STATE_COPY_SOURCE) {
    Transition(src_default, D3D12_RESOURCE_STATE_COPY_SOURCE, cur_state);
  }
  SubmitAndWait();
  void* p = nullptr;
  D3D12_RANGE rr{0, static_cast<SIZE_T>(bytes)};
  if (FAILED(rb.res->Map(0, &rr, &p))) return false;
  std::memcpy(dst, p, static_cast<size_t>(bytes));
  D3D12_RANGE none{0, 0};
  rb.res->Unmap(0, &none);
  return true;
}

void Dx12Context::BeginList() {
  alloc->Reset();
  list->Reset(alloc.Get(), nullptr);
  list->SetComputeRootSignature(root_sig.Get());
}

void Dx12Context::UavBarrier(const GpuBuffer& b) {
  D3D12_RESOURCE_BARRIER bar{};
  bar.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  bar.UAV.pResource = b.res.Get();
  list->ResourceBarrier(1, &bar);
}

void Dx12Context::Transition(const GpuBuffer& b, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
  D3D12_RESOURCE_BARRIER bar{};
  bar.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  bar.Transition.pResource = b.res.Get();
  bar.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  bar.Transition.StateBefore = before;
  bar.Transition.StateAfter = after;
  list->ResourceBarrier(1, &bar);
}

void Dx12Context::SubmitAsync() {
  list->Close();
  ID3D12CommandList* cls[] = {list.Get()};
  queue->ExecuteCommandLists(1, cls);
  ++fence_val;
  queue->Signal(fence.Get(), fence_val);
}

void Dx12Context::WaitIdle() {
  if (fence->GetCompletedValue() < fence_val) {
    fence->SetEventOnCompletion(fence_val, ev);
    WaitForSingleObject(ev, 30000);
  }
}

void Dx12Context::WaitIdleSpin() {
  for (uint32_t i = 0; i < 200000u; ++i) {
    if (fence->GetCompletedValue() >= fence_val) return;
    _mm_pause();
  }
  WaitIdle();
}

void Dx12Context::SubmitAndWait() {
  SubmitAsync();
  WaitIdle();
}

void Dx12Context::BeginTsMarks() {
  ts_on = true;
  ts_count = 0;
}

void Dx12Context::MarkTs(const char* name) {
  if (!ts_on || ts_count >= 32u || !list) return;
  list->EndQuery(ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, ts_count);
  ts_names[ts_count++] = name;
}

uint32_t Dx12Context::ResolveTsMarks(const char** names, double* ms, uint32_t cap) {
  if (!ts_on || ts_count < 2u) return 0;
  // Resolve is a command-list operation, so it needs its own submission.
  WaitIdle();
  BeginList();
  list->ResolveQueryData(ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, ts_count,
                         ts_rb.res.Get(), 0);
  SubmitAndWait();

  uint64_t* data = nullptr;
  D3D12_RANGE range{0, static_cast<SIZE_T>(ts_count) * sizeof(uint64_t)};
  if (FAILED(ts_rb.res->Map(0, &range, reinterpret_cast<void**>(&data))) || !data) return 0;

  uint32_t n = ts_count - 1u;
  if (n > cap) n = cap;
  for (uint32_t i = 0; i < n; ++i) {
    names[i] = ts_names[i];
    ms[i] = ts_freq ? 1000.0 * static_cast<double>(data[i + 1] - data[i]) /
                          static_cast<double>(ts_freq)
                    : 0.0;
  }
  ts_rb.res->Unmap(0, nullptr);
  ts_count = 0;
  return n;
}

void Dx12Context::QueryVram(double& dedicated_usage_mib, double& shared_usage_mib) const {
  DXGI_QUERY_VIDEO_MEMORY_INFO loc{}, nonloc{};
  adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &loc);
  adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nonloc);
  dedicated_usage_mib = loc.CurrentUsage / kMiB;
  shared_usage_mib = nonloc.CurrentUsage / kMiB;
}

}  // namespace tmade
