#pragma once
// Taylormade M2 — DX12 Compute Context (locks 0x1002:0x73DF, WDDM Tier 1A reservation, single-cmdlist batching).

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdint>
#include <string>

namespace tmade {

struct GpuBuffer {
  Microsoft::WRL::ComPtr<ID3D12Resource> res;
  D3D12_GPU_VIRTUAL_ADDRESS va = 0;
  uint64_t size = 0;
  void* mapped = nullptr;
};

struct Dx12Context {
  Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter;
  Microsoft::WRL::ComPtr<ID3D12Device> dev;
  Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue;
  Microsoft::WRL::ComPtr<ID3D12CommandAllocator> alloc;
  Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> list;
  Microsoft::WRL::ComPtr<ID3D12Fence> fence;
  Microsoft::WRL::ComPtr<ID3D12RootSignature> root_sig;
  Microsoft::WRL::ComPtr<ID3D12QueryHeap> ts_heap;
  GpuBuffer ts_rb;
  HANDLE ev = nullptr;
  uint64_t fence_val = 0;
  uint64_t ts_freq = 0;
  // Stage-timing state (see MarkTs).
  bool ts_on = false;
  uint32_t ts_count = 0;
  const char* ts_names[32] = {};
  bool rebar_supported = false;
  double reserved_mib = 0.0;
  double budget_mib = 0.0;

  // Compiled M2 PSOs (all share root_sig: 12 root constants b0, t0..t7 SRV, u0..u7 UAV)
  Microsoft::WRL::ComPtr<ID3D12PipelineState> pso_gemv_f32;
  Microsoft::WRL::ComPtr<ID3D12PipelineState> pso_gemv_q8;
  Microsoft::WRL::ComPtr<ID3D12PipelineState> pso_gemv_q4;
  Microsoft::WRL::ComPtr<ID3D12PipelineState> pso_gemv_q3;
  Microsoft::WRL::ComPtr<ID3D12PipelineState> pso_swiglu;
  Microsoft::WRL::ComPtr<ID3D12PipelineState> pso_norms;
  Microsoft::WRL::ComPtr<ID3D12PipelineState> pso_hc;
  Microsoft::WRL::ComPtr<ID3D12PipelineState> pso_gdn;
  Microsoft::WRL::ComPtr<ID3D12PipelineState> pso_qsa;
  Microsoft::WRL::ComPtr<ID3D12PipelineState> pso_moe;
  Microsoft::WRL::ComPtr<ID3D12PipelineState> pso_gemm_q4_m4;

  ~Dx12Context();
  bool Init(uint64_t reserve_bytes_cap, std::string& err);

  GpuBuffer CreateBuffer(uint64_t size, D3D12_HEAP_TYPE heap_type,
                         D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE,
                         D3D12_RESOURCE_STATES init_state = D3D12_RESOURCE_STATE_COMMON);

  bool UploadImmediate(const GpuBuffer& dst_default, const void* src, uint64_t bytes,
                       D3D12_RESOURCE_STATES final_state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  bool ReadbackImmediate(const GpuBuffer& src_default, void* dst, uint64_t bytes,
                         D3D12_RESOURCE_STATES cur_state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

  void BeginList();
  void UavBarrier(const GpuBuffer& b);
  void Transition(const GpuBuffer& b, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after);
  void SubmitAsync();
  void WaitIdle();
  void WaitIdleSpin();
  void SubmitAndWait();
  void QueryVram(double& dedicated_usage_mib, double& shared_usage_mib) const;

  // Opt-in GPU stage timing. ts_heap/ts_rb already exist; these wire them up.
  // Call BeginTsMarks() while a list is open, MarkTs() between dispatches, then
  // ResolveTsMarks() after SubmitAndWait() to get per-stage milliseconds.
  void BeginTsMarks();
  void MarkTs(const char* name);
  uint32_t ResolveTsMarks(const char** names, double* ms, uint32_t cap);
};

}  // namespace tmade
