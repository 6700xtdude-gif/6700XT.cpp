// Taylormade M1.1 — DX12 device lock + feature caps + WDDM residency telemetry + Wave32 proof.
//
// Gates (all must pass for exit code 0):
//   G1  DXGI finds VEN 0x1002 / DEV 0x73DF by ID (never by adapter index)
//   G2  D3D12 device at feature level >= 12_0
//   G3  Runtime+driver report shader model >= 6.6
//   G4  Wave lane range includes 32
//   G5  [WaveSize(32)] dispatch: every thread reports WaveGetLaneCount()==32
//   G6  SetVideoMemoryReservation(LOCAL) accepted and reflected in CurrentReservation
//
// Read-only with respect to the system: allocates GPU memory, releases it on exit.

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdint>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "wave_probe32.h"
#include "wave_probe_default.h"

using Microsoft::WRL::ComPtr;

namespace {

constexpr UINT kVendorAMD = 0x1002;
constexpr UINT kDeviceNavi22 = 0x73DF;
constexpr double kMiB = 1024.0 * 1024.0;

// ---------- small helpers ----------
std::string Narrow(const wchar_t* w) {
  int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
  std::string s(n > 1 ? n - 1 : 0, '\0');
  if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
  return s;
}
std::string Esc(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') { o += '\\'; o += c; }
    else if (static_cast<unsigned char>(c) < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
    else o += c;
  }
  return o;
}
std::string Hex(uint32_t v, int w = 4) { char b[16]; snprintf(b, sizeof b, "0x%0*X", w, v); return b; }
std::string Num(double v) { char b[64]; snprintf(b, sizeof b, "%.3f", v); return b; }

struct JObj {
  std::vector<std::pair<std::string, std::string>> kv;
  JObj& s(const std::string& k, const std::string& v) { kv.push_back({k, "\"" + Esc(v) + "\""}); return *this; }
  JObj& n(const std::string& k, double v) { kv.push_back({k, Num(v)}); return *this; }
  JObj& u(const std::string& k, uint64_t v) { kv.push_back({k, std::to_string(v)}); return *this; }
  JObj& b(const std::string& k, bool v) { kv.push_back({k, v ? "true" : "false"}); return *this; }
  JObj& raw(const std::string& k, const std::string& v) { kv.push_back({k, v}); return *this; }
  std::string str(int indent = 0) const {
    std::string pad(indent + 2, ' '), end(indent, ' ');
    std::string o = "{\n";
    for (size_t i = 0; i < kv.size(); ++i)
      o += pad + "\"" + kv[i].first + "\": " + kv[i].second + (i + 1 < kv.size() ? ",\n" : "\n");
    return o + end + "}";
  }
};
std::string Arr(const std::vector<std::string>& v) {
  std::string o = "[";
  for (size_t i = 0; i < v.size(); ++i) o += (i ? ", " : "") + v[i];
  return o + "]";
}

double NowMs() {
  static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }();
  LARGE_INTEGER c; QueryPerformanceCounter(&c);
  return 1000.0 * static_cast<double>(c.QuadPart) / static_cast<double>(f.QuadPart);
}

D3D12_RESOURCE_DESC BufDesc(UINT64 size, D3D12_RESOURCE_FLAGS f = D3D12_RESOURCE_FLAG_NONE) {
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  d.Width = size; d.Height = 1; d.DepthOrArraySize = 1; d.MipLevels = 1;
  d.Format = DXGI_FORMAT_UNKNOWN; d.SampleDesc.Count = 1;
  d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; d.Flags = f;
  return d;
}
D3D12_HEAP_PROPERTIES Heap(D3D12_HEAP_TYPE t) { D3D12_HEAP_PROPERTIES h{}; h.Type = t; return h; }

JObj MemInfo(IDXGIAdapter3* a, DXGI_MEMORY_SEGMENT_GROUP g, const char* tag, DXGI_QUERY_VIDEO_MEMORY_INFO* out = nullptr) {
  DXGI_QUERY_VIDEO_MEMORY_INFO i{};
  HRESULT hr = a->QueryVideoMemoryInfo(0, g, &i);
  printf("    %-28s budget %9.1f MiB | usage %8.1f MiB | avail-for-resv %9.1f MiB | resv %8.1f MiB\n",
         tag, i.Budget / kMiB, i.CurrentUsage / kMiB, i.AvailableForReservation / kMiB, i.CurrentReservation / kMiB);
  if (out) *out = i;
  JObj j;
  j.s("hr", Hex(static_cast<uint32_t>(hr), 8)).n("budget_mib", i.Budget / kMiB).n("current_usage_mib", i.CurrentUsage / kMiB)
   .n("available_for_reservation_mib", i.AvailableForReservation / kMiB).n("current_reservation_mib", i.CurrentReservation / kMiB);
  return j;
}

// ---------- GPU plumbing for the wave dispatch ----------
struct Gpu {
  ComPtr<ID3D12Device> dev;
  ComPtr<ID3D12CommandQueue> q;
  ComPtr<ID3D12CommandAllocator> alloc;
  ComPtr<ID3D12GraphicsCommandList> list;
  ComPtr<ID3D12Fence> fence;
  UINT64 fv = 0;
  HANDLE ev = nullptr;
  HRESULT Init(ID3D12Device* d) {
    dev = d;
    D3D12_COMMAND_QUEUE_DESC qd{}; qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    HRESULT hr = dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)); if (FAILED(hr)) return hr;
    hr = dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&alloc)); if (FAILED(hr)) return hr;
    hr = dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, alloc.Get(), nullptr, IID_PPV_ARGS(&list)); if (FAILED(hr)) return hr;
    list->Close();
    hr = dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)); if (FAILED(hr)) return hr;
    ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    return ev ? S_OK : E_FAIL;
  }
  HRESULT Flush() {
    ++fv;
    HRESULT hr = q->Signal(fence.Get(), fv); if (FAILED(hr)) return hr;
    if (fence->GetCompletedValue() < fv) { fence->SetEventOnCompletion(fv, ev); WaitForSingleObject(ev, 10000); }
    return fence->GetCompletedValue() >= fv ? S_OK : dev->GetDeviceRemovedReason();
  }
};

struct WaveRun {
  HRESULT hr = E_FAIL;
  std::string stage;
  std::map<uint32_t, uint32_t> lane_count_hist, active_hist;
  bool lane_index_consistent = false;
  uint32_t threads = 0;
};

WaveRun RunWave(Gpu& g, ID3D12RootSignature* root, const unsigned char* cs, size_t cs_size) {
  WaveRun r;
  constexpr UINT kGroups = 4, kThreads = kGroups * 64;
  constexpr UINT64 kBytes = kThreads * 16;
  r.threads = kThreads;

  D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
  pd.pRootSignature = root; pd.CS = {cs, cs_size};
  ComPtr<ID3D12PipelineState> pso;
  r.stage = "CreateComputePipelineState";
  if (FAILED(r.hr = g.dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso)))) return r;

  auto hDef = Heap(D3D12_HEAP_TYPE_DEFAULT), hRb = Heap(D3D12_HEAP_TYPE_READBACK);
  auto dUav = BufDesc(kBytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), dRb = BufDesc(kBytes);
  ComPtr<ID3D12Resource> uav, rb;
  r.stage = "CreateCommittedResource(uav)";
  if (FAILED(r.hr = g.dev->CreateCommittedResource(&hDef, D3D12_HEAP_FLAG_NONE, &dUav, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&uav)))) return r;
  r.stage = "CreateCommittedResource(readback)";
  if (FAILED(r.hr = g.dev->CreateCommittedResource(&hRb, D3D12_HEAP_FLAG_NONE, &dRb, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb)))) return r;

  g.alloc->Reset();
  g.list->Reset(g.alloc.Get(), pso.Get());
  g.list->SetComputeRootSignature(root);
  g.list->SetComputeRootUnorderedAccessView(0, uav->GetGPUVirtualAddress());
  g.list->Dispatch(kGroups, 1, 1);
  D3D12_RESOURCE_BARRIER b{};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  b.Transition.pResource = uav.Get();
  b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  b.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;  // implicit promotion from COMMON
  b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
  g.list->ResourceBarrier(1, &b);
  g.list->CopyBufferRegion(rb.Get(), 0, uav.Get(), 0, kBytes);
  r.stage = "Close";
  if (FAILED(r.hr = g.list->Close())) return r;
  ID3D12CommandList* lists[] = {g.list.Get()};
  g.q->ExecuteCommandLists(1, lists);
  r.stage = "Flush";
  if (FAILED(r.hr = g.Flush())) return r;

  void* p = nullptr;
  D3D12_RANGE rr{0, static_cast<SIZE_T>(kBytes)};
  r.stage = "Map";
  if (FAILED(r.hr = rb->Map(0, &rr, &p))) return r;
  auto* v = static_cast<const uint32_t*>(p);
  bool consistent = true;
  for (UINT t = 0; t < kThreads; ++t) {
    uint32_t count = v[t * 4 + 0], lane = v[t * 4 + 1], active = v[t * 4 + 2], gtid = v[t * 4 + 3];
    r.lane_count_hist[count]++;
    r.active_hist[active]++;
    if (count == 0 || lane != gtid % count) consistent = false;
  }
  D3D12_RANGE none{0, 0};
  rb->Unmap(0, &none);
  r.lane_index_consistent = consistent;
  r.stage = "ok";
  r.hr = S_OK;
  return r;
}

std::string HistJson(const std::map<uint32_t, uint32_t>& h) {
  std::string o = "{";
  bool first = true;
  for (auto& [k, v] : h) { o += (first ? "" : ", ") + std::string("\"") + std::to_string(k) + "\": " + std::to_string(v); first = false; }
  return o + "}";
}

const char* SmName(D3D_SHADER_MODEL m) {
  static char b[8];
  snprintf(b, sizeof b, "%d.%d", (m >> 4) & 0xF, m & 0xF);
  return b;
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
  std::string out_path = argc > 1 ? Narrow(argv[1]) : "m1_1_device_probe.json";
  JObj report, gates;
  bool g1 = false, g2 = false, g3 = false, g4 = false, g5 = false, g6 = false;

  time_t now = time(nullptr);
  char ts[32]; tm lt{}; localtime_s(&lt, &now); strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%S", &lt);
  report.s("tool", "Taylormade n22_probe M1.1").s("timestamp_local", ts).s("target", "VEN 0x1002 / DEV 0x73DF (RX 6700 XT, Navi 22)");

  auto finish = [&](int code) {
    gates.b("G1_adapter_locked_by_id", g1).b("G2_feature_level_ge_12_0", g2).b("G3_shader_model_ge_6_6", g3)
         .b("G4_wave_range_includes_32", g4).b("G5_wavesize32_dispatch_all_32", g5).b("G6_local_reservation_accepted", g6);
    report.raw("gates", gates.str(2));
    bool all = g1 && g2 && g3 && g4 && g5 && g6;
    report.b("all_gates_pass", all);
    std::ofstream f(out_path, std::ios::binary);
    f << report.str() << "\n";
    printf("\n  Gates: G1 %s  G2 %s  G3 %s  G4 %s  G5 %s  G6 %s  => %s\n  Report: %s\n",
           g1 ? "PASS" : "FAIL", g2 ? "PASS" : "FAIL", g3 ? "PASS" : "FAIL", g4 ? "PASS" : "FAIL",
           g5 ? "PASS" : "FAIL", g6 ? "PASS" : "FAIL", all ? "ALL PASS" : "NOT ALL PASS", out_path.c_str());
    return code ? code : (all ? 0 : 3);
  };
  auto die = [&](const char* what, HRESULT hr) {
    printf("  FATAL: %s -> %s\n", what, Hex(static_cast<uint32_t>(hr), 8).c_str());
    report.s("fatal", std::string(what) + " -> " + Hex(static_cast<uint32_t>(hr), 8));
    return finish(1);
  };

  // ---------- G1: adapter lock by vendor/device ID ----------
  printf("[1] DXGI adapter enumeration\n");
  ComPtr<IDXGIFactory6> factory;
  HRESULT hr = CreateDXGIFactory2(0, IID_PPV_ARGS(&factory));
  if (FAILED(hr)) return die("CreateDXGIFactory2", hr);

  std::vector<std::string> adapters;
  ComPtr<IDXGIAdapter1> target1;
  DXGI_ADAPTER_DESC1 td{};
  UINT target_index = UINT_MAX;
  for (UINT i = 0;; ++i) {
    ComPtr<IDXGIAdapter1> a;
    if (factory->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND) break;
    DXGI_ADAPTER_DESC1 d{}; a->GetDesc1(&d);
    bool sw = (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
    bool match = d.VendorId == kVendorAMD && d.DeviceId == kDeviceNavi22 && !sw;
    bool selected = match && !target1;
    printf("    #%u %-36s ven %s dev %s subsys %s | VRAM %8.1f MiB | shared %8.1f MiB%s%s\n", i,
           Narrow(d.Description).c_str(), Hex(d.VendorId).c_str(), Hex(d.DeviceId).c_str(), Hex(d.SubSysId, 8).c_str(),
           d.DedicatedVideoMemory / kMiB, d.SharedSystemMemory / kMiB, sw ? " [software]" : "", selected ? "  <== LOCKED" : "");
    JObj j;
    j.u("index", i).s("description", Narrow(d.Description)).s("vendor_id", Hex(d.VendorId)).s("device_id", Hex(d.DeviceId))
     .s("subsys_id", Hex(d.SubSysId, 8)).s("revision", Hex(d.Revision, 2)).n("dedicated_vram_mib", d.DedicatedVideoMemory / kMiB)
     .n("dedicated_sysmem_mib", d.DedicatedSystemMemory / kMiB).n("shared_sysmem_mib", d.SharedSystemMemory / kMiB)
     .b("software", sw).b("selected", selected);
    adapters.push_back(j.str(4));
    if (selected) { target1 = a; td = d; target_index = i; }
  }
  report.raw("adapters", Arr(adapters));
  if (!target1) return die("No adapter with VEN 0x1002 DEV 0x73DF", E_FAIL);
  g1 = true;
  report.u("locked_adapter_index", target_index).b("locked_adapter_was_index_0", target_index == 0);

  ComPtr<IDXGIAdapter3> target;
  if (FAILED(hr = target1.As(&target))) return die("QueryInterface IDXGIAdapter3", hr);

  // ---------- G2: device + feature level ----------
  printf("[2] D3D12 device + capabilities\n");
  ComPtr<ID3D12Device> dev;
  if (FAILED(hr = D3D12CreateDevice(target.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) return die("D3D12CreateDevice", hr);
  D3D_FEATURE_LEVEL lvls[] = {D3D_FEATURE_LEVEL_12_2, D3D_FEATURE_LEVEL_12_1, D3D_FEATURE_LEVEL_12_0};
  D3D12_FEATURE_DATA_FEATURE_LEVELS fl{static_cast<UINT>(std::size(lvls)), lvls, D3D_FEATURE_LEVEL_12_0};
  dev->CheckFeatureSupport(D3D12_FEATURE_FEATURE_LEVELS, &fl, sizeof fl);
  g2 = fl.MaxSupportedFeatureLevel >= D3D_FEATURE_LEVEL_12_0;
  char flb[16]; snprintf(flb, sizeof flb, "%d_%d", (fl.MaxSupportedFeatureLevel >> 12) & 0xF, (fl.MaxSupportedFeatureLevel >> 8) & 0xF);

  // ---------- G3: shader model ----------
  D3D_SHADER_MODEL sms[] = {D3D_SHADER_MODEL_6_9, D3D_SHADER_MODEL_6_8, D3D_SHADER_MODEL_6_7, D3D_SHADER_MODEL_6_6,
                            D3D_SHADER_MODEL_6_5, D3D_SHADER_MODEL_6_4, D3D_SHADER_MODEL_6_3, D3D_SHADER_MODEL_6_2,
                            D3D_SHADER_MODEL_6_1, D3D_SHADER_MODEL_6_0};
  D3D12_FEATURE_DATA_SHADER_MODEL smd{};
  bool sm_ok = false;
  for (auto m : sms) {
    smd.HighestShaderModel = m;
    if (SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &smd, sizeof smd))) { sm_ok = true; break; }
  }
  g3 = sm_ok && smd.HighestShaderModel >= D3D_SHADER_MODEL_6_6;
  std::string sm_str = sm_ok ? SmName(smd.HighestShaderModel) : "unknown";

  // ---------- G4: wave ops ----------
  D3D12_FEATURE_DATA_D3D12_OPTIONS o0{}; dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &o0, sizeof o0);
  D3D12_FEATURE_DATA_D3D12_OPTIONS1 o1{}; dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &o1, sizeof o1);
  D3D12_FEATURE_DATA_D3D12_OPTIONS4 o4{}; dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &o4, sizeof o4);
  D3D12_FEATURE_DATA_D3D12_OPTIONS9 o9{}; HRESULT hr9 = dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS9, &o9, sizeof o9);
  D3D12_FEATURE_DATA_D3D12_OPTIONS12 o12{}; HRESULT hr12 = dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, &o12, sizeof o12);
  D3D12_FEATURE_DATA_D3D12_OPTIONS16 o16{}; HRESULT hr16 = dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS16, &o16, sizeof o16);
  D3D12_FEATURE_DATA_ARCHITECTURE1 arch{}; dev->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, &arch, sizeof arch);
  D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT va{}; dev->CheckFeatureSupport(D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT, &va, sizeof va);
  g4 = o1.WaveOps && o1.WaveLaneCountMin <= 32 && o1.WaveLaneCountMax >= 32;

  printf("    feature level %s | shader model %s | wave ops %d lanes %u..%u | total lanes %u\n", flb, sm_str.c_str(),
         o1.WaveOps, o1.WaveLaneCountMin, o1.WaveLaneCountMax, o1.TotalLaneCount);
  printf("    native16bit %d | int64 %d | binding tier %d | UMA %d | enhanced barriers %s | GPU upload heap (ReBAR) %s\n",
         o4.Native16BitShaderOpsSupported, o1.Int64ShaderOps, o0.ResourceBindingTier, arch.UMA,
         SUCCEEDED(hr12) ? (o12.EnhancedBarriersSupported ? "1" : "0") : "n/a",
         SUCCEEDED(hr16) ? (o16.GPUUploadHeapSupported ? "1" : "0") : "n/a");

  JObj caps;
  caps.s("max_feature_level", flb).s("highest_shader_model", sm_str).b("wave_ops", o1.WaveOps)
      .u("wave_lane_count_min", o1.WaveLaneCountMin).u("wave_lane_count_max", o1.WaveLaneCountMax).u("total_lane_count", o1.TotalLaneCount)
      .b("native_16bit_shader_ops", o4.Native16BitShaderOpsSupported).b("int64_shader_ops", o1.Int64ShaderOps)
      .u("resource_binding_tier", o0.ResourceBindingTier).u("resource_heap_tier", o0.ResourceHeapTier)
      .b("uma", arch.UMA).b("cache_coherent_uma", arch.CacheCoherentUMA)
      .u("max_gpu_va_bits_per_resource", va.MaxGPUVirtualAddressBitsPerResource).u("max_gpu_va_bits_per_process", va.MaxGPUVirtualAddressBitsPerProcess)
      .raw("atomic_int64_on_typed_resource", SUCCEEDED(hr9) ? (o9.AtomicInt64OnTypedResourceSupported ? "true" : "false") : "null")
      .raw("enhanced_barriers", SUCCEEDED(hr12) ? (o12.EnhancedBarriersSupported ? "true" : "false") : "null")
      .raw("gpu_upload_heap_rebar", SUCCEEDED(hr16) ? (o16.GPUUploadHeapSupported ? "true" : "false") : "null");

  // ---------- G6: WDDM residency telemetry ----------
  printf("[3] WDDM residency telemetry (QueryVideoMemoryInfo / SetVideoMemoryReservation / Evict / MakeResident)\n");
  JObj res;
  DXGI_QUERY_VIDEO_MEMORY_INFO loc0{}, loc1{};
  res.raw("local_baseline", MemInfo(target.Get(), DXGI_MEMORY_SEGMENT_GROUP_LOCAL, "LOCAL baseline", &loc0).str(4));
  res.raw("nonlocal_baseline", MemInfo(target.Get(), DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, "NON_LOCAL baseline").str(4));

  constexpr UINT64 kWantResv = 10ull * 1024 * 1024 * 1024;  // 10.0 GiB design budget
  UINT64 resv = kWantResv < loc0.AvailableForReservation ? kWantResv : loc0.AvailableForReservation;
  HRESULT hrResv = target->SetVideoMemoryReservation(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, resv);
  printf("    SetVideoMemoryReservation(LOCAL, %.1f MiB) -> %s\n", resv / kMiB, Hex(static_cast<uint32_t>(hrResv), 8).c_str());
  res.n("reservation_requested_mib", resv / kMiB).s("reservation_hr", Hex(static_cast<uint32_t>(hrResv), 8));
  res.raw("local_after_reservation", MemInfo(target.Get(), DXGI_MEMORY_SEGMENT_GROUP_LOCAL, "LOCAL after reservation", &loc1).str(4));
  g6 = SUCCEEDED(hrResv) && loc1.CurrentReservation >= resv && resv > 0;

  constexpr UINT64 kBlock = 1ull << 30;  // 1 GiB residency test block
  auto hDef = Heap(D3D12_HEAP_TYPE_DEFAULT);
  auto dBlk = BufDesc(kBlock, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  ComPtr<ID3D12Resource> blk;
  double t0 = NowMs();
  HRESULT hrAlloc = dev->CreateCommittedResource(&hDef, D3D12_HEAP_FLAG_NONE, &dBlk, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&blk));
  double tAlloc = NowMs() - t0;
  res.s("block_alloc_hr", Hex(static_cast<uint32_t>(hrAlloc), 8)).n("block_alloc_ms", tAlloc).n("block_size_mib", kBlock / kMiB);
  if (SUCCEEDED(hrAlloc)) {
    printf("    1 GiB committed DEFAULT buffer: %.2f ms\n", tAlloc);
    res.raw("local_after_1gib_alloc", MemInfo(target.Get(), DXGI_MEMORY_SEGMENT_GROUP_LOCAL, "LOCAL after 1 GiB alloc").str(4));
    ComPtr<ID3D12Pageable> pg; blk.As(&pg);
    ID3D12Pageable* pgs[] = {pg.Get()};
    t0 = NowMs(); HRESULT hrEv = dev->Evict(1, pgs); double tEv = NowMs() - t0;
    printf("    Evict -> %s (%.2f ms)\n", Hex(static_cast<uint32_t>(hrEv), 8).c_str(), tEv);
    res.s("evict_hr", Hex(static_cast<uint32_t>(hrEv), 8)).n("evict_ms", tEv);
    res.raw("local_after_evict", MemInfo(target.Get(), DXGI_MEMORY_SEGMENT_GROUP_LOCAL, "LOCAL after Evict").str(4));
    t0 = NowMs(); HRESULT hrMr = dev->MakeResident(1, pgs); double tMr = NowMs() - t0;
    printf("    MakeResident -> %s (%.2f ms)\n", Hex(static_cast<uint32_t>(hrMr), 8).c_str(), tMr);
    res.s("make_resident_hr", Hex(static_cast<uint32_t>(hrMr), 8)).n("make_resident_ms", tMr);
    res.raw("local_after_make_resident", MemInfo(target.Get(), DXGI_MEMORY_SEGMENT_GROUP_LOCAL, "LOCAL after MakeResident").str(4));
    blk.Reset(); pg.Reset();
    res.raw("local_after_release", MemInfo(target.Get(), DXGI_MEMORY_SEGMENT_GROUP_LOCAL, "LOCAL after release").str(4));
  }

  // ---------- G5: Wave32 dispatch proof ----------
  printf("[4] Wave32 dispatch proof (4 groups x 64 threads)\n");
  Gpu gpu;
  if (FAILED(hr = gpu.Init(dev.Get()))) return die("Gpu::Init", hr);
  UINT64 tsFreq = 0; gpu.q->GetTimestampFrequency(&tsFreq);
  caps.u("compute_queue_timestamp_hz", tsFreq);
  report.raw("capabilities", caps.str(2));

  D3D12_ROOT_PARAMETER rp{};
  rp.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
  rp.Descriptor.ShaderRegister = 0;
  rp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  D3D12_ROOT_SIGNATURE_DESC rsd{1, &rp, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
  ComPtr<ID3DBlob> rsBlob, rsErr;
  if (FAILED(hr = D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rsBlob, &rsErr))) return die("D3D12SerializeRootSignature", hr);
  ComPtr<ID3D12RootSignature> root;
  if (FAILED(hr = dev->CreateRootSignature(0, rsBlob->GetBufferPointer(), rsBlob->GetBufferSize(), IID_PPV_ARGS(&root)))) return die("CreateRootSignature", hr);

  JObj waves;
  auto record = [&](const char* name, const WaveRun& w) {
    printf("    %-22s hr %s stage %-28s lane-count hist %s | active hist %s | lane idx consistent %d\n", name,
           Hex(static_cast<uint32_t>(w.hr), 8).c_str(), w.stage.c_str(), HistJson(w.lane_count_hist).c_str(),
           HistJson(w.active_hist).c_str(), w.lane_index_consistent);
    JObj j;
    j.s("hr", Hex(static_cast<uint32_t>(w.hr), 8)).s("stage", w.stage).u("threads", w.threads)
     .raw("wave_lane_count_hist", HistJson(w.lane_count_hist)).raw("wave_active_lanes_hist", HistJson(w.active_hist))
     .b("lane_index_consistent", w.lane_index_consistent);
    waves.raw(name, j.str(4));
  };
  WaveRun w32 = RunWave(gpu, root.Get(), g_wave_probe32, sizeof g_wave_probe32);
  record("wavesize32_forced", w32);
  WaveRun wdf = RunWave(gpu, root.Get(), g_wave_probe_default, sizeof g_wave_probe_default);
  record("driver_default", wdf);
  report.raw("wave_dispatch", waves.str(2));
  g5 = SUCCEEDED(w32.hr) && w32.lane_count_hist.size() == 1 && w32.lane_count_hist.count(32) && w32.lane_index_consistent;

  report.raw("residency", res.str(2));
  if (gpu.ev) CloseHandle(gpu.ev);
  return finish(0);
}
