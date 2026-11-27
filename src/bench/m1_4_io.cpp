// Taylormade M1.4 — NVMe -> VRAM Expert Streaming Shootout:
//   Arm 1: Microsoft DirectStorage 1.3.0 (BypassIO -> ID3D12Resource DEFAULT VRAM, 1-drive & 2-drive striped)
//   Arm 2: Zero-Dep Win32 Unbuffered ReadFile + DX12 Async COPY Queue (UPLOAD -> DEFAULT VRAM, overlapped)
//   Arm 3: Zero-Dep Win32 Unbuffered ReadFile + ReBAR (D3D12_HEAP_TYPE_GPU_UPLOAD direct BAR write, zero CopyQueue!)
//
// Geometry: Exact Qwen 3.8-Flash-Next Q4_G32 (4.5 bpw) routed expert record:
//   (1280*2560 + 2560*640) = 4,915,200 weights * 18 / 32 = 2,764,800 bytes = 675 * 4096 B (exact 4 KB alignment, 2.637 MiB).
// Uses Defender-excluded paths on C:\promethevs\raw and D:\promethevs\raw (Invariant I5) and cleans up on exit.

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <dstorage.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace {

constexpr UINT kVendorAMD = 0x1002;
constexpr UINT kDeviceNavi22 = 0x73DF;

// Exact Qwen3.8-Flash-Next single routed expert at 4.5 bpw (.n22 Q4_G32): 675 * 4096 = 2,764,800 B
constexpr UINT32 kExpertBytes = 2764800u;
constexpr UINT32 kSlotsPerDrive = 400u;  // 400 * 2.7648 MB = 1.106 GB per drive (2.21 GB across C:+D:)
constexpr UINT32 kReadCountSingle = 160u;
constexpr UINT32 kReadCountDual = 320u;  // 160 from C: + 160 from D: = 884.7 MB moved into VRAM per run

double NowMs() {
  static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }();
  LARGE_INTEGER c; QueryPerformanceCounter(&c);
  return 1000.0 * static_cast<double>(c.QuadPart) / static_cast<double>(f.QuadPart);
}

D3D12_HEAP_PROPERTIES Heap(D3D12_HEAP_TYPE t) { D3D12_HEAP_PROPERTIES h{}; h.Type = t; return h; }
D3D12_RESOURCE_DESC BufDesc(UINT64 sz) {
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  d.Width = sz; d.Height = 1; d.DepthOrArraySize = 1; d.MipLevels = 1;
  d.Format = DXGI_FORMAT_UNKNOWN; d.SampleDesc.Count = 1;
  d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  return d;
}

std::string Narrow(const wchar_t* w) {
  int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
  std::string s(n > 1 ? n - 1 : 0, '\0');
  if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
  return s;
}

struct TempFileGuard {
  std::vector<std::wstring> paths;
  ~TempFileGuard() {
    for (const auto& p : paths) DeleteFileW(p.c_str());
  }
};

bool WritePackFile(const std::wstring& path, UINT32 slots, uint32_t seed_tag) {
  HANDLE h = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (h == INVALID_HANDLE_VALUE) return false;
  std::vector<uint32_t> rec(kExpertBytes / 4);
  for (UINT32 s = 0; s < slots; ++s) {
    uint32_t v = seed_tag ^ (s * 0x9E3779B9u);
    for (size_t i = 0; i < rec.size(); i += 1024) rec[i] = v ^ static_cast<uint32_t>(i);
    rec[0] = 0x4E323258u;  // "N22X" magic
    rec[1] = s;
    DWORD written = 0;
    if (!WriteFile(h, rec.data(), kExpertBytes, &written, nullptr) || written != kExpertBytes) {
      CloseHandle(h);
      return false;
    }
  }
  FlushFileBuffers(h);
  CloseHandle(h);
  return true;
}

struct ArmResult {
  std::string name;
  uint32_t requests = 0;
  double total_mb_dec = 0.0;
  double elapsed_ms = 0.0;
  double gbps_dec = 0.0;
  double gibps_bin = 0.0;
  double mean_req_ms = 0.0;
  bool verified = false;
  std::string note;
};

}  // namespace

int wmain(int argc, wchar_t** argv) {
  std::string out_path = argc > 1 ? Narrow(argv[1]) : "reports/m1_4_io_bench.json";
  const std::wstring c_file = L"C:\\promethevs\\raw\\_taylormade_m14_c.n22tmp";
  const std::wstring d_file = L"D:\\promethevs\\raw\\_taylormade_m14_d.n22tmp";

  TempFileGuard guard;
  guard.paths = {c_file, d_file};

  printf("[M1.4] Preparing temporary 4KB-aligned expert packs (%u slots x %.3f MB = %.2f GB/drive) in Defender-excluded dirs...\n",
         kSlotsPerDrive, kExpertBytes / 1e6, (static_cast<double>(kSlotsPerDrive) * kExpertBytes) / 1e9);
  double tw0 = NowMs();
  if (!WritePackFile(c_file, kSlotsPerDrive, 0x6700C000u) || !WritePackFile(d_file, kSlotsPerDrive, 0x6700D000u)) {
    fprintf(stderr, "Failed to write temporary pack files\n");
    return 1;
  }
  printf("  Packs written & flushed in %.2f s\n", (NowMs() - tw0) / 1000.0);

  // Deterministic random expert slot schedule (seed = 6700)
  std::mt19937 rng(6700);
  std::vector<UINT32> slots_c(kReadCountSingle), slots_d(kReadCountSingle);
  for (UINT32 i = 0; i < kReadCountSingle; ++i) {
    slots_c[i] = rng() % kSlotsPerDrive;
    slots_d[i] = rng() % kSlotsPerDrive;
  }

  // Lock RX 6700 XT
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

  // Allocate destination VRAM pool (320 experts * 2.7648 MB = 884.74 MB in DEFAULT heap)
  constexpr UINT64 kDestBytes = static_cast<UINT64>(kReadCountDual) * kExpertBytes;
  auto hDef = Heap(D3D12_HEAP_TYPE_DEFAULT);
  auto hUp = Heap(D3D12_HEAP_TYPE_UPLOAD);
  auto hRb = Heap(D3D12_HEAP_TYPE_READBACK);
  auto dDest = BufDesc(kDestBytes);
  ComPtr<ID3D12Resource> vramDest, rbVerify;
  if (FAILED(dev->CreateCommittedResource(&hDef, D3D12_HEAP_FLAG_NONE, &dDest, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&vramDest)))) return 1;
  auto dVer = BufDesc(64);
  dev->CreateCommittedResource(&hRb, D3D12_HEAP_FLAG_NONE, &dVer, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rbVerify));

  D3D12_COMMAND_QUEUE_DESC cqd{}; cqd.Type = D3D12_COMMAND_LIST_TYPE_COPY;
  ComPtr<ID3D12CommandQueue> copyQ;
  dev->CreateCommandQueue(&cqd, IID_PPV_ARGS(&copyQ));
  ComPtr<ID3D12Fence> fence;
  dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
  HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  UINT64 fv = 0;

  auto verify_vram_slot = [&](ID3D12Resource* res, UINT32 dst_slot, UINT32 expected_src_slot) -> bool {
    ComPtr<ID3D12CommandAllocator> ca; dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY, IID_PPV_ARGS(&ca));
    ComPtr<ID3D12GraphicsCommandList> cl; dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, ca.Get(), nullptr, IID_PPV_ARGS(&cl));
    cl->CopyBufferRegion(rbVerify.Get(), 0, res, static_cast<UINT64>(dst_slot) * kExpertBytes, 64);
    cl->Close();
    ID3D12CommandList* cls[] = {cl.Get()}; copyQ->ExecuteCommandLists(1, cls);
    ++fv; copyQ->Signal(fence.Get(), fv);
    if (fence->GetCompletedValue() < fv) { fence->SetEventOnCompletion(fv, ev); WaitForSingleObject(ev, 10000); }
    void* p = nullptr; D3D12_RANGE rr{0, 16}; rbVerify->Map(0, &rr, &p);
    auto* u = static_cast<const uint32_t*>(p);
    bool ok = (u[0] == 0x4E323258u && u[1] == expected_src_slot);
    D3D12_RANGE none{0, 0}; rbVerify->Unmap(0, &none);
    return ok;
  };

  std::vector<ArmResult> results;
  uint32_t gdeflate_support_flags = 0;

  // ==================== ARM 1: DirectStorage 1.3.0 ====================
  printf("\n[Arm 1] DirectStorage 1.3.0 (BypassIO -> DEFAULT VRAM)\n");
  {
    DSTORAGE_CONFIGURATION1 cfg{};  // default: BypassIO enabled, OS submit threads
    DStorageSetConfiguration1(&cfg);

    ComPtr<IDStorageFactory> dsf;
    HRESULT hr = DStorageGetFactory(IID_PPV_ARGS(&dsf));
    if (SUCCEEDED(hr)) {
      dsf->SetStagingBufferSize(64 * 1024 * 1024);  // 64 MiB staging pool
      ComPtr<IDStorageFile> fc, fd;
      HRESULT hrc = dsf->OpenFile(c_file.c_str(), IID_PPV_ARGS(&fc));
      HRESULT hrd = dsf->OpenFile(d_file.c_str(), IID_PPV_ARGS(&fd));

      DSTORAGE_QUEUE_DESC qd{};
      qd.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
      qd.Capacity = DSTORAGE_MAX_QUEUE_CAPACITY;
      qd.Priority = DSTORAGE_PRIORITY_HIGH;
      qd.Device = dev.Get();

      ComPtr<IDStorageQueue2> dsq_c, dsq_d;
      dsf->CreateQueue(&qd, IID_PPV_ARGS(&dsq_c));
      dsf->CreateQueue(&qd, IID_PPV_ARGS(&dsq_d));

      if (dsq_c && SUCCEEDED(hrc) && SUCCEEDED(hrd)) {
        gdeflate_support_flags = static_cast<uint32_t>(dsq_c->GetCompressionSupport(DSTORAGE_COMPRESSION_FORMAT_GDEFLATE));
        printf("  DirectStorage GDeflate compression support mask = 0x%X (GPU_OPT=%d, GPU_FALLBACK=%d, CPU_FALLBACK=%d)\n",
               gdeflate_support_flags,
               (gdeflate_support_flags & DSTORAGE_COMPRESSION_SUPPORT_GPU_OPTIMIZED) != 0,
               (gdeflate_support_flags & DSTORAGE_COMPRESSION_SUPPORT_GPU_FALLBACK) != 0,
               (gdeflate_support_flags & DSTORAGE_COMPRESSION_SUPPORT_CPU_FALLBACK) != 0);

        // Independent fences for C: and D: queues so dual-drive striping runs 100% concurrently
        ComPtr<ID3D12Fence> fc_fence, fd_fence;
        dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fc_fence));
        dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fd_fence));
        HANDLE ev_c = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        HANDLE ev_d = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        UINT64 fvc = 0, fvd = 0;

        auto bench_ds = [&](const char* name, bool use_c, bool use_d) {
          UINT32 total_reqs = (use_c ? kReadCountSingle : 0) + (use_d ? kReadCountSingle : 0);
          // Warm queue path with 1 request
          double best_ms = 1e9;
          bool ok = false;
          UINT32 last_dst = 0, last_expected = 0;
          for (int rep = 0; rep < 2; ++rep) {
            UINT32 dst_idx = 0;
            double t0 = NowMs();
            for (UINT32 i = 0; i < kReadCountSingle; ++i) {
              if (use_c) {
                DSTORAGE_REQUEST r{};
                r.Options.CompressionFormat = DSTORAGE_COMPRESSION_FORMAT_NONE;
                r.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
                r.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_BUFFER;
                r.Source.File = {fc.Get(), static_cast<UINT64>(slots_c[i]) * kExpertBytes, kExpertBytes};
                r.Destination.Buffer = {vramDest.Get(), static_cast<UINT64>(dst_idx) * kExpertBytes, kExpertBytes};
                last_dst = dst_idx++; last_expected = slots_c[i];
                dsq_c->EnqueueRequest(&r);
              }
              if (use_d) {
                DSTORAGE_REQUEST r{};
                r.Options.CompressionFormat = DSTORAGE_COMPRESSION_FORMAT_NONE;
                r.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
                r.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_BUFFER;
                r.Source.File = {fd.Get(), static_cast<UINT64>(slots_d[i]) * kExpertBytes, kExpertBytes};
                r.Destination.Buffer = {vramDest.Get(), static_cast<UINT64>(dst_idx) * kExpertBytes, kExpertBytes};
                last_dst = dst_idx++; last_expected = slots_d[i];
                dsq_d->EnqueueRequest(&r);
              }
            }
            if (use_c) { ++fvc; dsq_c->EnqueueSignal(fc_fence.Get(), fvc); dsq_c->Submit(); }
            if (use_d) { ++fvd; dsq_d->EnqueueSignal(fd_fence.Get(), fvd); dsq_d->Submit(); }
            if (use_c && fc_fence->GetCompletedValue() < fvc) { fc_fence->SetEventOnCompletion(fvc, ev_c); WaitForSingleObject(ev_c, 30000); }
            if (use_d && fd_fence->GetCompletedValue() < fvd) { fd_fence->SetEventOnCompletion(fvd, ev_d); WaitForSingleObject(ev_d, 30000); }
            double ms = NowMs() - t0;
            best_ms = std::min(best_ms, ms);
          }
          DSTORAGE_ERROR_RECORD er_c{}, er_d{};
          dsq_c->RetrieveErrorRecord(&er_c);
          dsq_d->RetrieveErrorRecord(&er_d);
          ok = (er_c.FailureCount == 0 && er_d.FailureCount == 0) && verify_vram_slot(vramDest.Get(), last_dst, last_expected);

          double bytes = static_cast<double>(total_reqs) * kExpertBytes;
          double gbps = (bytes / 1e9) / (best_ms / 1000.0);
          double gibps = (bytes / (1024.0 * 1024.0 * 1024.0)) / (best_ms / 1000.0);
          printf("  %-40s | %6.2f GB/s (%5.2f GiB/s) | %7.2f ms total | %5.2f ms/expert | verify=%d\n",
                 name, gbps, gibps, best_ms, best_ms / total_reqs, ok);
          results.push_back({name, total_reqs, bytes / 1e6, best_ms, gbps, gibps, best_ms / total_reqs, ok, "DirectStorage 1.3.0 BypassIO -> DEFAULT VRAM"});
        };

        bench_ds("DirectStorage_C_SingleDrive", true, false);
        bench_ds("DirectStorage_D_SingleDrive", false, true);
        bench_ds("DirectStorage_CD_DualStriped", true, true);

        CloseHandle(ev_c); CloseHandle(ev_d);
        dsq_c->Close(); dsq_d->Close();
        fc->Close(); fd->Close();
      }
    }
  }

  // ==================== ARM 2: Win32 Unbuffered ReadFile + DX12 Async COPY Queue ====================
  printf("\n[Arm 2] Zero-Dep Win32 Unbuffered ReadFile + DX12 COPY Queue (4 threads/drive -> UPLOAD ring -> DEFAULT VRAM)\n");
  {
    constexpr UINT32 kRingSlots = 32;  // 32 * 2.76 MB = 88.5 MB pinned UPLOAD staging
    ComPtr<ID3D12Resource> uploadRing;
    auto dUp = BufDesc(static_cast<UINT64>(kRingSlots) * kExpertBytes);
    dev->CreateCommittedResource(&hUp, D3D12_HEAP_FLAG_NONE, &dUp, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&uploadRing));
    uint8_t* ring_ptr = nullptr;
    uploadRing->Map(0, nullptr, reinterpret_cast<void**>(&ring_ptr));

    auto bench_win32_copyq = [&](const char* name, bool use_c, bool use_d) {
      struct Job { const wchar_t* path; UINT32 src_slot; UINT32 dst_slot; };
      std::vector<Job> jobs_c, jobs_d;
      UINT32 dst_idx = 0;
      for (UINT32 i = 0; i < kReadCountSingle; ++i) {
        if (use_c) jobs_c.push_back({c_file.c_str(), slots_c[i], dst_idx++});
        if (use_d) jobs_d.push_back({d_file.c_str(), slots_d[i], dst_idx++});
      }
      UINT32 total_reqs = dst_idx;

      // Each worker thread owns fixed staging slots + its own Copy CommandAllocator/List + Fence
      constexpr int kWorkersPerDrive = 4;
      int n_drives = (use_c ? 1 : 0) + (use_d ? 1 : 0);
      int total_workers = n_drives * kWorkersPerDrive;

      std::atomic<size_t> next_c{0}, next_d{0};
      double t0 = NowMs();
      std::vector<std::thread> threads;
      for (int w = 0; w < total_workers; ++w) {
        bool is_d = (use_c && use_d) ? (w >= kWorkersPerDrive) : use_d;
        const wchar_t* path = is_d ? d_file.c_str() : c_file.c_str();
        auto& job_vec = is_d ? jobs_d : jobs_c;
        auto& cursor = is_d ? next_d : next_c;
        UINT32 stage_slot = static_cast<UINT32>(w);

        threads.emplace_back([&, path, stage_slot]() {
          HANDLE hf = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
          void* io_buf = VirtualAlloc(nullptr, kExpertBytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
          ComPtr<ID3D12CommandAllocator> ca; dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY, IID_PPV_ARGS(&ca));
          ComPtr<ID3D12GraphicsCommandList> cl; dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, ca.Get(), nullptr, IID_PPV_ARGS(&cl));
          cl->Close();
          ComPtr<ID3D12Fence> wf; dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&wf));
          HANDLE wev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
          UINT64 wfv = 0;
          uint8_t* stage_dst = ring_ptr + static_cast<size_t>(stage_slot) * kExpertBytes;

          while (true) {
            size_t idx = cursor.fetch_add(1);
            if (idx >= job_vec.size()) break;
            const auto& j = job_vec[idx];
            LARGE_INTEGER off{}; off.QuadPart = static_cast<LONGLONG>(j.src_slot) * kExpertBytes;
            SetFilePointerEx(hf, off, nullptr, FILE_BEGIN);
            DWORD br = 0;
            ReadFile(hf, io_buf, kExpertBytes, &br, nullptr);
            // Wait previous DMA from our dedicated staging slot before overwriting it
            if (wf->GetCompletedValue() < wfv) { wf->SetEventOnCompletion(wfv, wev); WaitForSingleObject(wev, 10000); }
            memcpy(stage_dst, io_buf, kExpertBytes);
            ca->Reset(); cl->Reset(ca.Get(), nullptr);
            cl->CopyBufferRegion(vramDest.Get(), static_cast<UINT64>(j.dst_slot) * kExpertBytes,
                                 uploadRing.Get(), static_cast<UINT64>(stage_slot) * kExpertBytes, kExpertBytes);
            cl->Close();
            ID3D12CommandList* cls[] = {cl.Get()};
            copyQ->ExecuteCommandLists(1, cls);
            ++wfv; copyQ->Signal(wf.Get(), wfv);
          }
          if (wf->GetCompletedValue() < wfv) { wf->SetEventOnCompletion(wfv, wev); WaitForSingleObject(wev, 10000); }
          CloseHandle(wev);
          VirtualFree(io_buf, 0, MEM_RELEASE);
          CloseHandle(hf);
        });
      }
      for (auto& t : threads) t.join();
      double ms = NowMs() - t0;

      UINT32 check_dst = total_reqs - 1;
      UINT32 check_src = use_d ? slots_d.back() : slots_c.back();
      bool ok = verify_vram_slot(vramDest.Get(), check_dst, check_src);
      double bytes = static_cast<double>(total_reqs) * kExpertBytes;
      double gbps = (bytes / 1e9) / (ms / 1000.0);
      double gibps = (bytes / (1024.0 * 1024.0 * 1024.0)) / (ms / 1000.0);
      printf("  %-40s | %6.2f GB/s (%5.2f GiB/s) | %7.2f ms total | %5.2f ms/expert | verify=%d\n",
             name, gbps, gibps, ms, ms / total_reqs, ok);
      results.push_back({name, total_reqs, bytes / 1e6, ms, gbps, gibps, ms / total_reqs, ok, "Win32 FILE_FLAG_NO_BUFFERING + DX12 CopyQueue"});
    };

    bench_win32_copyq("Win32CopyQ_C_SingleDrive_4T", true, false);
    bench_win32_copyq("Win32CopyQ_D_SingleDrive_4T", false, true);
    bench_win32_copyq("Win32CopyQ_CD_DualStriped_8T", true, true);
    uploadRing->Unmap(0, nullptr);
  }

  // ==================== ARM 3: Zero-Dep Win32 Unbuffered ReadFile + ReBAR (GPU_UPLOAD Heap) ====================
  printf("\n[Arm 3] Zero-Dep Win32 Unbuffered ReadFile -> ReBAR (D3D12_HEAP_TYPE_GPU_UPLOAD VRAM, zero DX12 queues!)\n");
  std::string rebar_direct_readfile_note;
  {
    auto hGpuUp = Heap(static_cast<D3D12_HEAP_TYPE>(5));  // D3D12_HEAP_TYPE_GPU_UPLOAD = 5
    ComPtr<ID3D12Resource> rebarVram;
    HRESULT hrRebar = dev->CreateCommittedResource(&hGpuUp, D3D12_HEAP_FLAG_NONE, &dDest, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&rebarVram));
    if (SUCCEEDED(hrRebar)) {
      uint8_t* bar_ptr = nullptr;
      rebarVram->Map(0, nullptr, reinterpret_cast<void**>(&bar_ptr));

      // Quick probe: does Windows NVMe ReadFile(FILE_FLAG_NO_BUFFERING) DMA straight into PCIe BAR address?
      HANDLE hProbe = CreateFileW(c_file.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
      DWORD br = 0;
      BOOL direct_ok = ReadFile(hProbe, bar_ptr, kExpertBytes, &br, nullptr);
      DWORD direct_err = direct_ok ? 0 : GetLastError();
      CloseHandle(hProbe);
      char nb[128];
      snprintf(nb, sizeof nb, "Direct ReadFile into ReBAR ptr: ok=%d winerr=%lu", direct_ok ? 1 : 0, direct_err);
      rebar_direct_readfile_note = nb;
      printf("  Probe: %s\n", rebar_direct_readfile_note.c_str());

      // Dual-drive 8-thread ReadFile -> ReBAR VRAM (direct if OS allows, otherwise VirtualAlloc + WC memcpy over PCIe 4.0 x16)
      struct Job { UINT32 src_slot; UINT32 dst_slot; };
      std::vector<Job> jobs_c, jobs_d;
      UINT32 dst_idx = 0;
      for (UINT32 i = 0; i < kReadCountSingle; ++i) {
        jobs_c.push_back({slots_c[i], dst_idx++});
        jobs_d.push_back({slots_d[i], dst_idx++});
      }
      std::atomic<size_t> next_c{0}, next_d{0};
      double t0 = NowMs();
      std::vector<std::thread> threads;
      for (int w = 0; w < 8; ++w) {
        bool is_d = (w >= 4);
        const wchar_t* path = is_d ? d_file.c_str() : c_file.c_str();
        auto& job_vec = is_d ? jobs_d : jobs_c;
        auto& cursor = is_d ? next_d : next_c;
        threads.emplace_back([&, path]() {
          HANDLE hf = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
          void* io_buf = direct_ok ? nullptr : VirtualAlloc(nullptr, kExpertBytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
          while (true) {
            size_t idx = cursor.fetch_add(1);
            if (idx >= job_vec.size()) break;
            const auto& j = job_vec[idx];
            LARGE_INTEGER off{}; off.QuadPart = static_cast<LONGLONG>(j.src_slot) * kExpertBytes;
            SetFilePointerEx(hf, off, nullptr, FILE_BEGIN);
            DWORD rbytes = 0;
            uint8_t* dst = bar_ptr + static_cast<size_t>(j.dst_slot) * kExpertBytes;
            if (direct_ok) {
              ReadFile(hf, dst, kExpertBytes, &rbytes, nullptr);
            } else {
              ReadFile(hf, io_buf, kExpertBytes, &rbytes, nullptr);
              memcpy(dst, io_buf, kExpertBytes);
            }
          }
          if (io_buf) VirtualFree(io_buf, 0, MEM_RELEASE);
          CloseHandle(hf);
        });
      }
      for (auto& t : threads) t.join();
      MemoryBarrier();
      double ms = NowMs() - t0;

      bool ok = verify_vram_slot(rebarVram.Get(), kReadCountDual - 1, slots_d.back());
      double bytes = static_cast<double>(kReadCountDual) * kExpertBytes;
      double gbps = (bytes / 1e9) / (ms / 1000.0);
      double gibps = (bytes / (1024.0 * 1024.0 * 1024.0)) / (ms / 1000.0);
      printf("  %-40s | %6.2f GB/s (%5.2f GiB/s) | %7.2f ms total | %5.2f ms/expert | verify=%d\n",
             "Win32ReBAR_CD_DualStriped_8T", gbps, gibps, ms, ms / kReadCountDual, ok);
      results.push_back({"Win32ReBAR_CD_DualStriped_8T", kReadCountDual, bytes / 1e6, ms, gbps, gibps, ms / kReadCountDual, ok, rebar_direct_readfile_note});
      rebarVram->Unmap(0, nullptr);
    }
  }

  // Write JSON report
  time_t now = time(nullptr);
  char ts[32]; tm lt{}; localtime_s(&lt, &now); strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%S", &lt);
  std::ofstream f(out_path, std::ios::binary);
  f << "{\n"
    << "  \"tool\": \"Taylormade n22_m14_io\",\n"
    << "  \"timestamp_local\": \"" << ts << "\",\n"
    << "  \"expert_record_bytes\": " << kExpertBytes << ",\n"
    << "  \"slots_per_drive\": " << kSlotsPerDrive << ",\n"
    << "  \"dstorage_gdeflate_support_mask\": " << gdeflate_support_flags << ",\n"
    << "  \"rebar_direct_readfile_probe\": \"" << rebar_direct_readfile_note << "\",\n"
    << "  \"arms\": [\n";
  for (size_t i = 0; i < results.size(); ++i) {
    const auto& r = results[i];
    char line[512];
    snprintf(line, sizeof line,
             "    {\"name\": \"%s\", \"requests\": %u, \"total_mb_dec\": %.2f, \"elapsed_ms\": %.2f, \"gbps_dec\": %.2f, \"gibps_bin\": %.2f, \"mean_req_ms\": %.3f, \"verified\": %s, \"note\": \"%s\"}%s\n",
             r.name.c_str(), r.requests, r.total_mb_dec, r.elapsed_ms, r.gbps_dec, r.gibps_bin, r.mean_req_ms,
             r.verified ? "true" : "false", r.note.c_str(), i + 1 < results.size() ? "," : "");
    f << line;
  }
  f << "  ]\n}\n";
  CloseHandle(ev);
  printf("  Saved: %s (cleaning up temporary pack files...)\n", out_path.c_str());
  return 0;
}
