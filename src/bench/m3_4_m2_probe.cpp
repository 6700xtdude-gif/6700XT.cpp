// Taylormade M3.4 - MTP k=2 dense-path feasibility probe (SPEC-002 §7 M3 / M4 prep).
//
// Question: if a draft pair is verified in one pass, does the Q8 dense GEMM cost
// per token actually halve? Runs the two largest GDN dense projections at M=1
// (two separate passes) and at M=2 (one pass, two activation rows), tight-loop,
// then checks the M=2 result against the M=1 result element-wise.

#include "core/layer_runtime.h"

#include "m3_gemm_q8_m2.h"
#include "m3_gemm_q8_m2_v2.h"

#include <windows.h>
#include <wrl/client.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace tmade {
namespace {

double NowMs() {
  static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }();
  LARGE_INTEGER c;
  QueryPerformanceCounter(&c);
  return 1000.0 * static_cast<double>(c.QuadPart) / static_cast<double>(f.QuadPart);
}

}  // namespace
}  // namespace tmade

int wmain(int argc, wchar_t** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  using namespace tmade;

  std::string out_path = "reports/m3_4_m2_probe.json";
  if (argc > 1) {
    int n = WideCharToMultiByte(CP_UTF8, 0, argv[1], -1, nullptr, 0, nullptr, nullptr);
    out_path.assign(n > 1 ? n - 1 : 0, '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, argv[1], -1, out_path.data(), n, nullptr, nullptr);
  }

  std::string err;
  Dx12Context dx;
  if (!dx.Init(5800ull * 1024 * 1024, err)) {
    fprintf(stderr, "Dx12Context::Init failed: %s\n", err.c_str());
    return 1;
  }
  CpuAvx2Worker cpu;

  ModelSpec sp;
  if (!LoadModelSpec("specs/qwen38_flash_next.model_spec.json", sp, err)) {
    fprintf(stderr, "LoadModelSpec failed: %s\n", err.c_str());
    return 1;
  }
  LayerWeightsRaw l0_raw;
  if (!LoadTmfxFixture("test_data/qwen38_m2/layer0_gdn.bin", 0, l0_raw, err)) {
    fprintf(stderr, "Fixture load failed: %s\n", err.c_str());
    return 1;
  }
  std::vector<uint32_t> l0_exps;
  {
    const std::string pfx = "mlp.experts.gate_up_proj.";
    for (const auto& [k, _] : l0_raw.tensors)
      if (k.rfind(pfx, 0) == 0) l0_exps.push_back(static_cast<uint32_t>(std::stoul(k.substr(pfx.size()))));
    std::sort(l0_exps.begin(), l0_exps.end());
  }

  fs::create_directories("test_data/verify");
  PackedLayerPackage pkg;
  double pack_rms = 0.0;
  if (!BuildAndUploadLayer(dx, sp, LayerType::LinearAttention, l0_raw, l0_exps, 3u,
                           "test_data/verify/m34_l0.n22", pkg, pack_rms, err, false)) {
    fprintf(stderr, "Layer pack failed: %s\n", err.c_str());
    return 1;
  }

  Microsoft::WRL::ComPtr<ID3D12PipelineState> pso_m2, pso_m2v2;
  {
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = dx.root_sig.Get();
    pd.CS = {g_m3_gemm_q8_m2, sizeof g_m3_gemm_q8_m2};
    if (FAILED(dx.dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso_m2)))) {
      fprintf(stderr, "M=2 PSO creation failed\n");
      return 1;
    }
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd2 = pd;
    pd2.CS = {g_m3_gemm_q8_m2_v2, sizeof g_m3_gemm_q8_m2_v2};
    if (FAILED(dx.dev->CreateComputePipelineState(&pd2, IID_PPV_ARGS(&pso_m2v2)))) {
      fprintf(stderr, "M=2 v2 PSO creation failed\n");
      return 1;
    }
  }

  const char* names[] = {"linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight"};
  constexpr uint32_t kMats = 2;
  uint32_t max_n = 0;
  uint32_t K = sp.hidden_size;
  for (const char* nm : names) {
    const auto& mv = pkg.gpu_views.at(nm);
    max_n = std::max(max_n, mv.rows);
    K = mv.cols;
  }

  std::mt19937 rng(6700);
  std::normal_distribution<float> dist(0.0f, 0.05f);
  std::vector<float> x0(K), x1(K);
  for (auto& v : x0) v = dist(rng);
  for (auto& v : x1) v = dist(rng);

  GpuBuffer b_x0 = dx.CreateBuffer(K * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE,
                                   D3D12_RESOURCE_STATE_COPY_DEST);
  GpuBuffer b_x1 = dx.CreateBuffer(K * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE,
                                   D3D12_RESOURCE_STATE_COPY_DEST);
  GpuBuffer b_x2 = dx.CreateBuffer(2ull * K * 4ull, D3D12_HEAP_TYPE_DEFAULT,
                                   D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
  dx.UploadImmediate(b_x0, x0.data(), K * 4ull);
  dx.UploadImmediate(b_x1, x1.data(), K * 4ull);
  {
    std::vector<float> both(2ull * K);
    std::memcpy(both.data(), x0.data(), K * 4ull);
    std::memcpy(both.data() + K, x1.data(), K * 4ull);
    dx.UploadImmediate(b_x2, both.data(), both.size() * 4ull);
  }

  auto mk_out = [&](uint64_t elems) {
    return dx.CreateBuffer(elems * 4ull, D3D12_HEAP_TYPE_DEFAULT,
                           D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
  };
  GpuBuffer y_0 = mk_out(max_n);        // M=1 result for row 0
  GpuBuffer y_1 = mk_out(max_n);        // M=1 result for row 1
  GpuBuffer y_2 = mk_out(2ull * max_n); // M=2 result (both rows)

  // MALL flush: the 42.5 MiB working set fits in the 96 MB Infinity Cache, which
  // makes the naive loop report up to 417 GB/s (above the 384 GB/s wire limit).
  // Evict with ~256 MiB of Q8 reads before every timed arm so we measure streaming.
  constexpr uint32_t kFlushRows = 100000u;
  const uint32_t G = K / 32u;
  GpuBuffer fl_w = dx.CreateBuffer(static_cast<uint64_t>(kFlushRows) * K,
                                   D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE,
                                   D3D12_RESOURCE_STATE_COPY_DEST);
  GpuBuffer fl_s = dx.CreateBuffer(static_cast<uint64_t>(kFlushRows) * G * 2ull,
                                   D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE,
                                   D3D12_RESOURCE_STATE_COPY_DEST);
  {
    std::vector<uint8_t> zw(static_cast<size_t>(kFlushRows) * K, 1u);
    std::vector<uint16_t> zs(static_cast<size_t>(kFlushRows) * G, 0x3800u);
    dx.UploadImmediate(fl_w, zw.data(), zw.size());
    dx.UploadImmediate(fl_s, zs.data(), zs.size() * 2ull);
  }

  GpuBuffer y_flush = dx.CreateBuffer(static_cast<uint64_t>(kFlushRows) * 4ull,
                                      D3D12_HEAP_TYPE_DEFAULT,
                                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                      D3D12_RESOURCE_STATE_COMMON);

  auto emit_flush = [&]() {
    dx.list->SetPipelineState(dx.pso_gemv_q8.Get());
    uint32_t c[4] = {kFlushRows, K, G, 0u};
    dx.list->SetComputeRoot32BitConstants(0, 4, c, 0);
    dx.list->SetComputeRootShaderResourceView(1, fl_w.va);
    dx.list->SetComputeRootShaderResourceView(2, fl_s.va);
    dx.list->SetComputeRootShaderResourceView(3, b_x0.va);
    dx.list->SetComputeRootUnorderedAccessView(9, y_flush.va);
    dx.list->Dispatch((kFlushRows + 31u) / 32u, 1, 1);
  };


  auto emit_m1 = [&](const GpuMatrixView& mv, D3D12_GPU_VIRTUAL_ADDRESS x, D3D12_GPU_VIRTUAL_ADDRESS y) {
    dx.list->SetPipelineState(dx.pso_gemv_q8.Get());
    uint32_t c[4] = {mv.rows, mv.cols, mv.cols / 32u, 0u};
    dx.list->SetComputeRoot32BitConstants(0, 4, c, 0);
    dx.list->SetComputeRootShaderResourceView(1, mv.w_va);
    dx.list->SetComputeRootShaderResourceView(2, mv.s_va);
    dx.list->SetComputeRootShaderResourceView(3, x);
    dx.list->SetComputeRootUnorderedAccessView(9, y);
    dx.list->Dispatch((mv.rows + 31u) / 32u, 1, 1);
  };
  auto emit_m2 = [&](const GpuMatrixView& mv, D3D12_GPU_VIRTUAL_ADDRESS x2,
                     D3D12_GPU_VIRTUAL_ADDRESS y2, bool v2 = false) {
    dx.list->SetPipelineState(v2 ? pso_m2v2.Get() : pso_m2.Get());
    uint32_t c[4] = {mv.rows, mv.cols, mv.cols / 32u, 2u};
    dx.list->SetComputeRoot32BitConstants(0, 4, c, 0);
    dx.list->SetComputeRootShaderResourceView(1, mv.w_va);
    dx.list->SetComputeRootShaderResourceView(2, mv.s_va);
    dx.list->SetComputeRootShaderResourceView(3, x2);
    dx.list->SetComputeRootUnorderedAccessView(9, y2);
    dx.list->Dispatch((mv.rows + 31u) / 32u, 1, 1);
  };

  // Correctness: M=2 must reproduce both M=1 rows.
  for (const char* nm : names) {
    const auto& mv = pkg.gpu_views.at(nm);
    dx.BeginList();
    emit_m1(mv, b_x0.va, y_0.va);
    emit_m1(mv, b_x1.va, y_1.va);
    emit_m2(mv, b_x2.va, y_2.va);
    dx.SubmitAndWait();
    std::vector<float> v1(2ull * mv.rows);
    dx.ReadbackImmediate(y_2, v1.data(), v1.size() * 4ull);
    dx.BeginList();
    emit_m2(mv, b_x2.va, y_2.va, true);
    dx.SubmitAndWait();

    std::vector<float> r0(mv.rows), r1(mv.rows), r2(2ull * mv.rows);
    dx.ReadbackImmediate(y_0, r0.data(), r0.size() * 4ull);
    dx.ReadbackImmediate(y_1, r1.data(), r1.size() * 4ull);
    dx.ReadbackImmediate(y_2, r2.data(), r2.size() * 4ull);
    double max_diff = 0.0, v2_vs_v1 = 0.0;
    for (uint32_t i = 0; i < mv.rows; ++i) {
      max_diff = std::max(max_diff, std::abs(static_cast<double>(r0[i]) - r2[i]));
      max_diff = std::max(max_diff, std::abs(static_cast<double>(r1[i]) - r2[mv.rows + i]));
      v2_vs_v1 = std::max(v2_vs_v1, std::abs(static_cast<double>(v1[i]) - r2[i]));
      v2_vs_v1 = std::max(v2_vs_v1, std::abs(static_cast<double>(v1[mv.rows + i]) - r2[mv.rows + i]));
    }
    printf("[M3.4] %-34s v2 vs v1 max_abs_diff=%.3e\n", nm, v2_vs_v1);
    printf("[M3.4] %-34s N=%5u K=%u  M=2 vs M=1 max_abs_diff=%.3e %s\n", nm, mv.rows, mv.cols,
           max_diff, max_diff < 1e-5 ? "MATCH" : "MISMATCH");
    if (max_diff >= 1e-5) return 3;
  }

  constexpr int kWarm = 8, kReps = 40;
  std::vector<double> t1, t2, t3;
  for (int i = 0; i < kWarm + kReps; ++i) {
    dx.BeginList(); emit_flush(); dx.SubmitAndWait();
    double a = NowMs();
    dx.BeginList();
    for (const char* nm : names) {
      const auto& mv = pkg.gpu_views.at(nm);
      emit_m1(mv, b_x0.va, y_0.va);
      emit_m1(mv, b_x1.va, y_1.va);
    }
    dx.SubmitAndWait();
    double d1 = NowMs() - a;

    dx.BeginList(); emit_flush(); dx.SubmitAndWait();
    a = NowMs();
    dx.BeginList();
    for (const char* nm : names) emit_m2(pkg.gpu_views.at(nm), b_x2.va, y_2.va);
    dx.SubmitAndWait();
    double d2 = NowMs() - a;

    dx.BeginList(); emit_flush(); dx.SubmitAndWait();
    a = NowMs();
    dx.BeginList();
    for (const char* nm : names) emit_m2(pkg.gpu_views.at(nm), b_x2.va, y_2.va, true);
    dx.SubmitAndWait();
    double d3 = NowMs() - a;

    if (i >= kWarm) { t1.push_back(d1); t2.push_back(d2); t3.push_back(d3); }
  }
  auto med = [](std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  double m1 = med(t1), m2 = med(t2), m3 = med(t3);
  double m1_per_tok = m1 / 2.0, m2_per_tok = m2 / 2.0;

  uint64_t bytes = 0;
  for (const char* nm : names) {
    const auto* e = pkg.n22.Find(nm);
    bytes += e->weights_bytes + e->scales_bytes;
  }
  double m1_gbs = static_cast<double>(bytes) * 2.0 / (m1 * 1e6);  // two passes
  double m2_gbs = static_cast<double>(bytes) / (m2 * 1e6);        // one pass

  printf("\n[M3.4] dense pair (%s + %s), %.1f MiB of Q8 weights\n", names[0], names[1],
         static_cast<double>(bytes) / (1024.0 * 1024.0));
  double m3_per_tok = m3 / 2.0;
  double m3_gbs = static_cast<double>(bytes) / (m3 * 1e6);
  printf("  [MALL flushed before each arm]\n");
  printf("  M=1 (2 passes) : %7.3f ms/pair  %7.3f ms/token  %6.1f GB/s\n", m1, m1_per_tok, m1_gbs);
  printf("  M=2 v1 scalar  : %7.3f ms/pair  %7.3f ms/token  %6.1f GB/s\n", m2, m2_per_tok, m2_gbs);
  printf("  M=2 v2 float4  : %7.3f ms/pair  %7.3f ms/token  %6.1f GB/s\n", m3, m3_per_tok, m3_gbs);
  printf("  gain v1 %.2fx | v2 %.2fx over M=1\n", m1_per_tok / m2_per_tok, m1_per_tok / m3_per_tok);

  fs::create_directories(fs::path(out_path).parent_path());
  time_t now = time(nullptr);
  char ts[32]; tm lt{}; localtime_s(&lt, &now); strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%S", &lt);
  double uptime_min = static_cast<double>(GetTickCount64()) / 60000.0;
  double vd = 0.0, vs = 0.0;
  dx.QueryVram(vd, vs);

  std::ofstream jf(out_path, std::ios::binary);
  jf << "{\n"
     << "  \"tool\": \"Taylormade n22_m34_m2_probe\",\n"
     << "  \"timestamp_local\": \"" << ts << "\",\n"
     << "  \"spec_sha256\": \"" << sp.spec_sha256 << "\",\n"
     << "  \"i5_preflight\": {\"host_uptime_min\": " << uptime_min
     << ", \"vram_dedicated_mib\": " << vd << ", \"vram_shared_mib\": " << vs
     << ", \"vram_under_10800_mib\": " << (vd < 10800.0 ? "true" : "false") << "},\n"
     << "  \"config\": {\"matrices\": [\"" << names[0] << "\", \"" << names[1] << "\"]"
     << ", \"q8_weight_bytes\": " << bytes << ", \"warmup\": " << kWarm
     << ", \"reps\": " << kReps << ", \"seed\": 6700},\n"
     << "  \"m1_two_passes\": {\"ms_per_pair\": " << m1 << ", \"ms_per_token\": " << m1_per_tok
     << ", \"gb_s\": " << m1_gbs << ", \"dispatches_per_pair\": 4},\n"
     << "  \"m2_one_pass\": {\"ms_per_pair\": " << m2 << ", \"ms_per_token\": " << m2_per_tok
     << ", \"gb_s\": " << m2_gbs << ", \"dispatches_per_pair\": 2},\n"
     << "  \"m2_v2_float4\": {\"ms_per_pair\": " << m3 << ", \"ms_per_token\": " << m3_per_tok
     << ", \"gb_s\": " << m3_gbs << "},\n"
     << "  \"per_token_gain_v1_x\": " << (m1_per_tok / m2_per_tok) << ",\n"
     << "  \"per_token_gain_v2_x\": " << (m1_per_tok / m3_per_tok) << ",\n"
     << "  \"m2_exact_match\": true\n}\n";
  printf("[M3.4] Report -> %s\n", out_path.c_str());
  return 0;
}
