// n22_gemm_m4_probe - Q8_G32 M=4 GEMM vs four M=1 GEMVs on real layer weights.
//
// Gate for the dense half of the prefill plan: a chunked prefill reuses each
// weight byte across four tokens. This probe measures whether an M=4 GEMM beats
// four single-token GEMVs by enough to justify the T-wide layer refactor
// (acceptance bar: >= 1.6x per token, bit-identical output).
//
//   n22_gemm_m4_probe [out_json]

#include "core/layer_runtime.h"

#include "m3_gemm_q8_m4.h"

#include <windows.h>
#include <wrl/client.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

  std::string out_path = "reports/m4_gemm_probe.json";
  if (argc > 1) {
    int n = WideCharToMultiByte(CP_UTF8, 0, argv[1], -1, nullptr, 0, nullptr, nullptr);
    out_path.assign(n > 1 ? n - 1 : 0, '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, argv[1], -1, out_path.data(), n, nullptr, nullptr);
  }

  std::string err;
  Dx12Context dx;
  if (!dx.Init(5800ull * 1024 * 1024, err)) {
    std::fprintf(stderr, "Dx12Context::Init failed: %s\n", err.c_str());
    return 1;
  }
  CpuAvx2Worker cpu;

  ModelSpec sp;
  if (!LoadModelSpec("specs/qwen38_flash_next.model_spec.json", sp, err)) return 1;
  LayerWeightsRaw l0_raw;
  if (!LoadTmfxFixture("test_data/qwen38_m2/layer0_gdn.bin", 0, l0_raw, err)) return 1;

  std::vector<uint32_t> exps;
  {
    const std::string pfx = "mlp.experts.gate_up_proj.";
    for (const auto& [k, _] : l0_raw.tensors)
      if (k.rfind(pfx, 0) == 0) exps.push_back(static_cast<uint32_t>(std::stoul(k.substr(pfx.size()))));
    std::sort(exps.begin(), exps.end());
  }

  fs::create_directories("test_data/verify");
  PackedLayerPackage pkg;
  double pack_rms = 0.0;
  if (!BuildAndUploadLayer(dx, sp, LayerType::LinearAttention, l0_raw, exps, 3u,
                           "test_data/verify/gemm_m4_l0.n22", pkg, pack_rms, err, false)) {
    std::fprintf(stderr, "Layer pack failed: %s\n", err.c_str());
    return 1;
  }

  // Largest Q8 dense matrix in the layer (attention in-proj or shared expert).
  const GpuMatrixView* mv = nullptr;
  std::string mv_name;
  for (const auto& [nm, v] : pkg.gpu_views) {
    if (v.q != QuantType::Q8_G32) continue;
    if (!mv || static_cast<uint64_t>(v.rows) * v.cols >
                   static_cast<uint64_t>(mv->rows) * mv->cols) {
      mv = &v;
      mv_name = nm;
    }
  }
  if (!mv) {
    std::fprintf(stderr, "no Q8_G32 matrix in fixture\n");
    return 1;
  }
  const uint32_t N = mv->rows, K = mv->cols, G = K / 32u;
  std::printf("[gemm_m4] matrix=%s N=%u K=%u G=%u\n", mv_name.c_str(), N, K, G);

  Microsoft::WRL::ComPtr<ID3D12PipelineState> pso_m4;
  {
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = dx.root_sig.Get();
    pd.CS = {g_m3_gemm_q8_m4, sizeof g_m3_gemm_q8_m4};
    if (FAILED(dx.dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso_m4)))) {
      std::fprintf(stderr, "M=4 PSO creation failed\n");
      return 1;
    }
  }

  std::mt19937 rng(6700);
  std::normal_distribution<float> dist(0.0f, 0.05f);
  std::vector<float> x(4ull * K);
  for (auto& v : x) v = dist(rng);

  GpuBuffer b_x = dx.CreateBuffer(4ull * K * 4ull, D3D12_HEAP_TYPE_DEFAULT,
                                  D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
  dx.UploadImmediate(b_x, x.data(), x.size() * 4ull);

  auto mk_out = [&](uint64_t elems) {
    return dx.CreateBuffer(elems * 4ull, D3D12_HEAP_TYPE_DEFAULT,
                           D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  };
  GpuBuffer y_m1 = mk_out(4ull * N);  // four M=1 results, one row each
  GpuBuffer y_m4 = mk_out(4ull * N);  // one M=4 result

  auto emit_m1 = [&](uint32_t row) {
    dx.list->SetPipelineState(dx.pso_gemv_q8.Get());
    uint32_t c[4] = {N, K, G, 0u};
    dx.list->SetComputeRoot32BitConstants(0, 4, c, 0);
    dx.list->SetComputeRootShaderResourceView(1, mv->w_va);
    dx.list->SetComputeRootShaderResourceView(2, mv->s_va);
    dx.list->SetComputeRootShaderResourceView(3, b_x.va + static_cast<uint64_t>(row) * K * 4ull);
    dx.list->SetComputeRootUnorderedAccessView(9, y_m1.va + static_cast<uint64_t>(row) * N * 4ull);
    dx.list->Dispatch((N + 31u) / 32u, 1, 1);
  };

  auto emit_m4 = [&]() {
    dx.list->SetPipelineState(pso_m4.Get());
    uint32_t c[4] = {N, K, G, 4u};
    dx.list->SetComputeRoot32BitConstants(0, 4, c, 0);
    dx.list->SetComputeRootShaderResourceView(1, mv->w_va);
    dx.list->SetComputeRootShaderResourceView(2, mv->s_va);
    dx.list->SetComputeRootShaderResourceView(3, b_x.va);
    dx.list->SetComputeRootUnorderedAccessView(9, y_m4.va);
    dx.list->Dispatch((N + 31u) / 32u, 1, 1);
  };

  // MALL flush: the working set fits in the 96 MB Infinity Cache, so stream a
  // >96 MB dummy read before each timed arm (same trick as m3_4_m2_probe).
  constexpr uint32_t kFlushRows = 40000u;
  GpuBuffer fl_w = dx.CreateBuffer(static_cast<uint64_t>(kFlushRows) * K, D3D12_HEAP_TYPE_DEFAULT,
                                   D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
  GpuBuffer fl_s = dx.CreateBuffer(static_cast<uint64_t>(kFlushRows) * G * 2ull,
                                   D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE,
                                   D3D12_RESOURCE_STATE_COPY_DEST);
  {
    std::vector<uint8_t> zw(static_cast<size_t>(kFlushRows) * K, 1u);
    std::vector<uint16_t> zs(static_cast<size_t>(kFlushRows) * G, 0x3800u);
    dx.UploadImmediate(fl_w, zw.data(), zw.size());
    dx.UploadImmediate(fl_s, zs.data(), zs.size() * 2ull);
  }
  GpuBuffer y_flush = mk_out(kFlushRows);
  auto emit_flush = [&]() {
    dx.list->SetPipelineState(dx.pso_gemv_q8.Get());
    uint32_t c[4] = {kFlushRows, K, G, 0u};
    dx.list->SetComputeRoot32BitConstants(0, 4, c, 0);
    dx.list->SetComputeRootShaderResourceView(1, fl_w.va);
    dx.list->SetComputeRootShaderResourceView(2, fl_s.va);
    dx.list->SetComputeRootShaderResourceView(3, b_x.va);
    dx.list->SetComputeRootUnorderedAccessView(9, y_flush.va);
    dx.list->Dispatch((kFlushRows + 31u) / 32u, 1, 1);
  };

  // ---- Exactness: four M=1 passes vs one M=4 pass ----
  dx.BeginList();
  for (uint32_t r = 0; r < 4; ++r) emit_m1(r);
  dx.SubmitAndWait();
  std::vector<float> h1(4ull * N), h4(4ull * N);
  dx.ReadbackImmediate(y_m1, h1.data(), h1.size() * 4ull);
  std::printf("[gemm_m4] after M1: y[0]=%.6f y[1]=%.6f dev_removed=0x%08x\n", h1[0], h1[1],
              static_cast<unsigned>(dx.dev->GetDeviceRemovedReason()));

  dx.BeginList();
  emit_m4();
  dx.SubmitAndWait();
  dx.ReadbackImmediate(y_m4, h4.data(), h4.size() * 4ull);
  std::printf("[gemm_m4] after M4: y[0]=%.6f y[1]=%.6f dev_removed=0x%08x\n", h4[0], h4[1],
              static_cast<unsigned>(dx.dev->GetDeviceRemovedReason()));
  double max_abs = 0.0;
  double max_rel = 0.0;
  for (size_t i = 0; i < h1.size(); ++i) {
    const double d = std::fabs(static_cast<double>(h1[i]) - static_cast<double>(h4[i]));
    if (d > max_abs) max_abs = d;
    const double denom = std::fabs(static_cast<double>(h1[i])) + 1e-6;
    if (d / denom > max_rel) max_rel = d / denom;
  }
  const bool exact = (max_abs <= 1e-5);
  std::printf("[gemm_m4] y_m1[0]=%.6f y_m4[0]=%.6f y_m1[last]=%.6f\n", h1[0], h4[0], h1.back());
  std::printf("[gemm_m4] exactness max_abs=%.3e max_rel=%.3e exact=%s\n", max_abs, max_rel,
              exact ? "true" : "false");

  // ---- Timing ----
  constexpr int kWarm = 8, kReps = 40;
  for (int i = 0; i < kWarm; ++i) {
    dx.BeginList(); emit_flush(); emit_m4(); dx.SubmitAndWait();
    dx.BeginList(); emit_flush(); for (uint32_t r = 0; r < 4; ++r) emit_m1(r); dx.SubmitAndWait();
  }
  double m1_ms = 0.0, m4_ms = 0.0;
  for (int rep = 0; rep < kReps; ++rep) {
    if (rep % 2 == 0) {
      dx.BeginList(); emit_flush(); const double t0 = NowMs();
      for (uint32_t r = 0; r < 4; ++r) emit_m1(r);
      dx.SubmitAndWait(); m1_ms += NowMs() - t0;

      dx.BeginList(); emit_flush(); const double t1 = NowMs();
      emit_m4();
      dx.SubmitAndWait(); m4_ms += NowMs() - t1;
    } else {
      dx.BeginList(); emit_flush(); const double t0 = NowMs();
      emit_m4();
      dx.SubmitAndWait(); m4_ms += NowMs() - t0;

      dx.BeginList(); emit_flush(); const double t1 = NowMs();
      for (uint32_t r = 0; r < 4; ++r) emit_m1(r);
      dx.SubmitAndWait(); m1_ms += NowMs() - t1;
    }
  }
  m1_ms /= kReps;
  m4_ms /= kReps;
  const double m1_tok = m1_ms / 4.0;
  const double m4_tok = m4_ms / 4.0;
  // Weight bytes streamed per arm: M=1 reads W once per token, M=4 once per four.
  const double w_bytes = static_cast<double>(N) * K + static_cast<double>(N) * G * 2.0;
  const double gbs_m1 = (4.0 * w_bytes) / (m1_ms * 1e6);  // arm traffic / arm time
  const double gbs_m4 = w_bytes / (m4_ms * 1e6);
  std::printf("[gemm_m4] TIMING m1_4tok_ms=%.4f m4_4tok_ms=%.4f per_token_m1=%.5f "
              "per_token_m4=%.5f speedup=%.3f arm_gbs_m1=%.1f arm_gbs_m4=%.1f\n",
              m1_ms, m4_ms, m1_tok, m4_tok, m4_tok > 0.0 ? m1_tok / m4_tok : 0.0, gbs_m1, gbs_m4);

  std::ofstream f(out_path);
  if (f) {
    f << "{\n  \"tool\": \"Taylormade n22_gemm_m4_probe\",\n";
    f << "  \"matrix\": \"" << mv_name << "\",\n  \"N\": " << N << ",\n  \"K\": " << K
      << ",\n  \"M\": 4,\n";
    f << "  \"exact\": " << (exact ? "true" : "false") << ",\n";
    f << "  \"max_abs_err\": " << max_abs << ",\n  \"max_rel_err\": " << max_rel << ",\n";
    f << "  \"m1_4tok_ms\": " << m1_ms << ",\n  \"m4_4tok_ms\": " << m4_ms << ",\n";
    f << "  \"per_token_m1_ms\": " << m1_tok << ",\n  \"per_token_m4_ms\": " << m4_tok << ",\n";
    f << "  \"speedup\": " << (m4_tok > 0.0 ? m1_tok / m4_tok : 0.0) << ",\n";
    f << "  \"arm_gbs_m1\": " << gbs_m1 << ",\n  \"arm_gbs_m4\": " << gbs_m4 << "\n}\n";
    std::printf("[gemm_m4] wrote %s\n", out_path.c_str());
  }
  return exact ? 0 : 2;
}
