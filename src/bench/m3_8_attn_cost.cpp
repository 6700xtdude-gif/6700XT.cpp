// Taylormade M3.8 - QSA attention cost attribution.
//
// Before building a two-position block-verify attention kernel, measure what the
// attention dispatch actually costs relative to the layer's projections. The QSA
// GQA reduction runs in a single thread per Q head, so if it dominates, the answer
// is to parallelise it, not to batch two positions through it.

#include "core/layer_runtime.h"

#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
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

  std::string out_path = "reports/m3_8_attn_cost.json";
  if (argc > 1) {
    int n = WideCharToMultiByte(CP_UTF8, 0, argv[1], -1, nullptr, 0, nullptr, nullptr);
    out_path.assign(n > 1 ? n - 1 : 0, '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, argv[1], -1, out_path.data(), n, nullptr, nullptr);
  }

  std::string err;
  Dx12Context dx;
  if (!dx.Init(5800ull * 1024 * 1024, err)) return 1;
  CpuAvx2Worker cpu;
  ModelSpec sp;
  if (!LoadModelSpec("specs/qwen38_flash_next.model_spec.json", sp, err)) return 1;
  LayerWeightsRaw l3_raw;
  if (!LoadTmfxFixture("test_data/qwen38_m2/layer3_qsa.bin", 3, l3_raw, err)) return 1;

  std::vector<uint32_t> l3_exps;
  {
    const std::string pfx = "mlp.experts.gate_up_proj.";
    for (const auto& [k, _] : l3_raw.tensors)
      if (k.rfind(pfx, 0) == 0) l3_exps.push_back(static_cast<uint32_t>(std::stoul(k.substr(pfx.size()))));
    std::sort(l3_exps.begin(), l3_exps.end());
  }

  fs::create_directories("test_data/verify");
  PackedLayerPackage pkg;
  double rms = 0.0;
  if (!BuildAndUploadLayer(dx, sp, LayerType::IndexedAttention, l3_raw, l3_exps, 3u,
                           "test_data/verify/m38_l3.n22", pkg, rms, err, false)) return 1;

  std::vector<uint32_t> hot(l3_exps.begin(), l3_exps.begin() + 3);
  TaylormadeLayerRunner r;
  if (!r.Init(&dx, &cpu, sp, LayerType::IndexedAttention, &pkg, hot, 64u)) return 1;
  r.SetExpertSubsetMode(true);
  r.SetExpertAvailableMask(l3_exps);

  std::vector<float> hstate(sp.hc_hidden_size(), 0.01f);
  r.UploadHyper(hstate);

  constexpr int kWarm = 8, kReps = 40;
  std::vector<double> t_full, t_noattn;
  for (int i = 0; i < kWarm + kReps; ++i) {
    const uint32_t pos = static_cast<uint32_t>(i % 48) + 8u;

    r.SetSkipQsaAttention(false);
    double a = NowMs();
    dx.BeginList(); r.EmitDenseAndRouter(pos); dx.SubmitAndWait();
    double d_full = NowMs() - a;

    r.SetSkipQsaAttention(true);
    a = NowMs();
    dx.BeginList(); r.EmitDenseAndRouter(pos); dx.SubmitAndWait();
    double d_noattn = NowMs() - a;

    if (i >= kWarm) { t_full.push_back(d_full); t_noattn.push_back(d_noattn); }
  }
  auto med = [](std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  double full = med(t_full), noattn = med(t_noattn);
  double attn = full - noattn;
  double share = full > 0.0 ? 100.0 * attn / full : 0.0;

  printf("[M3.8] QSA layer dense pass, pos 8..55\n");
  printf("  with attention    : %.3f ms\n", full);
  printf("  without attention : %.3f ms\n", noattn);
  printf("  attention share   : %.3f ms (%.1f%% of the dense pass)\n", attn, share);

  time_t now = time(nullptr);
  char ts[32]; tm lt{}; localtime_s(&lt, &now); strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%S", &lt);
  double uptime_min = static_cast<double>(GetTickCount64()) / 60000.0;
  double vd = 0.0, vs = 0.0;
  dx.QueryVram(vd, vs);

  std::ofstream jf(out_path, std::ios::binary);
  jf << "{\n"
     << "  \"tool\": \"Taylormade n22_m38_attn_cost\",\n"
     << "  \"timestamp_local\": \"" << ts << "\",\n"
     << "  \"spec_sha256\": \"" << sp.spec_sha256 << "\",\n"
     << "  \"i5_preflight\": {\"host_uptime_min\": " << uptime_min
     << ", \"vram_dedicated_mib\": " << vd << ", \"vram_under_10800_mib\": "
     << (vd < 10800.0 ? "true" : "false") << "},\n"
     << "  \"config\": {\"layer\": \"QSA (layer 3 weights)\", \"positions\": \"8..55\", "
     << "\"warmup\": " << kWarm << ", \"reps\": " << kReps << "},\n"
     << "  \"dense_with_attention_ms\": " << full << ",\n"
     << "  \"dense_without_attention_ms\": " << noattn << ",\n"
     << "  \"attention_ms\": " << attn << ",\n"
     << "  \"attention_share_pct\": " << share << "\n}\n";
  printf("[M3.8] Report -> %s\n", out_path.c_str());
  return 0;
}
