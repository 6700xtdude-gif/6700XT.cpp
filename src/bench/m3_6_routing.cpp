// Taylormade M3.6 - Routing concentration & temporal locality probe.
//
// The M3.5 sweep showed arbitrary hot-expert subsets buy almost nothing. That only
// works if residency is usage-ranked, which requires routing to be (a) concentrated
// and (b) stable across consecutive tokens. This probe records the top-k sets for
// every layer over a token sequence and reports both.
//
// Caveat: activations come from the deterministic synthetic input sequence, not real
// text, and the fixtures only contain the experts real calibration traffic touched.
// So this is a *proxy* for the real distribution, labelled accordingly.

#include "core/layer_runtime.h"

#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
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

  std::string out_path = "reports/m3_6_routing.json";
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
  if (!LoadModelSpec("specs/qwen38_flash_next.model_spec.json", sp, err)) return 1;
  LayerWeightsRaw l0_raw, l3_raw;
  if (!LoadTmfxFixture("test_data/qwen38_m2/layer0_gdn.bin", 0, l0_raw, err) ||
      !LoadTmfxFixture("test_data/qwen38_m2/layer3_qsa.bin", 3, l3_raw, err)) return 1;

  auto present_experts = [](const LayerWeightsRaw& raw) {
    std::vector<uint32_t> ids;
    const std::string pfx = "mlp.experts.gate_up_proj.";
    for (const auto& [k, _] : raw.tensors)
      if (k.rfind(pfx, 0) == 0) ids.push_back(static_cast<uint32_t>(std::stoul(k.substr(pfx.size()))));
    std::sort(ids.begin(), ids.end());
    return ids;
  };
  auto l0_exps = present_experts(l0_raw);
  auto l3_exps = present_experts(l3_raw);

  fs::create_directories("test_data/verify");
  PackedLayerPackage pkg_gdn, pkg_qsa;
  double rms_a = 0.0, rms_b = 0.0;
  if (!BuildAndUploadLayer(dx, sp, LayerType::LinearAttention, l0_raw, l0_exps, 3u,
                           "test_data/verify/m36_l0.n22", pkg_gdn, rms_a, err, false) ||
      !BuildAndUploadLayer(dx, sp, LayerType::IndexedAttention, l3_raw, l3_exps, 3u,
                           "test_data/verify/m36_l3.n22", pkg_qsa, rms_b, err, false)) {
    fprintf(stderr, "Layer pack failed: %s\n", err.c_str());
    return 1;
  }

  std::vector<uint32_t> hot_gdn(l0_exps.begin(), l0_exps.begin() + 3);
  std::vector<uint32_t> hot_qsa(l3_exps.begin(), l3_exps.begin() + 3);

  TaylormadeLayerRunner gdn, qsa;
  if (!gdn.Init(&dx, &cpu, sp, LayerType::LinearAttention, &pkg_gdn, hot_gdn, 64u) ||
      !qsa.Init(&dx, &cpu, sp, LayerType::IndexedAttention, &pkg_qsa, hot_qsa, 64u)) return 1;
  gdn.SetExpertSubsetMode(true);
  qsa.SetExpertSubsetMode(true);
  gdn.SetExpertAvailableMask(l0_exps);
  qsa.SetExpertAvailableMask(l3_exps);

  const std::vector<LayerType>& sched = sp.layer_types;
  const uint32_t k = sp.num_experts_per_tok;

  std::map<uint32_t, uint64_t> count_gdn, count_qsa;
  std::map<uint32_t, uint64_t> layer_hits_gdn, layer_hits_qsa;
  // Temporal locality: per-layer overlap of the top-k set with the previous token.
  uint64_t overlap_sum = 0, overlap_pairs = 0;
  std::vector<std::vector<uint32_t>> prev_ids(48);

  constexpr uint32_t kTokens = 32;
  gdn.ResetState();
  qsa.ResetState();
  std::vector<float> hstate(sp.hc_hidden_size());
  double t0 = NowMs();
  for (uint32_t tok = 0; tok < kTokens; ++tok) {
    for (size_t i = 0; i < hstate.size(); ++i)
      hstate[i] = 0.02f * std::sin(static_cast<float>((i + tok * 97u) * 13u + 6700u));

    std::vector<std::vector<uint32_t>> cur_ids(sched.size());
    for (size_t li = 0; li < sched.size(); ++li) {
      const bool is_gdn = (sched[li] == LayerType::LinearAttention);
      TaylormadeLayerRunner* r = is_gdn ? &gdn : &qsa;
      // Full layer step so the residual stream evolves through depth and the routing
      // statistics reflect a real chain rather than a static input.
      r->UploadHyper(hstate);
      dx.BeginList(); r->EmitDenseAndRouter(tok); dx.SubmitAndWait();
      RoutingInfo ri = r->ReadRouting();
      for (uint32_t j = 0; j < k; ++j) {
        uint32_t e = ri.top_idx[j];
        if (is_gdn) count_gdn[e]++;
        else count_qsa[e]++;
        cur_ids[li].push_back(e);
      }
      r->BeginExpertPass(ri);
      dx.BeginList(); r->EmitExpertPass(); dx.SubmitAndWait(); r->WaitExperts();
      dx.BeginList(); r->EmitResidualCombine(true); dx.SubmitAndWait();
      hstate = r->ReadHyper();
    }
    for (size_t li = 0; li < sched.size(); ++li) {
      if (prev_ids[li].empty()) continue;
      uint32_t hit = 0;
      for (uint32_t x : cur_ids[li])
        if (std::find(prev_ids[li].begin(), prev_ids[li].end(), x) != prev_ids[li].end()) ++hit;
      overlap_sum += hit;
      overlap_pairs += k;
    }
    prev_ids.swap(cur_ids);
  }
  double wall_s = (NowMs() - t0) / 1000.0;

  auto coverage = [](std::map<uint32_t, uint64_t>& counts, double frac, uint64_t total) {
    std::vector<uint64_t> v;
    for (auto& [_, c] : counts) v.push_back(c);
    std::sort(v.begin(), v.end(), std::greater<uint64_t>());
    size_t take = std::max<size_t>(1, static_cast<size_t>(v.size() * frac));
    uint64_t sum = 0;
    for (size_t i = 0; i < take && i < v.size(); ++i) sum += v[i];
    return total ? static_cast<double>(sum) / static_cast<double>(total) : 0.0;
  };
  auto total_of = [](const std::map<uint32_t, uint64_t>& c) {
    uint64_t t = 0;
    for (auto& [_, v] : c) t += v;
    return t;
  };

  uint64_t tot_g = total_of(count_gdn), tot_q = total_of(count_qsa);
  double cov8_g = coverage(count_gdn, 0.08, tot_g), cov16_g = coverage(count_gdn, 0.16, tot_g);
  double cov32_g = coverage(count_gdn, 0.32, tot_g);
  double cov8_q = coverage(count_qsa, 0.08, tot_q), cov16_q = coverage(count_qsa, 0.16, tot_q);
  double cov32_q = coverage(count_qsa, 0.32, tot_q);
  double loc = overlap_pairs ? static_cast<double>(overlap_sum) / overlap_pairs : 0.0;

  printf("[M3.6] %u tokens x %zu layers, %.2f s | present experts: GDN %zu, QSA %zu\n", kTokens,
         sched.size(), wall_s, l0_exps.size(), l3_exps.size());
  printf("  GDN distinct hit: %zu of %zu | coverage top 8%%=%.1f%% 16%%=%.1f%% 32%%=%.1f%%\n",
         count_gdn.size(), l0_exps.size(), cov8_g * 100, cov16_g * 100, cov32_g * 100);
  printf("  QSA distinct hit: %zu of %zu | coverage top 8%%=%.1f%% 16%%=%.1f%% 32%%=%.1f%%\n",
         count_qsa.size(), l3_exps.size(), cov8_q * 100, cov16_q * 100, cov32_q * 100);
  printf("  temporal: consecutive-token top-%u overlap %.2f/%u (all layers)\n", k, loc * k, k);

  time_t now = time(nullptr);
  char ts[32]; tm lt{}; localtime_s(&lt, &now); strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%S", &lt);
  double uptime_min = static_cast<double>(GetTickCount64()) / 60000.0;
  double vd = 0.0, vs = 0.0;
  dx.QueryVram(vd, vs);

  std::ofstream jf(out_path, std::ios::binary);
  jf << "{\n"
     << "  \"tool\": \"Taylormade n22_m36_routing\",\n"
     << "  \"timestamp_local\": \"" << ts << "\",\n"
     << "  \"spec_sha256\": \"" << sp.spec_sha256 << "\",\n"
     << "  \"i5_preflight\": {\"host_uptime_min\": " << uptime_min
     << ", \"vram_dedicated_mib\": " << vd << ", \"vram_under_10800_mib\": "
     << (vd < 10800.0 ? "true" : "false") << "},\n"
     << "  \"config\": {\"tokens\": " << kTokens << ", \"layers\": " << sched.size()
     << ", \"top_k\": " << k << ", \"gdn_present\": " << l0_exps.size()
     << ", \"qsa_present\": " << l3_exps.size()
     << ", \"activations\": \"synthetic sin sequence (proxy, not real text)\"},\n"
     << "  \"gdn\": {\"distinct_hit\": " << count_gdn.size() << ", \"slots\": " << tot_g
     << ", \"coverage_top8_pct\": " << cov8_g * 100
     << ", \"coverage_top16_pct\": " << cov16_g * 100
     << ", \"coverage_top32_pct\": " << cov32_g * 100 << "},\n"
     << "  \"qsa\": {\"distinct_hit\": " << count_qsa.size() << ", \"slots\": " << tot_q
     << ", \"coverage_top8_pct\": " << cov8_q * 100
     << ", \"coverage_top16_pct\": " << cov16_q * 100
     << ", \"coverage_top32_pct\": " << cov32_q * 100 << "},\n"
     << "  \"temporal_locality\": {\"overlap_of_k\": " << loc * k
     << ", \"k\": " << k << "}\n}\n";
  printf("[M3.6] Report -> %s\n", out_path.c_str());
  return 0;
}
