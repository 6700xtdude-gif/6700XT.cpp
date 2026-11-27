// Taylormade M3.7 - LRU expert residency prototype (SPEC-002 §7 M3).
//
// M3.5 showed arbitrary hot subsets buy nothing; M3.6 showed routing has 9.11/10
// token-to-token stability but only moderate concentration. This closes the loop:
// maintain an LRU hot set of size H per layer type, updated from the routing that
// actually happened, and measure the throughput a usage-ranked policy can deliver
// versus a static "first H experts" policy.
//
// Residency here selects the compute path (GPU kernel vs AVX2 plane) for experts
// whose weights are all already in VRAM, so this models the *compute* consequence
// of residency, not VRAM capacity. Labelled accordingly in the report.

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
#include <unordered_set>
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

// Small MRU-ordered set; capacity is tiny (<= 66) so linear scanning is fine.
struct LruSet {
  std::vector<uint32_t> order;  // MRU first
  uint32_t cap = 8;
  uint64_t hits = 0, slots = 0;

  void Reset(uint32_t c) { order.clear(); cap = c; hits = 0; slots = 0; }
  bool Contains(uint32_t e) const {
    return std::find(order.begin(), order.end(), e) != order.end();
  }
  void Touch(uint32_t e) {
    auto it = std::find(order.begin(), order.end(), e);
    if (it != order.end()) order.erase(it);
    order.insert(order.begin(), e);
    if (order.size() > cap) order.resize(cap);
  }
};

}  // namespace
}  // namespace tmade

int wmain(int argc, wchar_t** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  using namespace tmade;

  std::string out_path = "reports/m3_7_lru.json";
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
  // Quant tier does not move here: every present expert is Q4 (hot tier) so the GPU
  // and CPU paths run the same data and only the path choice changes.
  if (!BuildAndUploadLayer(dx, sp, LayerType::LinearAttention, l0_raw, l0_exps,
                           static_cast<uint32_t>(l0_exps.size()),
                           "test_data/verify/m37_l0.n22", pkg_gdn, rms_a, err, false) ||
      !BuildAndUploadLayer(dx, sp, LayerType::IndexedAttention, l3_raw, l3_exps,
                           static_cast<uint32_t>(l3_exps.size()),
                           "test_data/verify/m37_l3.n22", pkg_qsa, rms_b, err, false)) {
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

  auto apply_hot = [&](TaylormadeLayerRunner& r, const LruSet& s) {
    r.is_gpu_expert.clear();
    for (uint32_t e : s.order) r.is_gpu_expert[e] = true;
  };

  struct Config {
    uint32_t cap;
    bool lru;
  };

  auto run_config = [&](const Config& cfg, uint32_t tokens, double& tok_s, double& hit_pct,
                        double& wall_ms) {
    LruSet sg, sq;
    sg.Reset(cfg.cap);
    sq.Reset(cfg.cap);
    if (!cfg.lru) {  // static: first `cap` experts in id order
      for (uint32_t i = 0; i < cfg.cap && i < l0_exps.size(); ++i) sg.order.push_back(l0_exps[i]);
      for (uint32_t i = 0; i < cfg.cap && i < l3_exps.size(); ++i) sq.order.push_back(l3_exps[i]);
    }

    gdn.ResetState();
    qsa.ResetState();
    std::vector<float> hstate(sp.hc_hidden_size());
    double t0 = NowMs();
    for (uint32_t tok = 0; tok < tokens; ++tok) {
      for (size_t i = 0; i < hstate.size(); ++i)
        hstate[i] = 0.02f * std::sin(static_cast<float>((i + tok * 97u) * 13u + 6700u));

      for (size_t li = 0; li < sched.size(); ++li) {
        const bool is_gdn = (sched[li] == LayerType::LinearAttention);
        TaylormadeLayerRunner* r = is_gdn ? &gdn : &qsa;
        LruSet& s = is_gdn ? sg : sq;

        r->UploadHyper(hstate);
        dx.BeginList(); r->EmitDenseAndRouter(tok); dx.SubmitAndWait();
        RoutingInfo ri = r->ReadRouting();

        for (uint32_t j = 0; j < k; ++j) {
          s.slots++;
          if (s.Contains(ri.top_idx[j])) s.hits++;
        }
        apply_hot(*r, s);
        r->BeginExpertPass(ri);
        // Update residency only after the expert pass, so a first use is a miss.
        for (uint32_t j = 0; j < k; ++j) s.Touch(ri.top_idx[j]);
        dx.BeginList(); r->EmitExpertPass(); dx.SubmitAndWait(); r->WaitExperts();
        dx.BeginList(); r->EmitResidualCombine(true); dx.SubmitAndWait();
        hstate = r->ReadHyper();
      }
    }
    wall_ms = NowMs() - t0;
    uint64_t slots = sg.slots + sq.slots, hits = sg.hits + sq.hits;
    hit_pct = slots ? 100.0 * static_cast<double>(hits) / static_cast<double>(slots) : 0.0;
    tok_s = 1000.0 * static_cast<double>(tokens) / wall_ms;
  };

  constexpr uint32_t kTokens = 16;
  std::vector<Config> configs = {{8, false}, {8, true}, {16, false}, {16, true},
                                 {32, false}, {32, true}, {66, true}};

  struct Row {
    uint32_t cap;
    bool lru;
    double tok_s, hit_pct, wall_ms;
  };
  std::vector<Row> rows;

  printf("[M3.7] LRU residency prototype: %u tokens x %zu layers\n", kTokens, sched.size());
  for (const auto& c : configs) {
    double ts = 0.0, hp = 0.0, wm = 0.0;
    run_config(c, kTokens, ts, hp, wm);
    rows.push_back({c.cap, c.lru, ts, hp, wm});
    printf("  cap=%2u %-6s  %6.2f tok/s | hit %5.1f%% | %7.0f ms\n", c.cap,
           c.lru ? "LRU" : "static", ts, hp, wm);
  }

  time_t now = time(nullptr);
  char ts_str[32]; tm lt{}; localtime_s(&lt, &now);
  strftime(ts_str, sizeof ts_str, "%Y-%m-%dT%H:%M:%S", &lt);
  double uptime_min = static_cast<double>(GetTickCount64()) / 60000.0;
  double vd = 0.0, vs = 0.0;
  dx.QueryVram(vd, vs);

  std::ofstream jf(out_path, std::ios::binary);
  jf << "{\n"
     << "  \"tool\": \"Taylormade n22_m37_lru\",\n"
     << "  \"timestamp_local\": \"" << ts_str << "\",\n"
     << "  \"spec_sha256\": \"" << sp.spec_sha256 << "\",\n"
     << "  \"i5_preflight\": {\"host_uptime_min\": " << uptime_min
     << ", \"vram_dedicated_mib\": " << vd << ", \"vram_under_10800_mib\": "
     << (vd < 10800.0 ? "true" : "false") << "},\n"
     << "  \"config\": {\"tokens\": " << kTokens << ", \"layers\": " << sched.size()
     << ", \"top_k\": " << k << ", \"gdn_present\": " << l0_exps.size()
     << ", \"qsa_present\": " << l3_exps.size()
     << ", \"note\": \"residency selects the compute path; all weights are VRAM-resident\"},\n"
     << "  \"results\": [\n";
  for (size_t i = 0; i < rows.size(); ++i) {
    const Row& r = rows[i];
    jf << "    {\"cap\": " << r.cap << ", \"policy\": \"" << (r.lru ? "lru" : "static")
       << "\", \"tok_s\": " << r.tok_s << ", \"hit_pct\": " << r.hit_pct
       << ", \"wall_ms\": " << r.wall_ms << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
  }
  jf << "  ]\n}\n";

  printf("[M3.7] Report -> %s\n", out_path.c_str());
  return 0;
}
