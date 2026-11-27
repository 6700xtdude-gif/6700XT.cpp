// Taylormade M3.1 — Depth-loop orchestrator canary (SPEC-002 §7 M3, `seed = 6700`).
//
// Runs a full 48-layer token pass in the model's real 3:1 GDN:QSA pattern using
// the real Qwen3.8-Flash-Next Layer 0 (GDN) and Layer 3 (QSA) fixtures, with the
// M2 kernels unchanged. Weights repeat; shapes, layer mix, KV/GDN state updates
// and expert traffic do not. Purpose: measure real per-token orchestration cost
// and prove determinism of a multi-layer pass, not model quality.
//
// Two schedules:
//   S1 — 3 submits/layer, hyper round-trips through the CPU each layer (M2 behaviour).
//   S2 — 2 submits/layer, residual combine of layer L-1 fused into the dense list of
//        layer L; hyper stays in VRAM across layers. This is the honest version of
//        the M3.0 "lookahead" idea: no routing foreknowledge is assumed.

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

  std::string out_path = "reports/m3_1_depth.json";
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

  LayerWeightsRaw l0_raw, l3_raw;
  if (!LoadTmfxFixture("test_data/qwen38_m2/layer0_gdn.bin", 0, l0_raw, err) ||
      !LoadTmfxFixture("test_data/qwen38_m2/layer3_qsa.bin", 3, l3_raw, err)) {
    fprintf(stderr, "Fixture load failed: %s\n", err.c_str());
    return 1;
  }

  auto present_experts = [](const LayerWeightsRaw& raw) {
    std::vector<uint32_t> ids;
    const std::string pfx = "mlp.experts.gate_up_proj.";
    for (const auto& [k, _] : raw.tensors) {
      if (k.rfind(pfx, 0) == 0) ids.push_back(static_cast<uint32_t>(std::stoul(k.substr(pfx.size()))));
    }
    std::sort(ids.begin(), ids.end());
    return ids;
  };
  auto l0_exps = present_experts(l0_raw);
  auto l3_exps = present_experts(l3_raw);
  if (l0_exps.size() < 10 || l3_exps.size() < 10) {
    fprintf(stderr, "Fixtures carry too few experts (L0=%zu, L3=%zu)\n", l0_exps.size(), l3_exps.size());
    return 1;
  }

  fs::create_directories("test_data/verify");
  constexpr uint32_t kHotGpu = 3;  // matches M2 K2 arm split: 3 GPU Q4 + 4 CPU Q4 + 3 CPU Q3
  constexpr uint32_t kMaxSeq = 64;

  // TM_M31_ALL_GPU=1 keeps every present expert in VRAM instead of 3 hot + 7 on the
  // AVX2 plane. Same routed expert set either way, so it isolates the split-plane's price.
  const bool all_gpu = std::getenv("TM_M31_ALL_GPU") != nullptr;
  const uint32_t hot_gdn_n = all_gpu ? static_cast<uint32_t>(l0_exps.size()) : kHotGpu;
  const uint32_t hot_qsa_n = all_gpu ? static_cast<uint32_t>(l3_exps.size()) : kHotGpu;

  PackedLayerPackage pkg_gdn, pkg_qsa;
  double pack_rms_gdn = 0.0, pack_rms_qsa = 0.0;
  if (!BuildAndUploadLayer(dx, sp, LayerType::LinearAttention, l0_raw, l0_exps, hot_gdn_n,
                           "test_data/verify/m31_l0_gdn.n22", pkg_gdn, pack_rms_gdn, err, false) ||
      !BuildAndUploadLayer(dx, sp, LayerType::IndexedAttention, l3_raw, l3_exps, hot_qsa_n,
                           "test_data/verify/m31_l3_qsa.n22", pkg_qsa, pack_rms_qsa, err, false)) {
    fprintf(stderr, "Layer pack/upload failed: %s\n", err.c_str());
    return 1;
  }

  std::vector<uint32_t> hot_gdn(l0_exps.begin(), l0_exps.begin() + hot_gdn_n);
  std::vector<uint32_t> hot_qsa(l3_exps.begin(), l3_exps.begin() + hot_qsa_n);

  TaylormadeLayerRunner r_gdn, r_qsa;
  if (!r_gdn.Init(&dx, &cpu, sp, LayerType::LinearAttention, &pkg_gdn, hot_gdn, kMaxSeq) ||
      !r_qsa.Init(&dx, &cpu, sp, LayerType::IndexedAttention, &pkg_qsa, hot_qsa, kMaxSeq)) {
    fprintf(stderr, "Runner::Init failed\n");
    return 1;
  }
  r_gdn.SetExpertSubsetMode(true);
  r_qsa.SetExpertSubsetMode(true);
  // The fixtures carry only the experts that real calibration traffic touched (66 / 41
  // of 512). Mask the router to them so every top-10 slot fires a real expert instead
  // of vanishing into a 97%-empty table.
  r_gdn.SetExpertAvailableMask(l0_exps);
  r_qsa.SetExpertAvailableMask(l3_exps);
  // Diagnostic: TM_M31_GPU_ONLY=1 pins routing to the 3 GPU-resident experts so the
  // CPU split-plane can be excluded when attributing cost.
  const bool gpu_only = std::getenv("TM_M31_GPU_ONLY") != nullptr;
  if (gpu_only) {
    r_gdn.SetExpertAvailableMask(hot_gdn);
    r_qsa.SetExpertAvailableMask(hot_qsa);
  }

  // Both residual streams start in UAV state so the layer-type handover barrier is legal
  // even before a runner has run once.
  {
    std::vector<float> hyper_zero(sp.hc_hidden_size(), 0.0f);
    r_gdn.UploadHyper(hyper_zero);
    r_qsa.UploadHyper(hyper_zero);
  }

  const std::vector<LayerType>& sched = sp.layer_types;
  if (sched.size() != sp.num_hidden_layers) {
    fprintf(stderr, "spec layer_types (%zu) != num_hidden_layers (%u)\n", sched.size(),
            sp.num_hidden_layers);
    return 1;
  }

  // A runner's b_hyper is private; hand the residual stream over explicitly when the
  // layer type (and therefore the runner) changes.
  auto copy_hyper = [&](TaylormadeLayerRunner& from, TaylormadeLayerRunner& to) {
    dx.Transition(from.b_hyper, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    dx.Transition(to.b_hyper, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
    dx.list->CopyBufferRegion(to.b_hyper.res.Get(), 0, from.b_hyper.res.Get(), 0,
                              sp.hc_hidden_size() * 4ull);
    dx.Transition(from.b_hyper, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    dx.Transition(to.b_hyper, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  };

  auto make_input = [&](uint32_t tok) {
    std::vector<float> h(sp.hc_hidden_size());
    for (size_t i = 0; i < h.size(); ++i)
      h[i] = 0.02f * std::sin(static_cast<float>((i + tok * 97u) * 13u + 6700u));
    return h;
  };

  struct TokenStats {
    double dense_ms = 0.0, expert_ms = 0.0, combine_ms = 0.0, total_ms = 0.0;
    double dense_gdn_ms = 0.0, dense_qsa_ms = 0.0;
    uint32_t submits = 0;
  };

  auto run_s1 = [&](const std::vector<float>& hyper_in, uint32_t tok) {
    std::vector<float> h = hyper_in;
    TokenStats st;
    double t0 = NowMs();
    for (size_t li = 0; li < sched.size(); ++li) {
      TaylormadeLayerRunner& r = (sched[li] == LayerType::LinearAttention) ? r_gdn : r_qsa;
      r.UploadHyper(h);
      double a = NowMs();
      dx.BeginList(); r.EmitDenseAndRouter(tok); dx.SubmitAndWait();
      double d_dense = NowMs() - a;
      RoutingInfo ri = r.ReadRouting();
      a = NowMs();
      r.BeginExpertPass(ri);  // includes the 40 B routing-weight upload (its own tiny submit)
      dx.BeginList(); r.EmitExpertPass(); dx.SubmitAndWait(); r.WaitExperts();
      double d_expert = NowMs() - a;
      a = NowMs();
      dx.BeginList(); r.EmitResidualCombine(true); dx.SubmitAndWait();
      double d_comb = NowMs() - a;
      h = r.ReadHyper();
      st.dense_ms += d_dense; st.expert_ms += d_expert; st.combine_ms += d_comb;
      st.submits += 3;
    }
    st.total_ms = NowMs() - t0;
    return std::pair<std::vector<float>, TokenStats>(h, st);
  };

  auto run_s2 = [&](const std::vector<float>& hyper_in, uint32_t tok) {
    TokenStats st;
    TaylormadeLayerRunner* prev = nullptr;
    double t0 = NowMs();
    for (size_t li = 0; li < sched.size(); ++li) {
      TaylormadeLayerRunner& r = (sched[li] == LayerType::LinearAttention) ? r_gdn : r_qsa;
      // UploadHyper performs its own submit, so it must happen outside the open list.
      if (prev == nullptr) r.UploadHyper(hyper_in);  // pulled once per token; then stays in VRAM
      double a = NowMs();
      dx.BeginList();
      if (prev != nullptr) {
        prev->EmitResidualCombine(false);
        if (prev != &r) copy_hyper(*prev, r);
      }
      r.EmitDenseAndRouter(tok);
      dx.SubmitAndWait();
      double d_dense = NowMs() - a;
      RoutingInfo ri = r.ReadRouting();
      a = NowMs();
      r.BeginExpertPass(ri);  // includes the 40 B routing-weight upload (its own tiny submit)
      dx.BeginList(); r.EmitExpertPass(); dx.SubmitAndWait(); r.WaitExperts();
      double d_expert = NowMs() - a;
      st.dense_ms += d_dense; st.expert_ms += d_expert;
      if (sched[li] == LayerType::LinearAttention) st.dense_gdn_ms += d_dense;
      else st.dense_qsa_ms += d_dense;
      st.submits += 2;
      prev = &r;
    }
    double a = NowMs();
    dx.BeginList(); prev->EmitResidualCombine(true); dx.SubmitAndWait();
    st.combine_ms += NowMs() - a;
    st.submits += 1;
    st.total_ms = NowMs() - t0;
    return std::pair<std::vector<float>, TokenStats>(prev->ReadHyper(), st);
  };

  constexpr uint32_t kWarm = 2, kReps = 10;
  auto median = [](std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };

  printf("[M3.1 / Init] DX12 locked (reserved %.1f MiB, ReBAR=%d) | CpuAvx2Worker threads=%u\n",
         dx.reserved_mib, dx.rebar_supported ? 1 : 0, cpu.ThreadCount());
  printf("[M3.1 / Schedule] %zu layers (%s) | L0-GDN experts=%zu | L3-QSA experts=%zu | hot GPU=%u\n",
         sched.size(), "36 GDN + 12 QSA", l0_exps.size(), l3_exps.size(), kHotGpu);

  // Clock-ramp probe: identical GDN dense pass, back-to-back vs after 50 ms of idle.
  // Tells us whether per-layer cost is execution or GPU power-state ramp.
  double probe_tight_ms = 0.0, probe_idle_ms = 0.0;
  {
    std::vector<float> h(sp.hc_hidden_size(), 0.01f);
    r_gdn.ResetState();
    r_gdn.UploadHyper(h);
    std::vector<double> tight, gapped;
    for (int i = 0; i < 60; ++i) {
      double a = NowMs();
      dx.BeginList(); r_gdn.EmitDenseAndRouter(0); dx.SubmitAndWait();
      double dt = NowMs() - a;
      if (i >= 10) tight.push_back(dt);
    }
    for (int i = 0; i < 20; ++i) {
      Sleep(50);
      double a = NowMs();
      dx.BeginList(); r_gdn.EmitDenseAndRouter(0); dx.SubmitAndWait();
      double dt = NowMs() - a;
      if (i >= 5) gapped.push_back(dt);
    }
    probe_tight_ms = median(tight);
    probe_idle_ms = median(gapped);
    printf("  [probe] GDN dense: tight-loop %.3f ms | after 50 ms idle %.3f ms\n",
           probe_tight_ms, probe_idle_ms);
    r_gdn.ResetState();
  }

  struct ModeRes {
    double ms_per_token = 0.0, tok_s = 0.0, dense_ms = 0.0, expert_ms = 0.0, combine_ms = 0.0;
    uint32_t submits = 0;
    std::string hash_run1, hash_run2;
    bool deterministic = false;
    double vram_dedicated_mib = 0.0, vram_shared_mib = 0.0;
    double expert_present_pct = 0.0;
    double dense_gdn_ms = 0.0, dense_qsa_ms = 0.0;
  };

  auto bench = [&](const char* label, auto run) {
    ModeRes res;
    std::vector<double> toks;
    r_gdn.ResetState();
    r_qsa.ResetState();
    r_gdn.experts_requested = r_gdn.experts_kept = 0;
    r_qsa.experts_requested = r_qsa.experts_kept = 0;
    for (uint32_t i = 0; i < kWarm + kReps; ++i) {
      auto [h, st] = run(make_input(i), i);
      if (i < kWarm) continue;
      toks.push_back(st.total_ms);
      res.dense_ms += st.dense_ms;
      res.dense_gdn_ms += st.dense_gdn_ms;
      res.dense_qsa_ms += st.dense_qsa_ms;
      res.expert_ms += st.expert_ms;
      res.combine_ms += st.combine_ms;
      res.submits += st.submits;
    }
    res.ms_per_token = median(toks);
    res.tok_s = 1000.0 / res.ms_per_token;
    double inv = 1.0 / static_cast<double>(kReps);
    res.dense_ms *= inv; res.expert_ms *= inv; res.combine_ms *= inv;
    res.dense_gdn_ms *= inv; res.dense_qsa_ms *= inv;
    res.submits = static_cast<uint32_t>(static_cast<double>(res.submits) * inv);
    double req = static_cast<double>(r_gdn.experts_requested + r_qsa.experts_requested);
    double kept = static_cast<double>(r_gdn.experts_kept + r_qsa.experts_kept);
    res.expert_present_pct = (req > 0.0) ? 100.0 * kept / req : 0.0;

    // Determinism (I7): same input, same state, two runs.
    r_gdn.ResetState();
    r_qsa.ResetState();
    auto h1 = run(make_input(0), 0).first;
    r_gdn.ResetState();
    r_qsa.ResetState();
    auto h2 = run(make_input(0), 0).first;
    res.hash_run1 = ComputeSha256Hex(h1.data(), h1.size() * 4ull);
    res.hash_run2 = ComputeSha256Hex(h2.data(), h2.size() * 4ull);
    res.deterministic = (res.hash_run1 == res.hash_run2);

    dx.QueryVram(res.vram_dedicated_mib, res.vram_shared_mib);
    printf("\n[%s] %.3f ms/token (48L) => %.2f tok/s | dense %.2f + expert %.2f + combine %.2f ms | %u submits\n",
           label, res.ms_per_token, res.tok_s, res.dense_ms, res.expert_ms, res.combine_ms,
           res.submits);
    printf("        determinism: %s (%s) | routed experts present in fixture: %.1f%%\n",
           res.deterministic ? "BIT-IDENTICAL" : "MISMATCH",
           res.hash_run1.substr(0, 16).c_str(), res.expert_present_pct);
    printf("        dense split: GDN %.3f ms/layer | QSA %.3f ms/layer\n",
           res.dense_gdn_ms / 36.0, res.dense_qsa_ms / 12.0);
    return res;
  };

  ModeRes s1 = bench("M3.1 / S1 — 3 submits per layer", run_s1);
  ModeRes s2 = bench("M3.1 / S2 — 2 submits per layer, fused combine", run_s2);

  double delta_pct = 100.0 * (s1.ms_per_token - s2.ms_per_token) / s1.ms_per_token;

  fs::create_directories(fs::path(out_path).parent_path());
  time_t now = time(nullptr);
  char ts[32]; tm lt{}; localtime_s(&lt, &now); strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%S", &lt);
  double uptime_min = static_cast<double>(GetTickCount64()) / 60000.0;

  auto emit_mode = [&](const char* key, const ModeRes& m, bool fused) {
    return std::string("    \"") + key + "\": {\"ms_per_token\": " + std::to_string(m.ms_per_token) +
           ", \"tok_s_48l\": " + std::to_string(m.tok_s) +
           ", \"per_layer_ms\": " + std::to_string(m.ms_per_token / static_cast<double>(sched.size())) +
           ", \"dense_ms\": " + std::to_string(m.dense_ms) +
           ", \"dense_gdn_ms_per_layer\": " + std::to_string(m.dense_gdn_ms / 36.0) +
           ", \"dense_qsa_ms_per_layer\": " + std::to_string(m.dense_qsa_ms / 12.0) +
           ", \"expert_ms\": " + std::to_string(m.expert_ms) +
           ", \"combine_ms\": " + std::to_string(m.combine_ms) +
           ", \"submits_per_token\": " + std::to_string(m.submits) +
           ", \"combine_fused_into_next_dense\": " + (fused ? "true" : "false") +
           ", \"deterministic_\": " + (m.deterministic ? "true" : "false") +
           ", \"expert_present_pct\": " + std::to_string(m.expert_present_pct) +
           ", \"hash_run1\": \"" + m.hash_run1 + "\", \"hash_run2\": \"" + m.hash_run2 +
           "\", \"vram_dedicated_mib\": " + std::to_string(m.vram_dedicated_mib) + "}";
  };

  std::ofstream jf(out_path, std::ios::binary);
  jf << "{\n"
     << "  \"tool\": \"Taylormade n22_m31_depth\",\n"
     << "  \"timestamp_local\": \"" << ts << "\",\n"
     << "  \"spec_sha256\": \"" << sp.spec_sha256 << "\",\n"
     << "  \"i5_preflight\": {\"host_uptime_min\": " << uptime_min
     << ", \"vram_dedicated_mib\": " << s1.vram_dedicated_mib
     << ", \"vram_shared_mib\": " << s1.vram_shared_mib
     << ", \"vram_under_10800_mib\": " << (s1.vram_dedicated_mib < 10800.0 ? "true" : "false") << "},\n"
     << "  \"config\": {\"layers\": " << sched.size() << ", \"pattern\": \"36 GDN + 12 QSA (3:1)\", "
     << "\"hot_gpu_experts_per_layer\": " << kHotGpu << ", \"cpu_experts_per_tok\": "
     << (sp.num_experts_per_tok - kHotGpu) << ", \"max_seq\": " << kMaxSeq
     << ", \"warmup_tokens\": " << kWarm << ", \"measured_tokens\": " << kReps
     << ", \"expert_subset_mode\": true, \"d1_policy\": \"Q4_G32 hot/warm + Q3_G32 cold tail\""
     << ", \"fixture\": \"real Qwen3.8-Flash-Next L0/L3, weights repeated across depth\"},\n"
     << "  \"modes\": {\n"
     << emit_mode("s1_3_submit", s1, false) << ",\n"
     << emit_mode("s2_2_submit_fused", s2, true) << "\n"
     << "  },\n"
     << "  \"s2_vs_s1_gain_pct\": " << delta_pct << ",\n"
     << "  \"clock_ramp_probe\": {\"gdn_dense_tight_loop_ms\": " << probe_tight_ms
     << ", \"gdn_dense_after_50ms_idle_ms\": " << probe_idle_ms
     << ", \"idle_penalty_x\": " << (probe_tight_ms > 0.0 ? probe_idle_ms / probe_tight_ms : 0.0)
     << "},\n"
     << "  \"d2_status\": \"" << (s2.tok_s >= 12.0 ? ">= 12.0 tok/s on this depth canary"
                                                 : "below 12.0 tok/s on this depth canary")
     << "\"\n}\n";

  printf("\n[M3.1] S2 vs S1: %+.1f%% wall time (%u -> %u submits/token)\n", -delta_pct,
         s1.submits, s2.submits);
  printf("[M3.1] Report -> %s\n", out_path.c_str());
  return (s1.deterministic && s2.deterministic) ? 0 : 4;
}
