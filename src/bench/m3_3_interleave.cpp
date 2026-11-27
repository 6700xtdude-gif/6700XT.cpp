// Taylormade M3.3 — Two-token interleave (SPEC-002 §7 M3).
//
// The M3.2 clock-ramp probe showed a 4.36x penalty when the GPU idles before a
// dispatch. With the split-plane schedule the GPU sits idle ~0.75 ms/layer while
// the AVX2 experts finish, so every following kernel pays the ramp again.
//
// This keeps two independent token streams in flight and staggers them so one
// stream's dense pass always covers the other stream's expert wait:
//
//   A dense(L)            [overlaps B experts of L-1]
//   A experts(L)  -> GPU submit
//   B wait + combine(L-1)
//   B dense(L)            [overlaps A experts]
//   B experts(L)  -> GPU submit
//   A wait + combine(L)
//
// Per-token arithmetic is untouched, so every stream must produce exactly the
// hash it produces when run alone (hard gate, invariant I7).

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

  std::string out_path = "reports/m3_3_interleave.json";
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
    fprintf(stderr, "Fixtures carry too few experts\n");
    return 1;
  }

  fs::create_directories("test_data/verify");
  constexpr uint32_t kHotGpu = 3;  // 3 GPU + 7 AVX2 split-plane, same as M3.1
  constexpr uint32_t kMaxSeq = 64;

  PackedLayerPackage pkg_gdn, pkg_qsa;
  double pack_rms_gdn = 0.0, pack_rms_qsa = 0.0;
  if (!BuildAndUploadLayer(dx, sp, LayerType::LinearAttention, l0_raw, l0_exps, kHotGpu,
                           "test_data/verify/m33_l0_gdn.n22", pkg_gdn, pack_rms_gdn, err, false) ||
      !BuildAndUploadLayer(dx, sp, LayerType::IndexedAttention, l3_raw, l3_exps, kHotGpu,
                           "test_data/verify/m33_l3_qsa.n22", pkg_qsa, pack_rms_qsa, err, false)) {
    fprintf(stderr, "Layer pack/upload failed: %s\n", err.c_str());
    return 1;
  }

  std::vector<uint32_t> hot_gdn(l0_exps.begin(), l0_exps.begin() + kHotGpu);
  std::vector<uint32_t> hot_qsa(l3_exps.begin(), l3_exps.begin() + kHotGpu);

  // Two independent streams => separate KV / GDN state per stream, shared weights.
  TaylormadeLayerRunner gdn_a, qsa_a, gdn_b, qsa_b;
  auto init_stream = [&](TaylormadeLayerRunner& g, TaylormadeLayerRunner& q) {
    if (!g.Init(&dx, &cpu, sp, LayerType::LinearAttention, &pkg_gdn, hot_gdn, kMaxSeq) ||
        !q.Init(&dx, &cpu, sp, LayerType::IndexedAttention, &pkg_qsa, hot_qsa, kMaxSeq)) {
      fprintf(stderr, "Runner::Init failed\n");
      return false;
    }
    g.SetExpertSubsetMode(true);
    q.SetExpertSubsetMode(true);
    g.SetExpertAvailableMask(l0_exps);
    q.SetExpertAvailableMask(l3_exps);
    std::vector<float> zero(sp.hc_hidden_size(), 0.0f);
    g.UploadHyper(zero);
    q.UploadHyper(zero);
    g.ResetState();
    q.ResetState();
    return true;
  };
  if (!init_stream(gdn_a, qsa_a) || !init_stream(gdn_b, qsa_b)) return 1;

  const std::vector<LayerType>& sched = sp.layer_types;

  struct Stream {
    TaylormadeLayerRunner* gdn = nullptr;
    TaylormadeLayerRunner* qsa = nullptr;
    std::vector<float> hstate;
    RoutingInfo ri;
    TaylormadeLayerRunner* inflight = nullptr;  // runner whose expert batch is still running
    TaylormadeLayerRunner* prev = nullptr;      // runner that produced the current hyper
    bool pending_combine = false;
  };
  auto runner_for = [&](Stream& s, size_t li) {
    return (sched[li] == LayerType::LinearAttention) ? s.gdn : s.qsa;
  };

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

  // --- reference: one token at a time, 3 phases, no overlap ------------------
  auto run_solo = [&](Stream& s, uint32_t tok) {
    s.prev = nullptr;
    for (size_t li = 0; li < sched.size(); ++li) {
      TaylormadeLayerRunner* r = runner_for(s, li);
      if (s.prev == nullptr) r->UploadHyper(s.hstate);
      dx.BeginList();
      if (s.prev != nullptr && s.pending_combine) {
        s.prev->EmitResidualCombine(false);
        if (s.prev != r) copy_hyper(*s.prev, *r);
      }
      r->EmitDenseAndRouter(tok);
      dx.SubmitAndWait();
      RoutingInfo ri = r->ReadRouting();
      r->BeginExpertPass(ri);
      dx.BeginList(); r->EmitExpertPass(); dx.SubmitAndWait(); r->WaitExperts();
      s.pending_combine = true;
      s.prev = r;
    }
    dx.BeginList(); s.prev->EmitResidualCombine(true); dx.SubmitAndWait();
    s.hstate = s.prev->ReadHyper();
    s.pending_combine = false;
  };

  // --- interleaved: each stream's dense pass covers the other's expert batch ---
  auto prep_hyper = [&](Stream& s, TaylormadeLayerRunner* r) {
    if (s.prev == nullptr) {
      r->UploadHyper(s.hstate);
    } else if (s.prev != r) {
      dx.BeginList(); copy_hyper(*s.prev, *r); dx.SubmitAndWait();
    }
  };

  auto run_pair = [&](Stream& a, Stream& b, uint32_t tok_a, uint32_t tok_b) {
    a.prev = nullptr; b.prev = nullptr;
    a.inflight = nullptr; b.inflight = nullptr;
    a.pending_combine = false; b.pending_combine = false;
    for (size_t li = 0; li < sched.size(); ++li) {
      TaylormadeLayerRunner* ra = runner_for(a, li);
      TaylormadeLayerRunner* rb = runner_for(b, li);

      // 1. A dense — overlaps B's expert batch from the previous layer.
      prep_hyper(a, ra);
      dx.BeginList(); ra->EmitDenseAndRouter(tok_a); dx.SubmitAndWait();
      a.ri = ra->ReadRouting();

      // 2. Retire B's previous layer (the CPU batch has had a full dense pass to finish).
      if (b.inflight != nullptr) {
        b.inflight->WaitExperts();
        dx.BeginList(); b.prev->EmitResidualCombine(true); dx.SubmitAndWait();
        b.hstate = b.prev->ReadHyper();
        b.inflight = nullptr;
      }

      // 3. Start A's experts; the pool is free now.
      ra->BeginExpertPass(a.ri);
      dx.BeginList(); ra->EmitExpertPass(); dx.SubmitAndWait();
      a.inflight = ra;

      // 4. B dense — overlaps A's expert batch.
      prep_hyper(b, rb);
      dx.BeginList(); rb->EmitDenseAndRouter(tok_b); dx.SubmitAndWait();
      b.ri = rb->ReadRouting();

      // 5. Retire A's experts + combine.
      ra->WaitExperts();
      dx.BeginList(); ra->EmitResidualCombine(true); dx.SubmitAndWait();
      a.hstate = ra->ReadHyper();
      a.inflight = nullptr;
      a.prev = ra;

      // 6. Start B's experts — overlaps A's dense of the next layer.
      rb->BeginExpertPass(b.ri);
      dx.BeginList(); rb->EmitExpertPass(); dx.SubmitAndWait();
      b.inflight = rb;
      b.prev = rb;
    }
    b.inflight->WaitExperts();
    dx.BeginList(); b.prev->EmitResidualCombine(true); dx.SubmitAndWait();
    b.hstate = b.prev->ReadHyper();
    b.inflight = nullptr;
  };

  // Determinism gate: each stream must match its solo hash exactly.
  Stream ra{&gdn_a, &qsa_a, make_input(0)};
  Stream rb{&gdn_b, &qsa_b, make_input(1)};
  run_solo(ra, 0);
  std::string solo_a = ComputeSha256Hex(ra.hstate.data(), ra.hstate.size() * 4ull);
  run_solo(rb, 1);
  std::string solo_b = ComputeSha256Hex(rb.hstate.data(), rb.hstate.size() * 4ull);

  // reset both streams to a clean slate for the timing runs
  auto reset_all = [&]() {
    gdn_a.ResetState(); qsa_a.ResetState(); gdn_b.ResetState(); qsa_b.ResetState();
  };

  constexpr uint32_t kWarmPairs = 2, kPairs = 8;
  std::vector<double> pair_ms;
  reset_all();
  double t_all0 = NowMs();
  for (uint32_t i = 0; i < kWarmPairs + kPairs; ++i) {
    ra.hstate = make_input(i * 2u);
    rb.hstate = make_input(i * 2u + 1u);
    double t0 = NowMs();
    run_pair(ra, rb, i * 2u, i * 2u + 1u);
    double dt = NowMs() - t0;
    if (i >= kWarmPairs) pair_ms.push_back(dt);
  }
  double pair_median = [&] {
    std::vector<double> v = pair_ms;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  }();
  double tok_s = 2000.0 / pair_median;
  double per_token_ms = pair_median / 2.0;

  // Hash check after the timed loop (fresh pair, compare against solo)
  ra.hstate = make_input(0);
  rb.hstate = make_input(1);
  reset_all();
  run_pair(ra, rb, 0, 1);
  std::string pair_a = ComputeSha256Hex(ra.hstate.data(), ra.hstate.size() * 4ull);
  std::string pair_b = ComputeSha256Hex(rb.hstate.data(), rb.hstate.size() * 4ull);
  (void)t_all0;

  fs::create_directories(fs::path(out_path).parent_path());
  time_t now = time(nullptr);
  char ts[32]; tm lt{}; localtime_s(&lt, &now); strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%S", &lt);
  double uptime_min = static_cast<double>(GetTickCount64()) / 60000.0;
  double vram_ded = 0.0, vram_sha = 0.0;
  dx.QueryVram(vram_ded, vram_sha);

  printf("\n[M3.3] two-token interleave: %.3f ms per token (%.3f ms/pair) => %.2f tok/s aggregate\n",
         per_token_ms, pair_median, tok_s);
  printf("       determinism: stream A %s | stream B %s\n",
         pair_a == solo_a ? "BIT-IDENTICAL to solo" : "MISMATCH",
         pair_b == solo_b ? "BIT-IDENTICAL to solo" : "MISMATCH");

  std::ofstream jf(out_path, std::ios::binary);
  jf << "{\n"
     << "  \"tool\": \"Taylormade n22_m33_interleave\",\n"
     << "  \"timestamp_local\": \"" << ts << "\",\n"
     << "  \"spec_sha256\": \"" << sp.spec_sha256 << "\",\n"
     << "  \"i5_preflight\": {\"host_uptime_min\": " << uptime_min
     << ", \"vram_dedicated_mib\": " << vram_ded
     << ", \"vram_shared_mib\": " << vram_sha
     << ", \"vram_under_10800_mib\": " << (vram_ded < 10800.0 ? "true" : "false") << "},\n"
     << "  \"config\": {\"layers\": " << sched.size() << ", \"streams\": 2, \"hot_gpu\": " << kHotGpu
     << ", \"cpu_experts_per_tok\": " << (sp.num_experts_per_tok - kHotGpu)
     << ", \"warmup_pairs\": " << kWarmPairs << ", \"measured_pairs\": " << kPairs << "},\n"
     << "  \"interleaved\": {\"ms_per_token\": " << per_token_ms
     << ", \"ms_per_pair\": " << pair_median
     << ", \"tok_s_aggregate\": " << tok_s
     << ", \"per_layer_ms\": " << (per_token_ms / static_cast<double>(sched.size())) << "},\n"
     << "  \"determinism\": {\"solo_hash_a\": \"" << solo_a << "\", \"pair_hash_a\": \"" << pair_a
     << "\", \"solo_hash_b\": \"" << solo_b << "\", \"pair_hash_b\": \"" << pair_b
     << "\", \"stream_a_matches_solo\": " << (pair_a == solo_a ? "true" : "false")
     << ", \"stream_b_matches_solo\": " << (pair_b == solo_b ? "true" : "false") << "}\n"
     << "}\n";

  printf("[M3.3] Report -> %s\n", out_path.c_str());
  return (pair_a == solo_a && pair_b == solo_b) ? 0 : 4;
}
