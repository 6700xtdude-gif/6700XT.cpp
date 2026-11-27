// Taylormade M3.3 — N-stream interleave scaling probe (SPEC-002 §7 M3).
//
// M3.2 showed a 4.36x penalty when the GPU idles before a dispatch, because the
// split-plane schedule parks the GPU while the AVX2 experts finish. M3.3 keeps N
// independent token streams in flight so one stream's dense pass covers another
// stream's expert wait.
//
// Per layer, streams are visited in order:
//     [retire this stream if it is still in flight]   <- N == 1 only
//     dense(s, L)                                      <- overlaps pending batch
//     retire(pending)   = wait experts + combine + read back
//     start experts(s, L)                              <- single shared AVX2 pool
//
// Arithmetic per stream is untouched, so every stream must hash exactly as it does
// when run alone (invariant I7). The binary measures N = 1, 2, 4 in one process.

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
#include <memory>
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
  // TM_HOT selects how many of the fixture's experts stay GPU-resident; the rest run
  // on the AVX2 plane. Tier 1B holds ~2000 hot experts for the real model, so the
  // realistic ratio is closer to 8 GPU / 2 CPU than the 3/7 canary default.
  const uint32_t kHotGpu = [] {
    const char* e = std::getenv("TM_HOT");
    return e ? static_cast<uint32_t>(std::strtoul(e, nullptr, 10)) : 3u;
  }();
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

  const uint32_t hot_gdn_n = std::min<uint32_t>(kHotGpu, static_cast<uint32_t>(l0_exps.size()));
  const uint32_t hot_qsa_n = std::min<uint32_t>(kHotGpu, static_cast<uint32_t>(l3_exps.size()));
  std::vector<uint32_t> hot_gdn(l0_exps.begin(), l0_exps.begin() + hot_gdn_n);
  std::vector<uint32_t> hot_qsa(l3_exps.begin(), l3_exps.begin() + hot_qsa_n);
  const std::vector<LayerType>& sched = sp.layer_types;
  constexpr uint32_t kMaxStreams = 4;

  auto make_input = [&](uint32_t tok) {
    std::vector<float> h(sp.hc_hidden_size());
    for (size_t i = 0; i < h.size(); ++i)
      h[i] = 0.02f * std::sin(static_cast<float>((i + tok * 97u) * 13u + 6700u));
    return h;
  };

  struct Stream {
    TaylormadeLayerRunner* gdn = nullptr;
    TaylormadeLayerRunner* qsa = nullptr;
    std::vector<float> hstate;
    RoutingInfo ri;
    TaylormadeLayerRunner* prev = nullptr;
  };

  std::vector<std::unique_ptr<TaylormadeLayerRunner>> gdn_pool, qsa_pool;
  std::vector<Stream> streams(kMaxStreams);
  for (uint32_t i = 0; i < kMaxStreams; ++i) {
    gdn_pool.push_back(std::make_unique<TaylormadeLayerRunner>());
    qsa_pool.push_back(std::make_unique<TaylormadeLayerRunner>());
    TaylormadeLayerRunner* g = gdn_pool.back().get();
    TaylormadeLayerRunner* q = qsa_pool.back().get();
    if (!g->Init(&dx, &cpu, sp, LayerType::LinearAttention, &pkg_gdn, hot_gdn, kMaxSeq) ||
        !q->Init(&dx, &cpu, sp, LayerType::IndexedAttention, &pkg_qsa, hot_qsa, kMaxSeq)) {
      fprintf(stderr, "Runner::Init failed for stream %u\n", i);
      return 1;
    }
    g->SetExpertSubsetMode(true);
    q->SetExpertSubsetMode(true);
    g->SetExpertAvailableMask(l0_exps);
    q->SetExpertAvailableMask(l3_exps);
    std::vector<float> zero(sp.hc_hidden_size(), 0.0f);
    g->UploadHyper(zero);
    q->UploadHyper(zero);
    streams[i].gdn = g;
    streams[i].qsa = q;
    streams[i].hstate = make_input(i);
  }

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

  auto reset_all = [&]() {
    for (uint32_t i = 0; i < kMaxStreams; ++i) {
      gdn_pool[i]->ResetState();
      qsa_pool[i]->ResetState();
    }
  };

  // One round advances every active stream by exactly one token.
  auto run_round = [&](const std::vector<uint32_t>& ids, uint32_t tok_base) {
    int pending = -1;
    TaylormadeLayerRunner* pending_runner = nullptr;
    for (uint32_t id : ids) streams[id].prev = nullptr;
    for (size_t li = 0; li < sched.size(); ++li) {
      for (uint32_t k = 0; k < ids.size(); ++k) {
        const uint32_t s = k;
        Stream& st = streams[ids[k]];
        TaylormadeLayerRunner* r = runner_for(st, li);
        const uint32_t tok = tok_base + k;

        auto retire = [&](TaylormadeLayerRunner* wr, Stream& w) {
          wr->WaitExperts();
          dx.BeginList(); wr->EmitResidualCombine(true); dx.SubmitAndWait();
          w.hstate = wr->ReadHyper();
        };

        if (pending == static_cast<int>(s)) {  // N == 1: nothing to overlap, retire first
          retire(pending_runner, streams[ids[pending]]);
          pending = -1;
        }

        // dense(s, li)
        if (st.prev == nullptr) {
          r->UploadHyper(st.hstate);
        } else if (st.prev != r) {
          dx.BeginList(); copy_hyper(*st.prev, *r); dx.SubmitAndWait();
        }
        dx.BeginList(); r->EmitDenseAndRouter(tok); dx.SubmitAndWait();
        st.ri = r->ReadRouting();

        if (pending >= 0) {
          retire(pending_runner, streams[ids[pending]]);
          pending = -1;
        }

        r->BeginExpertPass(st.ri);
        dx.BeginList(); r->EmitExpertPass(); dx.SubmitAndWait();
        pending = static_cast<int>(s);
        pending_runner = r;
        st.prev = r;
      }
    }
    if (pending >= 0) {
      Stream& w = streams[ids[pending]];
      TaylormadeLayerRunner* wr = w.prev;
      wr->WaitExperts();
      dx.BeginList(); wr->EmitResidualCombine(true); dx.SubmitAndWait();
      w.hstate = wr->ReadHyper();
    }
  };

  // Reference hashes: each stream run alone, positions 0..3.
  reset_all();
  std::vector<std::string> solo_hash(kMaxStreams);
  for (uint32_t i = 0; i < kMaxStreams; ++i) {
    streams[i].hstate = make_input(i);
    streams[i].prev = nullptr;
    run_round({i}, i);  // one stream, tok = i
    solo_hash[i] = ComputeSha256Hex(streams[i].hstate.data(), streams[i].hstate.size() * 4ull);
  }

  struct NRes {
    uint32_t n = 0;
    double ms_round = 0.0, ms_per_token = 0.0, tok_s_agg = 0.0, tok_s_per_stream = 0.0;
    bool deterministic = false;
  };
  std::vector<NRes> results;
  constexpr uint32_t kWarm = 2, kRounds = 6;

  for (uint32_t n : {1u, 2u, 4u}) {
    reset_all();
    for (uint32_t i = 0; i < n; ++i) streams[i].hstate = make_input(i);
    std::vector<double> rounds;
    for (uint32_t r = 0; r < kWarm + kRounds; ++r) {
      double t0 = NowMs();
      run_round(n == 1 ? std::vector<uint32_t>{0} : n == 2 ? std::vector<uint32_t>{0, 1} : std::vector<uint32_t>{0, 1, 2, 3}, r * n);
      double dt = NowMs() - t0;
      if (r >= kWarm) rounds.push_back(dt);
    }
    std::sort(rounds.begin(), rounds.end());
    NRes res;
    res.n = n;
    res.ms_round = rounds[rounds.size() / 2];
    res.ms_per_token = res.ms_round / static_cast<double>(n);
    res.tok_s_agg = 1000.0 * static_cast<double>(n) / res.ms_round;
    res.tok_s_per_stream = 1000.0 / res.ms_round;

    // Determinism: a fresh round must reproduce every solo hash.
    reset_all();
    for (uint32_t i = 0; i < n; ++i) streams[i].hstate = make_input(i);
    run_round(n == 1 ? std::vector<uint32_t>{0} : n == 2 ? std::vector<uint32_t>{0, 1} : std::vector<uint32_t>{0, 1, 2, 3}, 0);
    bool ok = true;
    for (uint32_t i = 0; i < n; ++i) {
      std::string h = ComputeSha256Hex(streams[i].hstate.data(), streams[i].hstate.size() * 4ull);
      if (h != solo_hash[i]) ok = false;
    }
    res.deterministic = ok;
    results.push_back(res);
    printf("[M3.3] N=%u  %.3f ms/token  %.2f tok/s aggregate  %.2f tok/s per stream  %s\n", n,
           res.ms_per_token, res.tok_s_agg, res.tok_s_per_stream,
           ok ? "bit-identical" : "HASH MISMATCH");
  }

  fs::create_directories(fs::path(out_path).parent_path());
  time_t now = time(nullptr);
  char ts[32]; tm lt{}; localtime_s(&lt, &now); strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%S", &lt);
  double uptime_min = static_cast<double>(GetTickCount64()) / 60000.0;
  double vram_ded = 0.0, vram_sha = 0.0;
  dx.QueryVram(vram_ded, vram_sha);

  std::ofstream jf(out_path, std::ios::binary);
  jf << "{\n"
     << "  \"tool\": \"Taylormade n22_m33_interleave\",\n"
     << "  \"timestamp_local\": \"" << ts << "\",\n"
     << "  \"spec_sha256\": \"" << sp.spec_sha256 << "\",\n"
     << "  \"i5_preflight\": {\"host_uptime_min\": " << uptime_min
     << ", \"vram_dedicated_mib\": " << vram_ded
     << ", \"vram_shared_mib\": " << vram_sha
     << ", \"vram_under_10800_mib\": " << (vram_ded < 10800.0 ? "true" : "false") << "},\n"
     << "  \"config\": {\"layers\": " << sched.size() << ", \"hot_gpu\": " << hot_gdn_n
     << ", \"cpu_experts_per_tok\": "
     << (hot_gdn_n < sp.num_experts_per_tok ? sp.num_experts_per_tok - hot_gdn_n : 0u)
     << ", \"warmup_rounds\": " << kWarm << ", \"measured_rounds\": " << kRounds << "},\n"
     << "  \"scaling\": [\n";
  for (size_t i = 0; i < results.size(); ++i) {
    const NRes& r = results[i];
    jf << "    {\"streams\": " << r.n << ", \"ms_per_token\": " << r.ms_per_token
       << ", \"ms_per_round\": " << r.ms_round << ", \"tok_s_aggregate\": " << r.tok_s_agg
       << ", \"tok_s_per_stream\": " << r.tok_s_per_stream
       << ", \"deterministic\": " << (r.deterministic ? "true" : "false") << "}"
       << (i + 1 < results.size() ? "," : "") << "\n";
  }
  jf << "  ],\n  \"solo_hashes\": [";
  for (uint32_t i = 0; i < kMaxStreams; ++i)
    jf << "\"" << solo_hash[i] << "\"" << (i + 1 < kMaxStreams ? ", " : "");
  jf << "]\n}\n";

  printf("[M3.3] Report -> %s\n", out_path.c_str());
  for (const auto& r : results)
    if (!r.deterministic) return 4;
  return 0;
}
