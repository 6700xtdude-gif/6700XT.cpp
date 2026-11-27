// Taylormade — QSA sparse indexer coverage probe.
//
// Every M2/M3 run used seq_len <= 64 against indexer_budget = 2048, so the
// visibility mask was all ones in every case and the top-K block selection never
// executed. This drives a real QSA layer past the budget and inspects the mask,
// because "the indexer runs" and "the indexer evicts" are different claims.
//
// Below the budget, sparse attention must be exactly dense (all ones). Above it,
// exactly min(budget/compress, n_blk) blocks survive, and the leftovers below the
// last full block stay visible.
//
// Usage: n22_qsa_index_probe [out.json]

#include "core/layer_runtime.h"
#include "core/qsa_limits.h"

#include <windows.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

int wmain(int argc, wchar_t** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  using namespace tmade;

  std::string out_path = "reports/m4_11_qsa_index_probe.json";
  bool trip_guard = false;
  if (argc > 1) {
    const std::string a = [&] {
      int n = WideCharToMultiByte(CP_UTF8, 0, argv[1], -1, nullptr, 0, nullptr, nullptr);
      std::string s(static_cast<size_t>(n > 1 ? n - 1 : 0), '\0');
      if (n > 1) WideCharToMultiByte(CP_UTF8, 0, argv[1], -1, s.data(), n, nullptr, nullptr);
      return s;
    }();
    if (a == "--trip-guard") {
      trip_guard = true;
    } else {
      out_path = a;
    }
  }

  std::string err;
  Dx12Context dx;
  if (!dx.Init(5800ull * 1024 * 1024, err)) {
    std::printf("[idx] FAIL: dx init: %s\n", err.c_str());
    return 1;
  }
  CpuAvx2Worker cpu;
  ModelSpec sp;
  if (!LoadModelSpec("specs/qwen38_flash_next.model_spec.json", sp, err)) {
    std::printf("[idx] FAIL: spec: %s\n", err.c_str());
    return 1;
  }
  LayerWeightsRaw l3_raw;
  if (!LoadTmfxFixture("test_data/qwen38_m2/layer3_qsa.bin", 3, l3_raw, err)) {
    std::printf("[idx] FAIL: fixture: %s\n", err.c_str());
    return 1;
  }

  std::vector<uint32_t> l3_exps;
  {
    const std::string pfx = "mlp.experts.gate_up_proj.";
    for (const auto& kv : l3_raw.tensors) {
      if (kv.first.rfind(pfx, 0) == 0) {
        l3_exps.push_back(static_cast<uint32_t>(std::stoul(kv.first.substr(pfx.size()))));
      }
    }
    std::sort(l3_exps.begin(), l3_exps.end());
  }

  fs::create_directories("test_data/verify");
  PackedLayerPackage pkg;
  double rms = 0.0;
  if (!BuildAndUploadLayer(dx, sp, LayerType::IndexedAttention, l3_raw, l3_exps, 3u,
                           "test_data/verify/m411_l3.n22", pkg, rms, err, false)) {
    std::printf("[idx] FAIL: build: %s\n", err.c_str());
    return 1;
  }

  // Must cover the largest sequence under test, and stay within the kernel cap.
  const uint32_t cases[] = {64u, 1024u, 2048u, 2052u, 4096u};
  uint32_t need = 0;
  for (uint32_t c : cases) need = std::max(need, c);
  if (need > kN22QsaMaxSeq) {
    std::printf("[idx] FAIL: case set needs %u > kernel cap %u\n", need, kN22QsaMaxSeq);
    return 1;
  }

  std::vector<uint32_t> hot(l3_exps.begin(), l3_exps.begin() + 3);
  TaylormadeLayerRunner r;
  if (!r.Init(&dx, &cpu, sp, LayerType::IndexedAttention, &pkg, hot, need)) {
    std::printf("[idx] FAIL: runner init\n");
    return 1;
  }
  r.SetExpertSubsetMode(true);
  r.SetExpertAvailableMask(l3_exps);

  const uint32_t budget = sp.indexer_budget;
  const uint32_t comp = sp.indexer_compress_ratio;

  // Falsification test for the kernel-capacity guard: drive one position past the
  // LDS cap and require the process to abort with a clear message rather than
  // record attention that silently wrote past s_scores.
  if (trip_guard) {
    std::printf("[idx] trip-guard: EmitDenseAndRouter(%u) with cap %u\n", kN22QsaMaxSeq,
                kN22QsaMaxSeq);
    dx.BeginList();
    r.EmitDenseAndRouter(kN22QsaMaxSeq);
    dx.SubmitAndWait();
    std::printf("[idx] FAIL: guard did not fire\n");
    return 1;
  }

  std::printf("[idx] QSA layer 3, budget %u tokens, compress %u, kernel cap %u\n", budget, comp,
              kN22QsaMaxSeq);

  struct Row {
    uint32_t seq;
    uint32_t visible;
    uint32_t expected;
    bool ok;
  };
  std::vector<Row> rows;
  std::vector<uint32_t> mask_at_2052;
  bool all_ok = true;

  for (uint32_t seq : cases) {
    r.ResetState();
    std::vector<float> hstate(sp.hc_hidden_size(), 0.01f);
    r.UploadHyper(hstate);

    for (uint32_t pos = 0; pos < seq; ++pos) {
      dx.BeginList();
      r.EmitDenseAndRouter(pos);
      dx.SubmitAndWait();
    }

    std::vector<uint32_t> mask;
    if (!r.ReadVisMask(mask)) {
      std::printf("[idx] FAIL: mask readback at seq %u\n", seq);
      return 1;
    }
    uint32_t visible = 0;
    for (uint32_t i = 0; i < seq && i < mask.size(); ++i) {
      if (mask[i] != 0u) ++visible;
    }
    if (seq == 2052u) mask_at_2052 = mask;

    const uint32_t n_blk = seq / comp;
    const uint32_t block_topk = std::min(budget / comp, n_blk);
    const uint32_t expected = block_topk * comp + (seq - n_blk * comp);
    const bool ok = (visible == expected);
    if (!ok) all_ok = false;

    std::printf("[idx] seq %5u -> visible %5u, expected %5u  %s%s\n", seq, visible, expected,
                ok ? "ok" : "FAIL",
                (seq <= budget) ? "  (at or below budget: must be dense)" : "  (evicting)");
    rows.push_back({seq, visible, expected, ok});
  }

  // A mask that never varies would also "pass" a naive count, so require the
  // over-budget cases to actually drop tokens.
  bool evicted = false;
  for (const auto& row : rows) {
    if (row.seq > budget && row.visible < row.seq) evicted = true;
  }
  std::printf("[idx] %s: top-K eviction executed above budget\n",
              evicted ? "ok  " : "FAIL");
  all_ok = all_ok && evicted;

  // Determinism: repeat one over-budget case and require an identical mask.
  {
    const uint32_t seq = 2052u;
    r.ResetState();
    std::vector<float> hstate(sp.hc_hidden_size(), 0.01f);
    r.UploadHyper(hstate);
    for (uint32_t pos = 0; pos < seq; ++pos) {
      dx.BeginList();
      r.EmitDenseAndRouter(pos);
      dx.SubmitAndWait();
    }
    std::vector<uint32_t> again;
    r.ReadVisMask(again);
    bool same = (again.size() >= seq) && (mask_at_2052.size() >= seq);
    for (uint32_t i = 0; same && i < seq; ++i) {
      same = (again[i] == mask_at_2052[i]);
    }
    std::printf("[idx] %s: mask readback reproducible at seq %u\n", same ? "ok  " : "FAIL", seq);
    all_ok = all_ok && same;
  }

  std::printf("[idx] %s\n", all_ok ? "PASS" : "FAIL");

  {
    std::FILE* f = nullptr;
    if (fopen_s(&f, out_path.c_str(), "wb") == 0 && f) {
      std::fprintf(f, "{\n  \"budget\": %u,\n  \"compress\": %u,\n  \"kernel_max_seq\": %u,\n",
                   budget, comp, kN22QsaMaxSeq);
      std::fprintf(f, "  \"eviction_observed\": %s,\n  \"pass\": %s,\n  \"cases\": [\n",
                   evicted ? "true" : "false", all_ok ? "true" : "false");
      for (size_t i = 0; i < rows.size(); ++i) {
        std::fprintf(f,
                     "    {\"seq\": %u, \"visible\": %u, \"expected\": %u, \"ok\": %s}%s\n",
                     rows[i].seq, rows[i].visible, rows[i].expected,
                     rows[i].ok ? "true" : "false", (i + 1 < rows.size()) ? "," : "");
      }
      std::fprintf(f, "  ]\n}\n");
      std::fclose(f);
      std::printf("[idx] wrote %s\n", out_path.c_str());
    }
  }
  return all_ok ? 0 : 1;
}
