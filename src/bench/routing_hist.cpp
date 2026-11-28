// n22_routing_hist - expert-residency premise probe on the real 48-layer store.
//
// Question: the engine puts only 3 of 512 experts per layer in VRAM, picked by
// lowest id (0,1,2), and streams every other selected expert from DDR4. Does
// usage frequency concentrate enough for a ranked hot set to beat that?
//
// Method: load the certified store, run a few fixed prompts greedily, observe
// every main-layer router readback (GraphModel::SetRoutingObserver), and report
// per-layer coverage of frequency-ranked hot sets, against the current
// lowest-id-3 baseline. Instrumentation only; no store or weight changes.
//
//   n22_routing_hist [store_dir] [spec_path] [ple_path] [tokenizer_dir] [steps]
//                    [out_json]

#include "core/tokenizer.h"
#include "serve/graph_model.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <numeric>
#include <string>
#include <vector>

namespace {

uint32_t Argmax(const std::vector<float>& v) {
  if (v.empty()) return 0u;
  return static_cast<uint32_t>(std::max_element(v.begin(), v.end()) - v.begin());
}

// JSON string escaping for paths and prompt text.
std::string JsonStr(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 8);
  for (char c : s) {
    if (c == '\\') {
      o += "\\\\";
    } else if (c == '"') {
      o += "\\\"";
    } else if (c == '\n' || c == '\r' || c == '\t') {
      o += ' ';
    } else {
      o += c;
    }
  }
  return o;
}

// Coverage of the k most-selected experts, as a fraction of that layer's picks.
double RankedCoverage(const std::vector<uint32_t>& counts, uint32_t total, uint32_t k) {
  if (total == 0) return 0.0;
  std::vector<uint32_t> c = counts;
  std::sort(c.begin(), c.end(), std::greater<uint32_t>());
  uint64_t sum = 0;
  for (uint32_t i = 0; i < k && i < c.size(); ++i) sum += c[i];
  return static_cast<double>(sum) / static_cast<double>(total);
}

// Coverage of an explicit hot set (current loader picks the lowest ids).
double SetCoverage(const std::vector<uint32_t>& counts, uint32_t total,
                   const std::vector<uint32_t>& hot) {
  if (total == 0) return 0.0;
  uint64_t sum = 0;
  for (uint32_t e : hot)
    if (e < counts.size()) sum += counts[e];
  return static_cast<double>(sum) / static_cast<double>(total);
}

}  // namespace

int main(int argc, char** argv) {
  const std::string store_dir = (argc > 1) ? argv[1] : "D:\\taylormade_m4\\store_d1";
  const std::string spec_path = (argc > 2) ? argv[2] : "specs/qwen38_flash_next.model_spec.json";
  const std::string tok_dir = (argc > 4) ? argv[4] : "tokenizer";
  std::string ple_path = (argc > 3) ? argv[3] : "D:\\taylormade_m4\\store\\ple.pler";
  const int steps = (argc > 5) ? std::max(1, std::atoi(argv[5])) : 24;
  const std::string out_json = (argc > 6) ? argv[6] : "reports/m4_routing_hist.json";
  const std::string prompts_file = (argc > 7) ? argv[7] : "";
  const uint32_t max_prompt_tokens =
      (argc > 8) ? static_cast<uint32_t>(std::max(0, std::atoi(argv[8]))) : 0u;
  const uint32_t max_prompts =
      (argc > 9) ? static_cast<uint32_t>(std::max(0, std::atoi(argv[9]))) : 0u;
  const uint32_t top_n = (argc > 10) ? static_cast<uint32_t>(std::max(1, std::atoi(argv[10]))) : 32u;
  const bool use_mtp = (argc > 11) && std::atoi(argv[11]) != 0;

  std::vector<std::string> prompts = {
      "The capital of France is",
      "Write a Python function that reads a JSON file and returns the parsed object.",
      "Explain in plain language why a memory-mapped file is faster than read().",
  };
  if (!prompts_file.empty()) {
    prompts.clear();
    FILE* pf = std::fopen(prompts_file.c_str(), "rb");
    if (!pf) {
      std::fprintf(stderr, "[routing] prompts_file not readable: %s\n", prompts_file.c_str());
      return 1;
    }
    char line[8192];
    while (std::fgets(line, sizeof line, pf)) {
      std::string s(line);
      while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
      if (s.empty() || s[0] == '#') continue;
      prompts.push_back(s);
    }
    std::fclose(pf);
  }
  if (max_prompts > 0 && prompts.size() > max_prompts) prompts.resize(max_prompts);

  tmade::Tokenizer tok;
  {
    std::string terr;
    if (!tok.Load(tok_dir, terr)) {
      std::fprintf(stderr, "[routing] tokenizer load warning (%s)\n", terr.c_str());
    }
  }

  tmade::GraphModel::Config cfg;
  cfg.store_dir = store_dir;
  cfg.spec_path = spec_path;
  cfg.ple_path = ple_path;
  cfg.max_layers = 48;
  cfg.enable_mtp = use_mtp;
  cfg.hot_experts_per_layer = 3;  // same residency tier as the measured runs
  cfg.mtp_hot_experts = 3;

  tmade::GraphModel model;
  std::string err;
  if (!model.Init(cfg, err)) {
    std::fprintf(stderr, "[routing] GraphModel::Init failed: %s\n", err.c_str());
    return 1;
  }

  const uint32_t n_layers = static_cast<uint32_t>(model.spec().num_hidden_layers);
  const uint32_t n_experts = static_cast<uint32_t>(model.spec().num_experts);
  if (n_layers == 0 || n_experts == 0 || n_layers > 512 || n_experts > 4096) {
    std::fprintf(stderr, "[routing] implausible spec: layers=%u experts=%u\n", n_layers, n_experts);
    return 1;
  }
  const uint32_t n_rows = n_layers + (use_mtp ? 1u : 0u);
  std::vector<std::vector<uint32_t>> counts(n_rows, std::vector<uint32_t>(n_experts, 0));
  std::vector<uint64_t> layer_total(n_rows, 0);
  // Per-layer sequence of router picks (first kSeqCap tokens) for chunk-reuse stats.
  constexpr uint32_t kSeqCap = 512;
  std::vector<std::vector<std::vector<uint32_t>>> seq(n_rows);
  uint64_t calls = 0;

  model.SetRoutingObserver([&](uint32_t layer, uint32_t /*pos*/,
                               const std::vector<uint32_t>& top_idx,
                               const std::vector<float>& /*top_w*/) {
    if (layer >= n_layers) return;
    ++calls;
    for (uint32_t e : top_idx) {
      if (e < n_experts) {
        ++counts[layer][e];
        ++layer_total[layer];
      }
    }
    if (seq[layer].size() < kSeqCap) {
      std::vector<uint32_t> pick;
      pick.reserve(top_idx.size());
      for (uint32_t e : top_idx)
        if (e < n_experts) pick.push_back(e);
      seq[layer].push_back(std::move(pick));
    }
  });
  if (use_mtp) {
    model.SetMtpRoutingObserver([&](uint32_t layer, uint32_t /*pos*/,
                                    const std::vector<uint32_t>& top_idx,
                                    const std::vector<float>& /*top_w*/) {
      if (layer != n_layers) return;
      ++calls;
      for (uint32_t e : top_idx) {
        if (e < n_experts) {
          ++counts[n_layers][e];
          ++layer_total[n_layers];
        }
      }
    });
  }

  std::printf("[routing] store=%s layers=%u experts=%u steps=%d prompts=%zu mtp=%d\n",
              store_dir.c_str(), n_layers, n_experts, steps, prompts.size(), use_mtp ? 1 : 0);

  std::vector<std::vector<uint32_t>> generated;
  for (const auto& prompt : prompts) {
    std::vector<uint32_t> ids = tok.Encode(prompt);
    if (ids.empty()) {
      std::fprintf(stderr, "[routing] prompt tokenised to nothing: %s\n", prompt.c_str());
      return 1;
    }
    if (max_prompt_tokens > 0 && ids.size() > max_prompt_tokens) ids.resize(max_prompt_tokens);
    std::vector<uint32_t> gen;
    for (int s = 0; s < steps; ++s) {
      const std::vector<float> logits = model.Logits(ids);
      const uint32_t t = Argmax(logits);
      if (use_mtp) {
        const std::vector<float> h = model.LastHstate();
        ids.push_back(t);
        gen.push_back(t);
        model.DraftToken(h, t, static_cast<uint32_t>(ids.size()) - 1);
      } else {
        ids.push_back(t);
        gen.push_back(t);
      }
    }
    std::printf("[routing] prompt=\"%s\" gen=\"%s\"\n", prompt.c_str(), tok.Decode(gen).c_str());
    generated.push_back(gen);
  }

  const uint64_t total_picks = std::accumulate(layer_total.begin(), layer_total.end(), 0ull);
  std::printf("[routing] observer_calls=%llu total_picks=%llu\n",
              static_cast<unsigned long long>(calls),
              static_cast<unsigned long long>(total_picks));

  const uint32_t kEnterprise = 3;
  std::vector<uint32_t> baseline_hot;
  for (uint32_t i = 0; i < kEnterprise && i < n_experts; ++i) baseline_hot.push_back(i);

  const std::vector<uint32_t> ks = {1, 2, 3, 5, 8, 10, 12, 16, 24, 32};
  // Aggregate coverage per k (per-layer hot sets, summed).
  std::vector<uint64_t> covered(ks.size(), 0);

  FILE* f = out_json.empty() ? nullptr : std::fopen(out_json.c_str(), "wb");
  if (f) {
    std::fprintf(f, "{\n  \"tool\": \"Taylormade n22_routing_hist\",\n");
    std::fprintf(f, "  \"store\": \"%s\",\n  \"spec\": \"%s\",\n", JsonStr(store_dir).c_str(),
                 JsonStr(spec_path).c_str());
    std::fprintf(f, "  \"layers\": %u,\n  \"experts_per_layer\": %u,\n  \"steps_per_prompt\": %d,\n",
                 n_layers, n_experts, steps);
    std::fprintf(f, "  \"prompts\": [");
    for (size_t i = 0; i < prompts.size(); ++i)
      std::fprintf(f, "%s\"%s\"", i ? ", " : "", JsonStr(prompts[i]).c_str());
    std::fprintf(f, "],\n  \"observer_calls\": %llu,\n  \"total_picks\": %llu,\n",
                 static_cast<unsigned long long>(calls),
                 static_cast<unsigned long long>(total_picks));
    std::fprintf(f, "  \"use_mtp\": %s,\n  \"mtp_layer\": %d,\n",
                 use_mtp ? "true" : "false", use_mtp ? static_cast<int>(n_layers) : -1);
    std::fprintf(f, "  \"per_layer\": [\n");
  }

  double baseline_sum = 0.0;
  std::string hot_path;
  FILE* hf = nullptr;
  if (!out_json.empty()) {
    hot_path = out_json;
    const std::string suffix = ".json";
    if (hot_path.size() > suffix.size() &&
        hot_path.compare(hot_path.size() - suffix.size(), suffix.size(), suffix) == 0) {
      hot_path.resize(hot_path.size() - suffix.size());
    }
    hot_path += "_hot" + std::to_string(top_n) + ".txt";
    hf = std::fopen(hot_path.c_str(), "wb");
    if (hf) {
      std::fprintf(hf, "# taylormade hot sets: layer,count,expert ids by descending picks\n");
    }
  }
  for (uint32_t l = 0; l < n_rows; ++l) {
    std::vector<uint32_t> order(n_experts);
    for (uint32_t e = 0; e < n_experts; ++e) order[e] = e;
    std::sort(order.begin(), order.end(),
              [&](uint32_t a, uint32_t b) { return counts[l][a] > counts[l][b]; });
    const double base = SetCoverage(counts[l], static_cast<uint32_t>(layer_total[l]), baseline_hot);
    baseline_sum += base;

    if (hf) {
      std::fprintf(hf, "%u,%u", l, top_n);
      for (uint32_t i = 0; i < top_n && i < n_experts; ++i) std::fprintf(hf, ",%u", order[i]);
      std::fprintf(hf, "\n");
    }

    std::vector<double> cov(ks.size(), 0.0);
    for (size_t i = 0; i < ks.size(); ++i) {
      cov[i] = RankedCoverage(counts[l], static_cast<uint32_t>(layer_total[l]), ks[i]);
      covered[i] += static_cast<uint64_t>(cov[i] * layer_total[l]);
    }
    uint32_t distinct = 0;
    for (uint32_t e = 0; e < n_experts; ++e)
      if (counts[l][e] > 0) ++distinct;

    if (f) {
      std::fprintf(f,
                   "    {\"layer\": %u, \"picks\": %llu, \"distinct\": %u, "
                   "\"baseline_first3_pct\": %.2f, ",
                   l, static_cast<unsigned long long>(layer_total[l]), distinct, 100.0 * base);
      std::fprintf(f, "\"coverage_pct\": {");
      for (size_t i = 0; i < ks.size(); ++i)
        std::fprintf(f, "%s\"k%u\": %.2f", i ? ", " : "", ks[i], 100.0 * cov[i]);
      std::fprintf(f, "}, \"top\": [");
      for (uint32_t i = 0; i < top_n && i < n_experts; ++i)
        std::fprintf(f, "%s{\"id\": %u, \"count\": %u}", i ? ", " : "", order[i],
                     counts[l][order[i]]);
      std::fprintf(f, "]}%s\n", l + 1 == n_rows ? "" : ",");
    }

    if (l % 8 == 0 || l + 1 == n_rows) {
      std::printf("[routing] layer %2u%s picks=%llu distinct=%u baseline3=%.1f%% "
                  "freq3=%.1f%% freq10=%.1f%% freq16=%.1f%%\n",
                  l, l == n_layers ? " mtp" : "", static_cast<unsigned long long>(layer_total[l]),
                  distinct, 100.0 * base, 100.0 * cov[2], 100.0 * cov[5], 100.0 * cov[7]);
    }
  }

  // Chunk reuse: for W consecutive tokens at one layer, how many picks does each
  // distinct expert serve? Higher = a batched expert GEMM pays more.
  std::printf("[routing] chunk_reuse (picks per distinct expert, avg over layers):");
  for (uint32_t W : {1u, 8u, 16u, 32u, 64u, 128u, 256u}) {
    double sum = 0.0;
    uint32_t used = 0;
    for (uint32_t l = 0; l < n_layers; ++l) {
      const auto& s = seq[l];
      if (s.size() < W) continue;
      uint64_t picks = 0, uniq = 0;
      for (uint32_t base = 0; base + W <= s.size(); base += W) {
        std::vector<uint32_t> all;
        all.reserve(W * 10);
        for (uint32_t i = 0; i < W; ++i)
          all.insert(all.end(), s[base + i].begin(), s[base + i].end());
        std::sort(all.begin(), all.end());
        all.erase(std::unique(all.begin(), all.end()), all.end());
        picks += static_cast<uint64_t>(W) * 10ull;
        uniq += all.size();
      }
      if (uniq > 0) {
        sum += static_cast<double>(picks) / static_cast<double>(uniq);
        ++used;
      }
    }
    if (used > 0) std::printf(" W%u=%.2f", W, sum / used);
  }
  std::printf("\n");

  std::printf("[routing] aggregate: baseline_first3=%.2f%% ", 100.0 * baseline_sum / n_rows);
  for (size_t i = 0; i < ks.size(); ++i)
    std::printf("k%u=%.1f%% ", ks[i], total_picks ? 100.0 * covered[i] / total_picks : 0.0);
  std::printf("\n");

  if (f) {
    std::fprintf(f, "  ],\n  \"aggregate\": {\"baseline_first3_pct\": %.2f,\n    \"coverage\": {",
                 100.0 * baseline_sum / n_rows);
    for (size_t i = 0; i < ks.size(); ++i)
      std::fprintf(f, "%s\"hot%u\": %.2f", i ? ", " : "", ks[i],
                   total_picks ? 100.0 * covered[i] / total_picks : 0.0);
    std::fprintf(f, "}\n  }\n}\n");
    std::fclose(f);
    std::printf("[routing] wrote %s\n", out_json.c_str());
  }
  if (hf) {
    std::fclose(hf);
    std::printf("[routing] wrote %s\n", hot_path.c_str());
  }
  return 0;
}
