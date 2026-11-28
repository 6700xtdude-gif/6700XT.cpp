// n22_hot_bench - does routing-ranked VRAM residency reduce decode time?
//
// Loads the certified store with a given hot-expert tier (and optional ranked
// hot-set file from n22_routing_hist), then greedy-decodes fixed prompts and
// reports main-forward milliseconds per token. Expert residency changes only
// where an expert's weights and GEMV run (VRAM shader vs AVX2/DDR4), so any
// difference is residency, not arithmetic.
//
// Order bias matters (see reports/MTP_SPEC_2026-11-27.md), so each process runs
// `passes` complete prompt sets and reports them separately: pass 1 carries the
// cold-cache cost, later passes are comparable across configs.
//
//   n22_hot_bench [store] [spec] [ple] [tokenizer] [hot_file|-] [hot_n]
//                 [steps] [passes] [out_json]

#include "core/tokenizer.h"
#include "serve/graph_model.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

uint32_t Argmax(const std::vector<float>& v) {
  if (v.empty()) return 0u;
  return static_cast<uint32_t>(std::max_element(v.begin(), v.end()) - v.begin());
}

double MsSince(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
      .count();
}

double Median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// Minimal JSON string escaping for paths (backslashes are not valid JSON escapes).
std::string JsonStr(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 8);
  for (char c : s) {
    if (c == '\\') {
      o += '/';
    } else if (c == '"') {
      o += "\\\"";
    } else {
      o += c;
    }
  }
  return o;
}

struct PassResult {
  std::vector<double> forward_ms;
  std::vector<std::vector<uint32_t>> gen;
  double total_ms = 0.0;
  int tokens = 0;
};

}  // namespace

int main(int argc, char** argv) {
  const std::string store_dir = (argc > 1) ? argv[1] : "D:\\taylormade_m4\\store_d1";
  const std::string spec_path = (argc > 2) ? argv[2] : "specs/qwen38_flash_next.model_spec.json";
  const std::string ple_path = (argc > 3) ? argv[3] : "D:\\taylormade_m4\\store\\ple.pler";
  const std::string tok_dir = (argc > 4) ? argv[4] : "tokenizer";
  const std::string hot_file = (argc > 5 && std::string(argv[5]) != "-") ? argv[5] : "";
  const uint32_t hot_n = (argc > 6) ? static_cast<uint32_t>(std::max(0, std::atoi(argv[6]))) : 3u;
  const int steps = (argc > 7) ? std::max(1, std::atoi(argv[7])) : 16;
  const int passes = (argc > 8) ? std::max(1, std::atoi(argv[8])) : 2;
  const std::string out_json = (argc > 9) ? argv[9] : "";
  const std::string prompt_set = (argc > 10) ? argv[10] : "calib";
  const std::string prompts_file = (argc > 11) ? argv[11] : "";
  const uint32_t max_prompt_tokens =
      (argc > 12) ? static_cast<uint32_t>(std::max(0, std::atoi(argv[12]))) : 0u;
  const uint32_t max_prompts =
      (argc > 13) ? static_cast<uint32_t>(std::max(0, std::atoi(argv[13]))) : 0u;
  // Optional chunk width for the prefill profile. 0 keeps the original
  // single-shot Logits() path; 4 matches n22_serve's PrefillBatched chunk.
  const uint32_t prefill_chunk =
      (argc > 14) ? static_cast<uint32_t>(std::max(0, std::atoi(argv[14]))) : 0u;
  // Optional context capacity. 0 keeps the GraphModel default (512), which is
  // too small to profile pi-sized prompts.
  const uint32_t max_seq =
      (argc > 15) ? static_cast<uint32_t>(std::max(0, std::atoi(argv[15]))) : 0u;

  const std::vector<std::string> calib_prompts = {
      "The capital of France is",
      "Write a Python function that reads a JSON file and returns the parsed object.",
      "Explain in plain language why a memory-mapped file is faster than read().",
  };
  // Held-out prompts: same model, different topics and format. Used to check
  // whether a hot set built from the calibration prompts generalises.
  const std::vector<std::string> holdout_prompts = {
      "Summarize the plot of Hamlet in two sentences.",
      "Write a SQL query that returns the top five customers by revenue.",
      "Why does my GPU driver crash when I overclock the memory?",
  };
  std::vector<std::string> file_prompts;
  if (!prompts_file.empty()) {
    FILE* pf = std::fopen(prompts_file.c_str(), "rb");
    if (!pf) {
      std::fprintf(stderr, "[hot_bench] prompts_file not readable: %s\n", prompts_file.c_str());
      return 1;
    }
    char line[8192];
    while (std::fgets(line, sizeof line, pf)) {
      std::string s(line);
      while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
      if (s.empty() || s[0] == '#') continue;
      file_prompts.push_back(s);
    }
    std::fclose(pf);
    if (max_prompts > 0 && file_prompts.size() > max_prompts) file_prompts.resize(max_prompts);
  }
  const std::vector<std::string>& prompts =
      !file_prompts.empty() ? file_prompts
                            : ((prompt_set == "holdout") ? holdout_prompts : calib_prompts);

  tmade::Tokenizer tok;
  {
    std::string terr;
    if (!tok.Load(tok_dir, terr)) {
      std::fprintf(stderr, "[hot_bench] tokenizer load warning (%s)\n", terr.c_str());
    }
  }

  tmade::GraphModel::Config cfg;
  cfg.store_dir = store_dir;
  cfg.spec_path = spec_path;
  cfg.ple_path = ple_path;
  cfg.max_layers = 48;
  cfg.enable_mtp = false;
  if (max_seq > 0) cfg.max_seq = max_seq;
  cfg.hot_experts_per_layer = hot_n;
  cfg.hot_set_file = hot_file;

  tmade::GraphModel model;
  std::string err;
  const auto t_init0 = std::chrono::steady_clock::now();
  if (!model.Init(cfg, err)) {
    std::fprintf(stderr, "[hot_bench] GraphModel::Init failed: %s\n", err.c_str());
    return 1;
  }
  const double init_ms = MsSince(t_init0);
  double vram_mib = 0.0, vram_shared_mib = 0.0;
  model.QueryVram(vram_mib, vram_shared_mib);

  std::printf("[hot_bench] init_ms=%.0f hot_n=%u hot_file=\"%s\" steps=%d passes=%d "
              "vram_mib=%.1f shared_mib=%.1f prompts=%s(%zu)\n",
              init_ms, hot_n, hot_file.empty() ? "(lowest ids)" : hot_file.c_str(), steps, passes,
              vram_mib, vram_shared_mib, prompts_file.empty() ? prompt_set.c_str() : "file",
              prompts.size());

  std::vector<PassResult> results;
  for (int pass = 0; pass < passes; ++pass) {
    PassResult pr;
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
      const std::string& prompt = prompts[pi];
      model.ResetState();
      std::vector<uint32_t> ids = tok.Encode(prompt);
      if (ids.empty()) {
        std::fprintf(stderr, "[hot_bench] prompt tokenised to nothing\n");
        return 1;
      }
      if (max_prompt_tokens > 0 && ids.size() > max_prompt_tokens) ids.resize(max_prompt_tokens);
      std::vector<uint32_t> gen;
      model.ResetPrefillProfile();
      const auto tp0 = std::chrono::steady_clock::now();
      std::vector<float> logits = prefill_chunk ? model.PrefillBatched(ids, prefill_chunk)
                                                : model.Logits(ids);
      const double prefill_ms = MsSince(tp0);
      {
        const auto& pf = model.prefill_profile();
        std::printf("[hot_bench] pass %d prompt %zu prefill_tokens=%u chunk=%u wall_ms=%.1f "
                    "dense=%.1f ple=%.1f expert=%.1f combine=%.1f ms\n",
                    pass + 1, pi, pf.tokens, prefill_chunk, prefill_ms, pf.dense_ms, pf.ple_ms,
                    pf.expert_ms, pf.combine_ms);
        for (const auto& kv : model.stage_ms()) {
          std::printf("[hot_bench]   stage %-12s %.1f ms\n", kv.first.c_str(), kv.second);
        }
      }
      for (int s = 0; s < steps; ++s) {
        const uint32_t t = Argmax(logits);
        gen.push_back(t);
        ids.push_back(t);
        if (s + 1 == steps) break;
        const auto t0 = std::chrono::steady_clock::now();
        logits = model.Logits(ids);
        const double ms = MsSince(t0);
        pr.forward_ms.push_back(ms);
        pr.total_ms += ms;
        ++pr.tokens;
      }
      pr.gen.push_back(gen);
    }
    const double per_tok = pr.tokens ? pr.total_ms / pr.tokens : 0.0;
    std::printf("[hot_bench] pass %d: tokens=%d forwards=%zu total_ms=%.1f "
                "ms_per_token=%.3f med_forward_ms=%.3f\n",
                pass + 1, pr.tokens, pr.forward_ms.size(), pr.total_ms, per_tok,
                Median(pr.forward_ms));
    for (size_t i = 0; i < pr.gen.size(); ++i) {
      std::printf("[hot_bench] pass %d prompt %zu text=\"%s\"\n", pass + 1, i,
                  tok.Decode(pr.gen[i]).c_str());
    }
    results.push_back(pr);
  }

  if (!out_json.empty()) {
    FILE* f = std::fopen(out_json.c_str(), "wb");
    if (f) {
      std::fprintf(f, "{\n  \"tool\": \"Taylormade n22_hot_bench\",\n");
      std::fprintf(f, "  \"hot_n\": %u,\n  \"hot_file\": \"%s\",\n", hot_n,
                   JsonStr(hot_file).c_str());
      std::fprintf(f, "  \"steps\": %d,\n  \"passes\": %d,\n  \"init_ms\": %.0f,\n", steps,
                   passes, init_ms);
      std::fprintf(f, "  \"vram_mib\": %.1f,\n  \"shared_mib\": %.1f,\n", vram_mib,
                   vram_shared_mib);
      std::fprintf(f, "  \"results\": [\n");
      for (size_t i = 0; i < results.size(); ++i) {
        const PassResult& pr = results[i];
        std::fprintf(f,
                     "    {\"pass\": %zu, \"tokens\": %d, \"forwards\": %zu, "
                     "\"total_ms\": %.3f, \"ms_per_token\": %.3f, \"med_forward_ms\": %.3f, "
                     "\"gen\": [",
                     i + 1, pr.tokens, pr.forward_ms.size(), pr.total_ms,
                     pr.tokens ? pr.total_ms / pr.tokens : 0.0, Median(pr.forward_ms));
        for (size_t p = 0; p < pr.gen.size(); ++p) {
          std::fprintf(f, "%s[", p ? ", " : "");
          for (size_t g = 0; g < pr.gen[p].size(); ++g)
            std::fprintf(f, "%s%u", g ? ", " : "", pr.gen[p][g]);
          std::fprintf(f, "]");
        }
        std::fprintf(f, "]}%s\n", i + 1 == results.size() ? "" : ",");
      }
      std::fprintf(f, "  ]\n}\n");
      std::fclose(f);
      std::printf("[hot_bench] wrote %s\n", out_json.c_str());
    }
  }
  return 0;
}
