// n22_mtp_probe - 1-prompt falsification probe for the MTP draft head.
//
// Spec: brief_mtp_draft.md + reports/MTP_ROLLBACK_AND_SEMANTICS_2026-11-27.md
//   §A.1-A.3 (fusion math, per-branch sum, own QSA KV, full-prefix, MTP mixer).
//
// Initializes GraphModel from the certified store with enable_mtp = true,
// max_layers = 48, then greedy-decodes `steps` tokens (default 8, temperature=0).
// The first DraftToken call primes mtp.layers.0 over the prompt (Part A.3), so
// acceptance is measured with the draft's own prefix KV populated. At step s the
// main model samples token s+1 and it is scored against the draft issued at s.
//
//   n22_mtp_probe [store_dir] [spec_path] [ple_path] [tokenizer_dir] [prompt] [steps]

#include "core/tokenizer.h"
#include "serve/graph_model.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace {

uint32_t Argmax(const std::vector<float>& v) {
  if (v.empty()) return 0u;
  const auto it = std::max_element(v.begin(), v.end());
  return static_cast<uint32_t>(it - v.begin());
}

double MsSince(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
      .count();
}

}  // namespace

int main(int argc, char** argv) {
  const std::string store_dir = (argc > 1) ? argv[1] : "D:\\taylormade_m4\\store_d1";
  const std::string spec_path = (argc > 2) ? argv[2] : "specs/qwen38_flash_next.model_spec.json";
  const std::string tok_dir = (argc > 4) ? argv[4] : "tokenizer";

  const std::string kPleDefault = "D:\\taylormade_m4\\store\\ple.pler";
  std::string ple_path;
  if (argc > 3) {
    ple_path = argv[3];
  } else if (std::filesystem::exists(kPleDefault)) {
    ple_path = kPleDefault;
  }

  std::string prompt = "The capital of France is";
  if (argc > 5) {
    prompt = argv[5];
  }

  // Tokenizer (built by scripts/fetch_tokenizer.py + scripts/build_tokenizer_txt.py).
  tmade::Tokenizer tok;
  {
    std::string terr;
    if (!tok.Load(tok_dir, terr)) {
      std::fprintf(stderr, "[mtp_probe] tokenizer load warning (%s); token strings may be empty\n",
                   terr.c_str());
    }
  }

  tmade::GraphModel::Config cfg;
  cfg.store_dir = store_dir;
  cfg.spec_path = spec_path;
  cfg.ple_path = ple_path;
  cfg.max_layers = 48;
  cfg.enable_mtp = true;             // load mtp_globals.n22 + mtp_layer0.n22
  cfg.mtp_store_dir.clear();         // defaults to store_dir
  cfg.mtp_hot_experts = 3;

  tmade::GraphModel model;
  std::string err;
  const auto t_init0 = std::chrono::steady_clock::now();
  if (!model.Init(cfg, err)) {
    std::fprintf(stderr, "[mtp_probe] GraphModel::Init failed: %s\n", err.c_str());
    return 1;
  }
  std::printf("[mtp_probe] init_ms=%.3f has_mtp=%d max_layers=48 store=%s\n", MsSince(t_init0),
              model.HasMtp() ? 1 : 0, store_dir.c_str());
  if (!model.HasMtp()) {
    std::fprintf(stderr, "[mtp_probe] MTP draft head not available\n");
    return 1;
  }

  // ---- Prompt -> token ids --------------------------------------------------
  std::vector<uint32_t> ids = tok.Encode(prompt);
  if (ids.empty()) {
    std::fprintf(stderr, "[mtp_probe] prompt tokenised to nothing (tokenizer missing?)\n");
    return 1;
  }
  const uint32_t prompt_len = static_cast<uint32_t>(ids.size());
  const int steps = (argc > 6) ? std::max(1, std::atoi(argv[6])) : 8;
  std::printf("[mtp_probe] prompt=\"%s\" prompt_len=%u steps=%d\n", prompt.c_str(), prompt_len,
              steps);

  // ---- Greedy decode; MTP drafts the token after each sampled token. --------
  // The draft head primes mtp.layers.0 over the prefix on first use (Part A.3),
  // so this measures acceptance with real MTP attention history, not an empty
  // KV cache. A draft issued at step s is scored against main's token at s+1.
  uint32_t pending = 0;
  bool have_pending = false;
  uint32_t drafted = 0, accepted = 0;
  double main_ms_total = 0.0, draft_ms_total = 0.0;
  std::vector<uint32_t> gen;

  for (int s = 0; s < steps; ++s) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> logits = model.Logits(ids);
    const double main_ms = MsSince(t0);
    const uint32_t t = Argmax(logits);

    std::string verdict = "n/a";
    if (have_pending) {
      ++drafted;
      const bool ok = (pending == t);
      if (ok) ++accepted;
      verdict = ok ? "ACCEPT" : "reject";
      std::printf("[mtp_probe] step %d: draft=%u target=%u %s (draft_pos=%u main_ms=%.3f)\n", s,
                  pending, t, verdict.c_str(), static_cast<uint32_t>(ids.size() - 1), main_ms);
    } else {
      std::printf("[mtp_probe] step %d: target=%u (no prior draft) main_ms=%.3f\n", s, t, main_ms);
    }

    const std::vector<float> h = model.LastHstate();
    ids.push_back(t);
    gen.push_back(t);

    const auto d0 = std::chrono::steady_clock::now();
    pending = model.DraftToken(h, t, static_cast<uint32_t>(ids.size()) - 1);
    draft_ms_total += MsSince(d0);
    have_pending = true;
    main_ms_total += main_ms;
  }

  std::printf("[mtp_probe] generated_ids:");
  for (uint32_t id : gen) std::printf(" %u", id);
  std::printf("\n[mtp_probe] generated_text=\"%s\"\n", tok.Decode(gen).c_str());
  const double rate = drafted > 0 ? 100.0 * static_cast<double>(accepted) / drafted : 0.0;
  std::printf("[mtp_probe] SUMMARY accepted=%u drafted=%u accept_rate_pct=%.2f "
              "mtp_prefilled=%u main_ms=%.3f draft_ms=%.3f\n",
              accepted, drafted, rate, model.MtpPrefilledPositions(), main_ms_total,
              draft_ms_total);
  return 0;
}
