// n22_mtp_probe - 1-prompt falsification probe for the MTP draft head.
//
// Spec: brief_mtp_draft.md + reports/MTP_ROLLBACK_AND_SEMANTICS_2026-11-27.md
//   §A.1-A.3 (fusion math, per-branch sum, own QSA KV, full-prefix, MTP mixer).
//
// Initializes GraphModel from the certified store with enable_mtp = true,
// max_layers = 48, evaluates one fixed prompt at temperature=0 (argmax), then:
//   Step 1: t1        = argmax(Logits(prompt))
//   Step 2: d1        = DraftToken(last_hstate, t1, prompt_len)   [MTP draft]
//   Step 3: t2_target = argmax(Logits(prompt + [t1]))             [48-layer target]
//   Step 4: ACCEPT iff d1 == t2_target
// Prints execution time for the MTP draft pass vs the full 48-layer target pass.
//
//   n22_mtp_probe [store_dir] [spec_path] [ple_path] [tokenizer_dir]

#include "core/tokenizer.h"
#include "serve/graph_model.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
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
  std::printf("[mtp_probe] prompt=\"%s\" prompt_len=%u\n", prompt.c_str(), prompt_len);

  // ---- Step 1: main model next-token prediction t1 = argmax(Logits(prompt)) -
  const auto t1_start = std::chrono::steady_clock::now();
  std::vector<float> logits1 = model.Logits(ids);
  const double t1_ms = MsSince(t1_start);
  const std::vector<float> last_hstate = model.LastHstate();  // pre-mixer hcH residual
  const uint32_t t1 = Argmax(logits1);
  std::printf("[mtp_probe] step1 t1=%u token=\"%s\" full_48layer_ms=%.3f\n", t1,
              tok.Decode(std::vector<uint32_t>{t1}).c_str(), t1_ms);

  // ---- Step 2: MTP draft d1 = DraftToken(last_hstate, t1, prompt_len) -------
  const auto d_start = std::chrono::steady_clock::now();
  const uint32_t d1 = model.DraftToken(last_hstate, t1, prompt_len);
  const double draft_ms = MsSince(d_start);
  std::printf("[mtp_probe] step2 d1=%u token=\"%s\" draft_ms=%.3f\n", d1,
              tok.Decode(std::vector<uint32_t>{d1}).c_str(), draft_ms);

  // ---- Step 3: target ground truth on prompt + [t1] -------------------------
  std::vector<uint32_t> ids2 = ids;
  ids2.push_back(t1);
  const auto t2_start = std::chrono::steady_clock::now();
  std::vector<float> logits2 = model.Logits(ids2);
  const double t2_ms = MsSince(t2_start);
  const uint32_t t2_target = Argmax(logits2);
  std::printf("[mtp_probe] step3 t2_target=%u token=\"%s\" full_48layer_ms=%.3f\n", t2_target,
              tok.Decode(std::vector<uint32_t>{t2_target}).c_str(), t2_ms);

  // ---- Step 4: compare ------------------------------------------------------
  if (d1 == t2_target) {
    std::printf("[mtp_probe] ACCEPT: draft token matches target model ground truth!\n");
  } else {
    std::printf("[mtp_probe] REJECT: draft != target\n");
    std::printf("[mtp_probe]   draft  d1=%u token=\"%s\"\n", d1,
                tok.Decode(std::vector<uint32_t>{d1}).c_str());
    std::printf("[mtp_probe]   target t2_target=%u token=\"%s\"\n", t2_target,
                tok.Decode(std::vector<uint32_t>{t2_target}).c_str());
  }

  // ---- Timing summary: draft vs full 48-layer pass --------------------------
  std::printf("[mtp_probe] timing draft_ms=%.3f full_48layer_ms=%.3f (step3) "
              "full_48layer_ms=%.3f (step1)\n",
              draft_ms, t2_ms, t1_ms);
  return 0;
}
