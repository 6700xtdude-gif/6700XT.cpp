// n22_mtp_probe - MTP draft head correctness + speculative-decode A/B.
//
// Spec: reports/MTP_ROLLBACK_AND_SEMANTICS_2026-11-27.md §A.1-A.3
//   (fusion math, per-branch sum, own QSA KV, full-prefix priming, MTP mixer).
//
// Initializes GraphModel from the certified store with enable_mtp = true and
// max_layers = 48, then runs two greedy decodes (temperature 0) from one prompt:
//
//   plain : t -> Logits -> argmax, one main forward per token
//   spec  : draft d for x_{L+1} from (h_{L-1}, x_L); run main on x_L; accept d
//           iff argmax(Logits) == d, then run main on d; otherwise carry the
//           logits and drop d. Rejected drafts are never fed to the model, so no
//           rollback is needed in this one-token scheme.
//
// Output must be token-identical between modes (greedy, deterministic). The
// numbers decide whether verify pays: in a strictly sequential engine a verify
// forward costs the same as a plain decode forward.
//
//   n22_mtp_probe [store_dir] [spec_path] [ple_path] [tokenizer_dir] [prompt]
//                 [steps] [mode=ab|plain|spec] [out_json]
//
// Exit 0 on success, 3 if spec output diverges from plain.

#include "core/tokenizer.h"
#include "serve/graph_model.h"

#include <windows.h>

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

std::string JsonStr(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 8);
  for (char c : s) {
    if (c == '\\') {
      o += "\\\\";
    } else if (c == '"') {
      o += "\\\"";
    } else if (c == '\n' || c == '\r') {
      o += ' ';
    } else {
      o += c;
    }
  }
  return o;
}

struct RunResult {
  std::vector<uint32_t> gen;
  double decode_ms = 0.0;  // main forwards only
  double draft_ms = 0.0;   // MTP draft passes only
  int forwards = 0;
  int drafted = 0;
  int accepted = 0;
  int drafted2 = 0;  // second draft attempts (K=2)
  int accepted2 = 0; // second draft accepts
  std::vector<double> forward_ms;  // per main forward, for a median
};

double Median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// Plain greedy decode. The prefill forward is not timed; `steps - 1` decode
// forwards produce `steps` tokens.
RunResult RunPlain(tmade::GraphModel& model, const std::vector<uint32_t>& prompt, int steps) {
  RunResult r;
  model.ResetState();
  std::vector<uint32_t> ids = prompt;
  std::vector<float> logits = model.Logits(ids);  // prefill, untimed
  for (int s = 0; s < steps; ++s) {
    const uint32_t t = Argmax(logits);
    r.gen.push_back(t);
    ids.push_back(t);
    if (s + 1 == steps) break;
    const auto t0 = std::chrono::steady_clock::now();
    logits = model.Logits(ids);
    const double ms = MsSince(t0);
    r.decode_ms += ms;
    r.forward_ms.push_back(ms);
    ++r.forwards;
  }
  return r;
}

// Speculative decode with one MTP draft per verify. The prefill and the MTP
// prefix priming (part of the first DraftToken call) are inside the timed draft
// pass only where they occur; priming is reported by the caller.
RunResult RunSpec(tmade::GraphModel& model, const std::vector<uint32_t>& prompt, int steps) {
  RunResult r;
  model.ResetState();
  std::vector<uint32_t> ids = prompt;
  std::vector<float> logits = model.Logits(ids);  // prefill, untimed

  while (static_cast<int>(r.gen.size()) < steps) {
    const uint32_t t = Argmax(logits);
    const uint32_t pos = static_cast<uint32_t>(ids.size());
    const std::vector<float> h = model.LastHstate();

    const auto d0 = std::chrono::steady_clock::now();
    const uint32_t d = model.DraftToken(h, t, pos);
    r.draft_ms += MsSince(d0);

    ids.push_back(t);
    r.gen.push_back(t);
    if (static_cast<int>(r.gen.size()) >= steps) break;

    // Verify the draft against main's token at the drafted position.
    const auto v0 = std::chrono::steady_clock::now();
    std::vector<float> lg = model.Logits(ids);
    const double vms = MsSince(v0);
    r.decode_ms += vms;
    r.forward_ms.push_back(vms);
    ++r.forwards;
    ++r.drafted;

    if (Argmax(lg) == d) {
      ++r.accepted;
      ids.push_back(d);
      r.gen.push_back(d);
      if (static_cast<int>(r.gen.size()) >= steps) break;
      const auto a0 = std::chrono::steady_clock::now();
      logits = model.Logits(ids);
      const double ams = MsSince(a0);
      r.decode_ms += ams;
      r.forward_ms.push_back(ams);
      ++r.forwards;
    } else {
      logits = lg;  // rejected d never enters the model; carry logits forward
    }
  }
  return r;
}

// Wavefront speculative decode: `drafts` (1 or 2) MTP drafts verified by one
// LogitsBurst, with boundary checkpoints so rejected drafts need no reprocessing.
RunResult RunWave(tmade::GraphModel& model, const std::vector<uint32_t>& prompt, int steps,
                  int drafts) {
  RunResult r;
  model.ResetState();
  std::vector<uint32_t> ids = prompt;
  std::vector<float> logits = model.Logits(ids);  // prefill, untimed

  while (static_cast<int>(r.gen.size()) < steps) {
    const uint32_t t = Argmax(logits);
    const uint32_t pos = static_cast<uint32_t>(ids.size());
    const std::vector<float> h = model.LastHstate();

    const auto d0 = std::chrono::steady_clock::now();
    std::vector<float> h1, h2;
    const uint32_t d1 = model.DraftToken(h, t, pos, drafts >= 1 ? &h1 : nullptr);
    uint32_t d2 = 0;
    if (drafts >= 2) d2 = model.DraftToken(h1, d1, pos + 1, &h2);
    r.draft_ms += MsSince(d0);

    std::vector<uint32_t> toks = {t, d1};
    if (drafts >= 2) toks.push_back(d2);
    std::vector<std::vector<float>> lg;
    const auto p0 = std::chrono::steady_clock::now();
    const bool ok = model.LogitsBurst(ids, toks, lg, true);
    r.decode_ms += MsSince(p0);
    if (!ok) break;
    ++r.forwards;
    ++r.drafted;
    if (drafts >= 2) ++r.drafted2;

    ids.push_back(t);
    r.gen.push_back(t);

    const bool room1 = static_cast<int>(r.gen.size()) < steps;
    const bool acc1 = room1 && Argmax(lg[0]) == d1;
    if (!acc1) {
      model.RollbackBurst(0);
      logits = lg[0];
      continue;
    }
    ++r.accepted;
    ids.push_back(d1);
    r.gen.push_back(d1);
    if (drafts < 2) {
      logits = lg[1];
      continue;
    }

    const bool room2 = static_cast<int>(r.gen.size()) < steps;
    if (room2 && Argmax(lg[1]) == d2) {
      ++r.accepted2;
      ids.push_back(d2);
      r.gen.push_back(d2);
      logits = lg[2];
    } else {
      model.RollbackBurst(1);
      logits = lg[1];
    }
  }
  return r;
}

void PrintRun(const char* name, const RunResult& r) {
  const double total = r.decode_ms + r.draft_ms;
  const double per_tok = r.gen.size() ? total / static_cast<double>(r.gen.size()) : 0.0;
  std::printf("[mtp_probe] %s tokens=%zu forwards=%d decode_ms=%.3f draft_ms=%.3f "
              "total_ms=%.3f ms_per_token=%.3f med_forward_ms=%.3f accepted=%d drafted=%d\n",
              name, r.gen.size(), r.forwards, r.decode_ms, r.draft_ms, total, per_tok,
              Median(r.forward_ms), r.accepted, r.drafted);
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
  if (argc > 5) prompt = argv[5];
  const int steps = (argc > 6) ? std::max(2, std::atoi(argv[6])) : 16;
  std::string mode = (argc > 7) ? argv[7] : "ab";
  const std::string out_json = (argc > 8) ? argv[8] : "";
  const std::string hot_file = (argc > 9 && std::string(argv[9]) != "-") ? argv[9] : "";
  const uint32_t hot_n =
      (argc > 10) ? static_cast<uint32_t>(std::max(0, std::atoi(argv[10]))) : 3u;
  const uint32_t mtp_hot_n =
      (argc > 11) ? static_cast<uint32_t>(std::max(0, std::atoi(argv[11]))) : 3u;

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
  cfg.enable_mtp = true;      // load mtp_globals.n22 + mtp_layer0.n22
  cfg.mtp_store_dir.clear();  // defaults to store_dir
  cfg.mtp_hot_experts = mtp_hot_n;
  cfg.hot_experts_per_layer = hot_n;
  cfg.hot_set_file = hot_file;

  tmade::GraphModel model;
  std::string err;
  const auto t_init0 = std::chrono::steady_clock::now();
  if (!model.Init(cfg, err)) {
    std::fprintf(stderr, "[mtp_probe] GraphModel::Init failed: %s\n", err.c_str());
    return 1;
  }
  const double init_ms = MsSince(t_init0);
  std::printf("[mtp_probe] init_ms=%.3f has_mtp=%d max_layers=48 store=%s\n", init_ms,
              model.HasMtp() ? 1 : 0, store_dir.c_str());
  {
    double vram = 0.0, shared = 0.0;
    model.QueryVram(vram, shared);
    std::printf("[mtp_probe] vram_mib=%.1f shared_mib=%.1f hot_n=%u mtp_hot_n=%u\n", vram, shared,
                hot_n, mtp_hot_n);
  }
  if (!model.HasMtp()) {
    std::fprintf(stderr, "[mtp_probe] MTP draft head not available\n");
    return 1;
  }

  std::vector<uint32_t> prompt_ids = tok.Encode(prompt);
  if (prompt_ids.empty()) {
    std::fprintf(stderr, "[mtp_probe] prompt tokenised to nothing (tokenizer missing?)\n");
    return 1;
  }
  std::printf("[mtp_probe] prompt=\"%s\" prompt_len=%zu steps=%d mode=%s\n", prompt.c_str(),
              prompt_ids.size(), steps, mode.c_str());

  // abw: warm-up, then plain/wave/plain/wave so order bias is visible.
  if (mode == "abw") {
    const RunResult warm = RunPlain(model, prompt_ids, steps);
    (void)warm;
    const RunResult p1 = RunPlain(model, prompt_ids, steps);
    const RunResult w1 = RunWave(model, prompt_ids, steps, 1);
    const RunResult p2 = RunPlain(model, prompt_ids, steps);
    const RunResult w2 = RunWave(model, prompt_ids, steps, 1);
    PrintRun("plain.1", p1);
    PrintRun("wave.1 ", w1);
    PrintRun("plain.2", p2);
    PrintRun("wave.2 ", w2);
    auto per_token = [](const RunResult& r) {
      return r.gen.empty() ? 0.0 : (r.decode_ms + r.draft_ms) / static_cast<double>(r.gen.size());
    };
    const double plain_mean = 0.5 * (per_token(p1) + per_token(p2));
    const double wave_mean = 0.5 * (per_token(w1) + per_token(w2));
    const bool identical = (p1.gen == p2.gen) && (p1.gen == w1.gen) && (p1.gen == w2.gen);
    std::printf("[mtp_probe] SUMMARY mean_plain_ms_per_token=%.3f mean_wave_ms_per_token=%.3f "
                "speedup=%.4f accept_rate_pct=%.2f outputs_identical=%s\n",
                plain_mean, wave_mean, wave_mean > 0.0 ? plain_mean / wave_mean : 0.0,
                w1.drafted > 0 ? 100.0 * w1.accepted / w1.drafted : 0.0,
                identical ? "true" : "false");
    std::printf("[mtp_probe] wave_text=\"%s\"\n", tok.Decode(w1.gen).c_str());
    if (!out_json.empty()) {
      FILE* f = std::fopen(out_json.c_str(), "wb");
      if (f) {
        std::fprintf(f, "{\n  \"tool\": \"Taylormade n22_mtp_probe\",\n  \"mode\": \"abw\",\n");
        std::fprintf(f, "  \"hot_n\": %u,\n  \"mtp_hot_n\": %u,\n  \"steps\": %d,\n  \"prompt\": \"%s\",\n",
                     hot_n, mtp_hot_n, steps, JsonStr(prompt).c_str());
        std::fprintf(f,
                     "  \"mean_plain_ms_per_token\": %.3f,\n"
                     "  \"mean_wave_ms_per_token\": %.3f,\n"
                     "  \"speedup\": %.4f,\n"
                     "  \"accept_rate_pct\": %.3f,\n"
                     "  \"outputs_identical\": %s\n}\n",
                     plain_mean, wave_mean, wave_mean > 0.0 ? plain_mean / wave_mean : 0.0,
                     w1.drafted > 0 ? 100.0 * w1.accepted / w1.drafted : 0.0,
                     identical ? "true" : "false");
        std::fclose(f);
        std::printf("[mtp_probe] wrote %s\n", out_json.c_str());
      }
    }
    return identical ? 0 : 3;
  }

  // abk2: warm-up, then plain / K=2 / plain / K=2 (chained second draft).
  if (mode == "abk2") {
    const RunResult warm = RunPlain(model, prompt_ids, steps);
    (void)warm;
    const RunResult p1 = RunPlain(model, prompt_ids, steps);
    const RunResult k2a = RunWave(model, prompt_ids, steps, 2);
    const RunResult p2 = RunPlain(model, prompt_ids, steps);
    const RunResult k2b = RunWave(model, prompt_ids, steps, 2);
    PrintRun("plain.1", p1);
    PrintRun("k2.1   ", k2a);
    PrintRun("plain.2", p2);
    PrintRun("k2.2   ", k2b);
    auto per_token = [](const RunResult& r) {
      return r.gen.empty() ? 0.0 : (r.decode_ms + r.draft_ms) / static_cast<double>(r.gen.size());
    };
    const double plain_mean = 0.5 * (per_token(p1) + per_token(p2));
    const double k2_mean = 0.5 * (per_token(k2a) + per_token(k2b));
    const bool identical = (p1.gen == p2.gen) && (p1.gen == k2a.gen) && (p1.gen == k2b.gen);
    const double a1 = k2a.drafted > 0 ? 100.0 * k2a.accepted / k2a.drafted : 0.0;
    const double a2 = k2a.drafted2 > 0 ? 100.0 * k2a.accepted2 / k2a.drafted2 : 0.0;
    std::printf("[mtp_probe] SUMMARY mean_plain_ms_per_token=%.3f mean_k2_ms_per_token=%.3f "
                "speedup=%.4f accept1_pct=%.2f accept2_pct=%.2f outputs_identical=%s\n",
                plain_mean, k2_mean, k2_mean > 0.0 ? plain_mean / k2_mean : 0.0, a1, a2,
                identical ? "true" : "false");
    std::printf("[mtp_probe] k2_text=\"%s\"\n", tok.Decode(k2a.gen).c_str());
    if (!out_json.empty()) {
      FILE* f = std::fopen(out_json.c_str(), "wb");
      if (f) {
        std::fprintf(f, "{\n  \"tool\": \"Taylormade n22_mtp_probe\",\n  \"mode\": \"abk2\",\n");
        std::fprintf(f, "  \"hot_n\": %u,\n  \"mtp_hot_n\": %u,\n  \"steps\": %d,\n  \"prompt\": \"%s\",\n",
                     hot_n, mtp_hot_n, steps, JsonStr(prompt).c_str());
        std::fprintf(f,
                     "  \"mean_plain_ms_per_token\": %.3f,\n"
                     "  \"mean_k2_ms_per_token\": %.3f,\n"
                     "  \"speedup\": %.4f,\n"
                     "  \"accept1_pct\": %.3f,\n"
                     "  \"accept2_pct\": %.3f,\n"
                     "  \"outputs_identical\": %s\n}\n",
                     plain_mean, k2_mean, k2_mean > 0.0 ? plain_mean / k2_mean : 0.0, a1, a2,
                     identical ? "true" : "false");
        std::fclose(f);
        std::printf("[mtp_probe] wrote %s\n", out_json.c_str());
      }
    }
    return identical ? 0 : 3;
  }

  RunResult plain, spec;

  // abx: warm-up, then plain/spec twice each so page-cache and clock warm-up
  // bias is visible instead of being mistaken for a speedup.
  if (mode == "abx") {
    const RunResult warm = RunPlain(model, prompt_ids, steps);  // discarded
    (void)warm;
    const RunResult p1 = RunPlain(model, prompt_ids, steps);
    const RunResult s1 = RunSpec(model, prompt_ids, steps);
    const RunResult p2 = RunPlain(model, prompt_ids, steps);
    const RunResult s2 = RunSpec(model, prompt_ids, steps);
    PrintRun("plain.1", p1);
    PrintRun("spec.1 ", s1);
    PrintRun("plain.2", p2);
    PrintRun("spec.2 ", s2);
    auto per_token = [](const RunResult& r) {
      return r.gen.empty() ? 0.0 : (r.decode_ms + r.draft_ms) / static_cast<double>(r.gen.size());
    };
    const double plain_mean = 0.5 * (per_token(p1) + per_token(p2));
    const double spec_mean = 0.5 * (per_token(s1) + per_token(s2));
    const bool identical = (p1.gen == p2.gen) && (p1.gen == s1.gen) && (p1.gen == s2.gen);
    std::printf("[mtp_probe] SUMMARY mean_plain_ms_per_token=%.3f mean_spec_ms_per_token=%.3f "
                "speedup=%.4f accept_rate_pct=%.2f outputs_identical=%s\n",
                plain_mean, spec_mean, spec_mean > 0.0 ? plain_mean / spec_mean : 0.0,
                s1.drafted > 0 ? 100.0 * s1.accepted / s1.drafted : 0.0,
                identical ? "true" : "false");
    std::printf("[mtp_probe] spec_text=\"%s\"\n", tok.Decode(s1.gen).c_str());
    const auto& prof = model.mtp_profile();
    std::printf("[mtp_probe] mtp_profile drafts=%u steps=%u prime_ms=%.1f fusion_ms=%.1f "
                "layer_ms=%.1f mixer_ms=%.1f logits_ms=%.1f\n",
                prof.drafts, prof.steps, prof.prime_ms, prof.fusion_ms, prof.layer_ms,
                prof.mixer_ms, prof.logits_ms);
    if (!out_json.empty()) {
      FILE* f = std::fopen(out_json.c_str(), "wb");
      if (f) {
        std::fprintf(f, "{\n  \"tool\": \"Taylormade n22_mtp_probe\",\n  \"mode\": \"abx\",\n");
        std::fprintf(f, "  \"hot_n\": %u,\n  \"steps\": %d,\n  \"prompt\": \"%s\",\n", hot_n, steps,
                     JsonStr(prompt).c_str());
        std::fprintf(f,
                     "  \"mean_plain_ms_per_token\": %.3f,\n"
                     "  \"mean_spec_ms_per_token\": %.3f,\n"
                     "  \"speedup\": %.4f,\n"
                     "  \"accept_rate_pct\": %.3f,\n"
                     "  \"outputs_identical\": %s\n}\n",
                     plain_mean, spec_mean, spec_mean > 0.0 ? plain_mean / spec_mean : 0.0,
                     s1.drafted > 0 ? 100.0 * s1.accepted / s1.drafted : 0.0,
                     identical ? "true" : "false");
        std::fclose(f);
        std::printf("[mtp_probe] wrote %s\n", out_json.c_str());
      }
    }
    return identical ? 0 : 3;
  }

  const bool do_plain = (mode == "ab" || mode == "plain" || mode == "ba");
  const bool do_spec = (mode == "ab" || mode == "spec" || mode == "ba");
  const bool spec_first = (mode == "ba");

  if (do_spec && spec_first) {
    spec = RunSpec(model, prompt_ids, steps);
    PrintRun("spec ", spec);
    std::printf("[mtp_probe] spec_text=\"%s\"\n", tok.Decode(spec.gen).c_str());
    std::printf("[mtp_probe] spec_mtp_prefilled=%u\n", model.MtpPrefilledPositions());
  }
  if (do_plain) {
    plain = RunPlain(model, prompt_ids, steps);
    PrintRun("plain", plain);
    std::printf("[mtp_probe] plain_text=\"%s\"\n", tok.Decode(plain.gen).c_str());
  }
  if (do_spec && !spec_first) {
    spec = RunSpec(model, prompt_ids, steps);
    PrintRun("spec ", spec);
    std::printf("[mtp_probe] spec_text=\"%s\"\n", tok.Decode(spec.gen).c_str());
    std::printf("[mtp_probe] spec_mtp_prefilled=%u\n", model.MtpPrefilledPositions());
  }

  bool identical = true;
  if (do_plain && do_spec) {
    identical = (plain.gen == spec.gen);
    std::printf("[mtp_probe] outputs_identical=%s\n", identical ? "true" : "false");
    if (!identical) {
      std::printf("[mtp_probe] plain_ids:");
      for (uint32_t id : plain.gen) std::printf(" %u", id);
      std::printf("\n[mtp_probe] spec_ids:");
      for (uint32_t id : spec.gen) std::printf(" %u", id);
      std::printf("\n");
    }
  }

  const double rate =
      spec.drafted > 0 ? 100.0 * static_cast<double>(spec.accepted) / spec.drafted : 0.0;
  std::printf("[mtp_probe] SUMMARY accept_rate_pct=%.2f plain_ms_per_token=%.3f "
              "spec_ms_per_token=%.3f speedup=%.4f\n",
              rate,
              plain.gen.empty() ? 0.0 : (plain.decode_ms + plain.draft_ms) / plain.gen.size(),
              spec.gen.empty() ? 0.0 : (spec.decode_ms + spec.draft_ms) / spec.gen.size(),
              spec.gen.empty() || (spec.decode_ms + spec.draft_ms) <= 0.0
                  ? 0.0
                  : (plain.decode_ms + plain.draft_ms) / plain.gen.size() /
                        ((spec.decode_ms + spec.draft_ms) / spec.gen.size()));

  if (!out_json.empty()) {
    FILE* f = std::fopen(out_json.c_str(), "wb");
    if (f) {
      std::fprintf(f, "{\n  \"tool\": \"Taylormade n22_mtp_probe\",\n");
      std::fprintf(f, "  \"prompt\": \"%s\",\n  \"prompt_len\": %zu,\n  \"steps\": %d,\n",
                   JsonStr(prompt).c_str(), prompt_ids.size(), steps);
      std::fprintf(f, "  \"init_ms\": %.3f,\n  \"mode\": \"%s\",\n", init_ms, mode.c_str());
      std::fprintf(f,
                   "  \"plain\": {\"tokens\": %zu, \"forwards\": %d, \"decode_ms\": %.3f, "
                   "\"draft_ms\": %.3f, \"ms_per_token\": %.3f},\n",
                   plain.gen.size(), plain.forwards, plain.decode_ms, plain.draft_ms,
                   plain.gen.empty() ? 0.0
                                     : (plain.decode_ms + plain.draft_ms) / plain.gen.size());
      std::fprintf(f,
                   "  \"spec\": {\"tokens\": %zu, \"forwards\": %d, \"decode_ms\": %.3f, "
                   "\"draft_ms\": %.3f, \"ms_per_token\": %.3f, \"drafted\": %d, "
                   "\"accepted\": %d, \"accept_rate_pct\": %.3f},\n",
                   spec.gen.size(), spec.forwards, spec.decode_ms, spec.draft_ms,
                   spec.gen.empty() ? 0.0 : (spec.decode_ms + spec.draft_ms) / spec.gen.size(),
                   spec.drafted, spec.accepted, rate);
      std::fprintf(f, "  \"outputs_identical\": %s\n}\n", identical ? "true" : "false");
      std::fclose(f);
      std::printf("[mtp_probe] wrote %s\n", out_json.c_str());
    } else {
      std::fprintf(stderr, "[mtp_probe] could not write %s\n", out_json.c_str());
    }
  }
  return identical ? 0 : 3;
}
