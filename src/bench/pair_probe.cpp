// n22_pair_probe - two-token wavefront verify: exactness + cost.
//
// Reference path: two sequential Logits calls (t1 then t2).
// Wavefront path: GraphModel::LogitsPair(prefix, t1, t2), which runs t1 at layer l
// while t2 runs at layer l-1 and overlaps t2's dense pass with t1's expert batch.
//
// Gate 1 (correctness): logits after t1, logits after t2, and a full readback of
// persistent state must be bit-identical between the two paths.
// Gate 2 (cost): pair_ms / seq_ms. Speculation needs this well under 2.0 to pay.
//
//   n22_pair_probe [store] [spec] [ple] [tokenizer] [hot_file|-] [hot_n] [rounds]

#include "core/tokenizer.h"
#include "serve/graph_model.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

}  // namespace

int main(int argc, char** argv) {
  const std::string store_dir = (argc > 1) ? argv[1] : "D:\\taylormade_m4\\store_d1";
  const std::string spec_path = (argc > 2) ? argv[2] : "specs/qwen38_flash_next.model_spec.json";
  const std::string ple_path = (argc > 3) ? argv[3] : "D:\\taylormade_m4\\store\\ple.pler";
  const std::string tok_dir = (argc > 4) ? argv[4] : "tokenizer";
  const std::string hot_file = (argc > 5 && std::string(argv[5]) != "-") ? argv[5] : "";
  const uint32_t hot_n = (argc > 6) ? static_cast<uint32_t>(std::max(0, std::atoi(argv[6]))) : 3u;
  const int rounds = (argc > 7) ? std::max(1, std::atoi(argv[7])) : 3;
  const std::string prompt = "The capital of France is";

  tmade::Tokenizer tok;
  {
    std::string terr;
    if (!tok.Load(tok_dir, terr)) {
      std::fprintf(stderr, "[pair] tokenizer load warning (%s)\n", terr.c_str());
    }
  }

  tmade::GraphModel::Config cfg;
  cfg.store_dir = store_dir;
  cfg.spec_path = spec_path;
  cfg.ple_path = ple_path;
  cfg.max_layers = 48;
  cfg.enable_mtp = false;  // main path only; MTP state is not part of this gate
  cfg.hot_experts_per_layer = hot_n;
  cfg.hot_set_file = hot_file;

  tmade::GraphModel model;
  std::string err;
  if (!model.Init(cfg, err)) {
    std::fprintf(stderr, "[pair] GraphModel::Init failed: %s\n", err.c_str());
    return 1;
  }

  std::vector<uint32_t> prefix = tok.Encode(prompt);
  if (prefix.empty()) {
    std::fprintf(stderr, "[pair] prompt tokenised to nothing\n");
    return 1;
  }
  {
    double vram = 0.0, shared = 0.0;
    model.QueryVram(vram, shared);
    std::printf("[pair] vram_mib_after_init=%.1f\n", vram);
  }

  // Pick two fixed tokens with a scratch pass (greedy), then reset.
  std::vector<float> l0 = model.Logits(prefix);
  const uint32_t t1 = Argmax(l0);
  std::vector<uint32_t> p1 = prefix;
  p1.push_back(t1);
  std::vector<float> l1 = model.Logits(p1);
  const uint32_t t2 = Argmax(l1);
  model.ResetState();

  std::printf("[pair] prefix_len=%zu t1=%u t2=%u hot_n=%u rounds=%d\n", prefix.size(), t1, t2,
              hot_n, rounds);

  // ---- Gate 1: exactness vs two sequential forwards ----
  model.ResetState();
  std::vector<float> s0 = model.Logits(prefix);  // prefill
  (void)s0;
  std::vector<float> seq1 = model.Logits(p1);
  std::vector<uint32_t> p2 = p1;
  p2.push_back(t2);
  std::vector<float> seq2 = model.Logits(p2);
  std::vector<uint8_t> seq_state;
  const bool seq_ok = model.ReadbackAll(seq_state);
  const std::vector<uint32_t> seq_ids = model.cached_ids();

  model.ResetState();
  std::vector<float> s0b = model.Logits(prefix);
  (void)s0b;
  std::vector<float> pair1, pair2;
  if (!model.LogitsPair(prefix, t1, t2, pair1, pair2)) {
    std::fprintf(stderr, "[pair] LogitsPair returned false\n");
    return 1;
  }
  std::vector<uint8_t> pair_state;
  const bool pair_ok = model.ReadbackAll(pair_state);
  const std::vector<uint32_t> pair_ids = model.cached_ids();

  auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
  };
  const bool logits1_ok = same(seq1, pair1);
  const bool logits2_ok = same(seq2, pair2);
  const bool ids_ok = (seq_ids == pair_ids);
  const bool state_ok = seq_ok && pair_ok && seq_state.size() == pair_state.size() &&
                        std::memcmp(seq_state.data(), pair_state.data(), seq_state.size()) == 0;

  std::printf("[pair] EXACT logits_after_t1=%s logits_after_t2=%s cached_ids=%s state_bytes=%zu=%s\n",
              logits1_ok ? "true" : "false", logits2_ok ? "true" : "false",
              ids_ok ? "true" : "false", seq_state.size(), state_ok ? "true" : "false");
  if (!logits1_ok || !logits2_ok || !ids_ok || !state_ok) {
    std::printf("[pair] MISMATCH: wavefront is not bit-identical; stop here\n");
    return 2;
  }

  // ---- Gate 3: rejected draft -> rollback must equal "after t1" behaviourally ----
  // Full-buffer compare is not valid here: untouched KV slots past the used range
  // are not canonical (ResetState does not scrub them), so a byte compare would
  // flag stale tails. Instead, run one more token from the restored state and
  // require bit-identical logits vs the reference that never saw t2.
  model.ResetState();
  (void)model.Logits(prefix);
  std::vector<float> ref_after_t1 = model.Logits(p1);  // reference state after t1
  const uint32_t good = Argmax(ref_after_t1);
  std::vector<uint32_t> p1g = p1;
  p1g.push_back(good);
  std::vector<float> ref_next = model.Logits(p1g);  // extends the restored state

  model.ResetState();
  (void)model.Logits(prefix);
  std::vector<float> c1, c2;
  if (!model.LogitsPair(prefix, t1, t2, c1, c2, /*checkpoint=*/true)) {
    std::fprintf(stderr, "[pair] checkpointed LogitsPair returned false\n");
    return 1;
  }
  model.RollbackPair();
  std::vector<float> rb_next = model.Logits(p1g);

  const bool rb_next_ok = same(ref_next, rb_next);
  const bool rb_logits_ok = same(c1, ref_after_t1);
  std::printf("[pair] ROLLBACK next_token_logits=%s logits_after_t1=%s good=%u\n",
              rb_next_ok ? "true" : "false", rb_logits_ok ? "true" : "false", good);

  // Gate 3b: same test through the generic Snapshot/Rollback API (host staging).
  // Separates "pair checkpoint is wrong" from "the rollback API is wrong".
  model.ResetState();
  (void)model.Logits(prefix);
  (void)model.Logits(p1);
  const auto generic_ck = model.SnapshotSpeculativeState();
  (void)model.Logits(p2);
  model.RollbackSpeculativeState(generic_ck);
  std::vector<float> rb_generic = model.Logits(p1g);
  const bool rb_generic_ok = same(ref_next, rb_generic);
  auto max_diff = [&](const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    if (a.size() != b.size()) return -1.0;
    for (size_t i = 0; i < a.size(); ++i) {
      const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
      if (d > m) m = d;
    }
    return m;
  };
  std::printf("[pair] ROLLBACK_GENERIC next_token_logits=%s max_abs_diff=%.6g\n",
              rb_generic_ok ? "true" : "false", max_diff(ref_next, rb_generic));
  std::printf("[pair] ROLLBACK_PAIR    max_abs_diff=%.6g\n", max_diff(ref_next, rb_next));
  {
    double vram = 0.0, shared = 0.0;
    model.QueryVram(vram, shared);
    std::printf("[pair] vram_mib_after_pair_slots=%.1f\n", vram);
  }

  if (!rb_next_ok || !rb_logits_ok) return 2;

  // ---- Gate 2: cost, alternating order to cancel warm-up bias ----
  double seq_ms = 0.0, pair_ms = 0.0;
  for (int r = 0; r < rounds; ++r) {
    if (r % 2 == 0) {
      model.ResetState();
      (void)model.Logits(prefix);
      const auto t0 = std::chrono::steady_clock::now();
      (void)model.Logits(p1);
      (void)model.Logits(p2);
      seq_ms += MsSince(t0);

      model.ResetState();
      (void)model.Logits(prefix);
      const auto t1m = std::chrono::steady_clock::now();
      std::vector<float> q1, q2;
      (void)model.LogitsPair(prefix, t1, t2, q1, q2);
      pair_ms += MsSince(t1m);
    } else {
      model.ResetState();
      (void)model.Logits(prefix);
      const auto t0 = std::chrono::steady_clock::now();
      std::vector<float> q1, q2;
      (void)model.LogitsPair(prefix, t1, t2, q1, q2);
      pair_ms += MsSince(t0);

      model.ResetState();
      (void)model.Logits(prefix);
      const auto t1m = std::chrono::steady_clock::now();
      (void)model.Logits(p1);
      (void)model.Logits(p2);
      seq_ms += MsSince(t1m);
    }
    std::printf("[pair] round %d done (seq=%.1f pair=%.1f ms cumulative)\n", r + 1, seq_ms,
                pair_ms);
  }

  const double seq_avg = seq_ms / rounds;
  const double pair_avg = pair_ms / rounds;
  const double per_token = 0.5 * pair_avg;  // two tokens per pair
  std::printf("[pair] TIMING seq_2tok_ms=%.3f pair_2tok_ms=%.3f ratio=%.4f "
              "pair_per_token_ms=%.3f speedup_vs_plain=%.4f\n",
              seq_avg, pair_avg, seq_avg > 0.0 ? pair_avg / seq_avg : 0.0, per_token,
              per_token > 0.0 ? (0.5 * seq_avg) / per_token : 0.0);
  return 0;
}
