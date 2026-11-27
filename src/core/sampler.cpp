#include "core/sampler.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace tmade {

uint64_t Sampler::NextU64() {
  // xorshift64*
  state_ ^= state_ >> 12;
  state_ ^= state_ << 25;
  state_ ^= state_ >> 27;
  return state_ * 2685821657736338717ull;
}

double Sampler::NextUnit() {
  return static_cast<double>(NextU64() >> 11) / 9007199254740992.0;  // [0,1)
}

uint32_t Sampler::Pick(const std::vector<float>& logits, const SamplerConfig& cfg) {
  if (logits.empty()) return 0;

  if (cfg.temperature <= 0.0f) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < logits.size(); ++i) {
      if (logits[i] > logits[best]) best = i;
    }
    return best;
  }

  const float inv_t = 1.0f / cfg.temperature;
  float mx = logits[0];
  for (float v : logits) mx = std::max(mx, v);

  std::vector<uint32_t> idx(logits.size());
  std::iota(idx.begin(), idx.end(), 0u);
  std::vector<double> probs(logits.size());
  double sum = 0.0;
  for (size_t i = 0; i < logits.size(); ++i) {
    double e = std::exp(static_cast<double>(logits[i] - mx) * inv_t);
    probs[i] = e;
    sum += e;
  }
  if (sum <= 0.0) return 0;

  // Nucleus: keep the smallest set whose cumulative mass reaches top_p.
  std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return probs[a] > probs[b]; });
  double cum = 0.0;
  size_t keep = 0;
  for (; keep < idx.size(); ++keep) {
    cum += probs[idx[keep]] / sum;
    if (cum >= cfg.top_p) { ++keep; break; }
  }
  if (keep == 0) keep = 1;

  double cut = 0.0;
  for (size_t i = 0; i < keep; ++i) cut += probs[idx[i]] / sum;
  double r = NextUnit() * cut;
  double acc = 0.0;
  for (size_t i = 0; i < keep; ++i) {
    acc += probs[idx[i]] / sum;
    if (r <= acc) return idx[i];
  }
  return idx[keep - 1];
}

}  // namespace tmade
