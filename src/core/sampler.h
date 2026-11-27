#pragma once
// Taylormade sampler - deterministic at seed 6700 (SPEC-002 Invariant I7).

#include <cstdint>
#include <vector>

namespace tmade {

struct SamplerConfig {
  float temperature = 0.7f;
  float top_p = 1.0f;
  uint32_t max_tokens = 64;
  uint64_t seed = 6700;
};

class Sampler {
 public:
  void Seed(uint64_t s) { state_ = s ? s : 0x9E3779B97F4A7C15ull; }

  // temperature <= 0 => argmax (deterministic). Otherwise nucleus sampling with a
  // xorshift stream seeded from `seed`.
  uint32_t Pick(const std::vector<float>& logits, const SamplerConfig& cfg);

 private:
  uint64_t NextU64();
  double NextUnit();
  uint64_t state_ = 6700;
};

}  // namespace tmade
