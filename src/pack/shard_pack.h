// Taylormade — pack a real safetensors shard into a .n22 store.
//
// Two things make real checkpoints different from the M2 fixtures:
//   * tensor names carry the full model path, so they are rewritten to the
//     layer-relative form the runtime looks up
//   * routed experts are stored as one stacked 3-D tensor per projection, so a
//     [n_experts, X, Y] tensor becomes n_experts records. Each is read by byte
//     range, so a 1.7 GB tensor never has to be resident.

#pragma once

#include "core/model_spec.h"
#include "io/safetensors.h"
#include "pack/n22_pack.h"
#include "pack/pack_roles.h"

#include <cstdint>
#include <string>
#include <vector>

namespace tmade {

struct ShardPackOptions {
  std::string layer_prefix;  // e.g. "model.language_model.layers.0."
  bool split_stacked_experts = true;
  // Half-open expert range; {0, 0} means "all". Used for bounded trials.
  uint32_t expert_begin = 0;
  uint32_t expert_end = 0;
  ExpertQuantChoice expert_choice = ExpertQuantChoice::Hot;
  // Experts with index >= cold_expert_from use cold_expert_quant (D1 Option B split).
  uint32_t cold_expert_from = 0xFFFFFFFFu;
};

struct PackedTensorStat {
  std::string name;
  TensorRole role = TensorRole::Dense;
  QuantType quant = QuantType::Q8_G32;
  uint32_t rows = 0;
  uint32_t cols = 0;
  uint64_t source_bytes = 0;
  uint64_t packed_bytes = 0;
  double rel_l2 = 0.0;  // dequantised vs source, measured during packing
  double cosine = 1.0;
  bool f32_fallback = false;  // width not divisible by 32, kept exact
};

struct ShardPackResult {
  std::vector<QuantizedTensor> tensors;
  std::vector<PackedTensorStat> stats;
  uint64_t source_bytes = 0;
  uint64_t packed_bytes = 0;
};

// Converts every tensor under `layer_prefix` into .n22 records. Each record is
// dequantised and compared against its source immediately, so a broken
// quantiser shows up per tensor rather than as one anonymous bad number.
bool PackShard(const SafetensorsFile& st, const ModelSpec& spec, const ShardPackOptions& opts,
               ShardPackResult& out, std::string& err);

}  // namespace tmade
