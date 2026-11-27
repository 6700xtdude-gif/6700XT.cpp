// Taylormade — map a checkpoint tensor name to a quantisation role.
//
// The roles and their precisions already live in MODEL_SPEC.json
// (`quant_policy`), so the packer only has to say *what kind of tensor* this is.
// Keeping the mapping here and the precision there means the store build can be
// re-targeted (for example all-experts Q3) without touching code.

#pragma once

#include "core/model_spec.h"

#include <string>

namespace tmade {

enum class TensorRole {
  Dense,      // attention / GDN / hyper-connection projections
  Expert,     // routed expert fc1/fc2
  RouterGate, // MoE router: high outlier magnitude, needs F32
  Norm,       // RMSNorm weights, GDN A_log and dt_bias
};

TensorRole ClassifyTensorRole(const std::string& layer_relative_name);

// Which expert precision to use when packing.
enum class ExpertQuantChoice { Hot, Cold };

const char* TensorRoleName(TensorRole r);

QuantType QuantForRole(const ModelSpec& sp, TensorRole role, ExpertQuantChoice expert_choice);

}  // namespace tmade
