#include "pack/pack_roles.h"

#include <cstring>

namespace tmade {
namespace {

bool Has(const std::string& s, const char* needle) {
  return s.find(needle) != std::string::npos;
}

}  // namespace

const char* TensorRoleName(TensorRole r) {  switch (r) {
    case TensorRole::Dense: return "dense";
    case TensorRole::Expert: return "expert";
    case TensorRole::RouterGate: return "router_gate";
    case TensorRole::Norm: return "norm";
  }
  return "unknown";
}

TensorRole ClassifyTensorRole(const std::string& n) {
  // Order matters: an expert tensor is also an "mlp" tensor, and the router gate
  // must not fall into the generic dense bucket because it carries the largest
  // outliers in the model.
  if (Has(n, "mlp.experts.")) return TensorRole::Expert;
  if (Has(n, "mlp.gate.weight")) return TensorRole::RouterGate;
  if (Has(n, "hc_norm.weight")) return TensorRole::Norm;
  if (Has(n, "norm.weight") || Has(n, "q_norm.weight") || Has(n, "k_norm.weight") ||
      Has(n, "layernorm.weight")) {
    return TensorRole::Norm;
  }
  if (Has(n, "A_log") || Has(n, "dt_bias")) return TensorRole::Norm;
  return TensorRole::Dense;
}

QuantType QuantForRole(const ModelSpec& sp, TensorRole role, ExpertQuantChoice expert_choice) {
  switch (role) {
    case TensorRole::Dense: return sp.quant_policy.dense_quant;
    case TensorRole::Expert:
      return expert_choice == ExpertQuantChoice::Hot ? sp.quant_policy.hot_expert_quant
                                                     : sp.quant_policy.cold_expert_quant;
    case TensorRole::RouterGate: return sp.quant_policy.router_gate_quant;
    case TensorRole::Norm: return sp.quant_policy.norm_quant;
  }
  return sp.quant_policy.dense_quant;
}

}  // namespace tmade
