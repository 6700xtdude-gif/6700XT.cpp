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
  // This must mirror the pack choices in LayerRuntime::BuildAndUploadLayer, which
  // is what M2 actually validated. Divergence here means the store no longer
  // describes the model that was tested.
  if (Has(n, "mlp.experts.")) return TensorRole::Expert;
  // Router and its gates carry the largest outliers in the model; the runtime
  // keeps them F32 (router_gate_quant) because quantising them distorts routing.
  if (Has(n, "mlp.gate.weight")) return TensorRole::RouterGate;
  if (Has(n, "shared_expert_gate")) return TensorRole::RouterGate;
  if (Has(n, "block_inject_weight")) return TensorRole::RouterGate;
  // Norm weights, and the GDN conv / decay / beta parameters.
  if (Has(n, "hc_norm.weight")) return TensorRole::Norm;
  if (Has(n, "norm.weight") || Has(n, "q_norm.weight") || Has(n, "k_norm.weight") ||
      Has(n, "layernorm.weight") || Has(n, "norm_conv.weight") || Has(n, "norm_key.weight") ||
      Has(n, "norm_query.weight") || Has(n, "pre_fc_norm_embedding.weight") ||
      Has(n, "pre_fc_norm_hidden.weight")) {
    return TensorRole::Norm;
  }
  if (Has(n, "A_log") || Has(n, "dt_bias") || Has(n, "conv1d.weight")) return TensorRole::Norm;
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
