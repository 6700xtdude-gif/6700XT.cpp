#pragma once
// SPEC-002 Invariant I1: All model dimensions & quant policies come exclusively from ModelSpec JSON.

#include <cstdint>
#include <string>
#include <vector>

namespace tmade {

enum class LayerType : uint8_t {
  LinearAttention = 0,
  IndexedAttention = 1,
};

enum class QuantType : uint8_t {
  F32 = 0,
  Q8_G32 = 1,
  Q4_G32 = 2,
  Q3_G32 = 3,
  I64 = 4,
};

struct QuantPolicy {
  QuantType dense_quant = QuantType::Q8_G32;
  QuantType hot_expert_quant = QuantType::Q4_G32;
  QuantType cold_expert_quant = QuantType::Q3_G32;
  QuantType router_gate_quant = QuantType::F32;
  QuantType norm_quant = QuantType::F32;
};

struct ModelSpec {
  std::string model_name;
  std::string model_type;
  std::string spec_sha256;

  uint32_t hidden_size = 0;
  uint32_t num_hidden_layers = 0;
  uint32_t hc_count = 0;
  uint32_t hc_lowrank = 0;
  float rms_norm_eps = 1e-6f;
  uint32_t vocab_size = 0;
  std::vector<LayerType> layer_types;

  // Gated DeltaNet (linear_attention)
  uint32_t linear_conv_kernel_dim = 0;
  uint32_t linear_key_head_dim = 0;
  uint32_t linear_num_key_heads = 0;
  uint32_t linear_num_value_heads = 0;
  uint32_t linear_value_head_dim = 0;
  std::string hidden_act;
  std::string output_gate_type;

  // Full Attention + QSA Indexer (indexed_attention)
  uint32_t num_attention_heads = 0;
  uint32_t num_key_value_heads = 0;
  uint32_t head_dim = 0;
  double rope_theta = 10000000.0;
  double partial_rotary_factor = 0.25;
  uint32_t indexer_n_heads = 0;
  uint32_t indexer_kv_heads = 0;
  uint32_t indexer_head_dim = 0;
  uint32_t indexer_budget = 0;
  uint32_t indexer_compress_ratio = 0;

  // Sparse MoE
  uint32_t num_experts = 0;
  uint32_t num_experts_per_tok = 0;
  bool norm_topk_prob = true;
  uint32_t moe_intermediate_size = 0;
  uint32_t shared_expert_intermediate_size = 0;

  std::vector<uint32_t> ple_layer_ids;
  uint32_t eos_token_id = 0xFFFFFFFFu;
  QuantPolicy quant_policy;

  // Derived helpers (never hardcoded)
  uint32_t hc_hidden_size() const { return hc_count * hidden_size; }
  uint32_t linear_key_dim() const { return linear_num_key_heads * linear_key_head_dim; }
  uint32_t linear_val_dim() const { return linear_num_value_heads * linear_value_head_dim; }
  uint32_t linear_conv_dim() const { return 2u * linear_key_dim() + linear_val_dim(); }
  uint32_t rotary_dim() const { return static_cast<uint32_t>(head_dim * partial_rotary_factor); }
  uint32_t attn_q_dim() const { return num_attention_heads * head_dim; }
  uint32_t attn_kv_dim() const { return num_key_value_heads * head_dim; }
  uint32_t indexer_qk_out_dim() const { return (indexer_n_heads + indexer_kv_heads) * indexer_head_dim; }
};

bool LoadModelSpec(const std::string& path, ModelSpec& out, std::string& err);
QuantType ParseQuantType(const std::string& name);
const char* QuantTypeName(QuantType q);
std::string ComputeSha256Hex(const void* data, size_t size);

}  // namespace tmade
