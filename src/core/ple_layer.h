// Taylormade — PLE layer (n-gram embeddings injected into the widened residual).
//
// Reference: Qwen4ExpTextPLELayer in transformers/models/qwen4_exp/modeling_qwen4_exp.py.
//
// Shape story, which is why this is not a plain embedding add: the residual
// stream is four-branch (hc_count = 4), so the layer projects the concatenated
// n-gram embedding to a key per branch and one shared value, gates the value by
// the normalised key/query agreement, then adds a dilated depthwise convolution
// so the injected features carry local lexical context.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace tmade {

struct PleLayerWeights {
  // Row-major [out_features, in_features], matching the checkpoint layout.
  std::vector<float> key_proj;    // [hc_count * hidden, ple_embed_dim]
  std::vector<float> value_proj;  // [hidden, ple_embed_dim]
  std::vector<float> norm_key;    // [hc_count * hidden]
  std::vector<float> norm_query;  // [hc_count * hidden]
  std::vector<float> norm_conv;   // [hc_count * hidden]
  std::vector<float> conv1d;      // [hc_count * hidden, ple_conv_kernel_size]
};

struct PleLayerShape {
  // All dimensions come from MODEL_SPEC.json; nothing here is defaulted to a
  // model-specific value (Invariant I1).
  uint32_t hidden = 0;
  uint32_t hc_count = 0;
  uint32_t ple_embed_dim = 0;
  uint32_t conv_kernel = 0;
  uint32_t conv_dilation = 0;
  float rms_eps = 0.0f;

  uint32_t hc_hidden() const { return hidden * hc_count; }
  uint32_t short_conv_state_len() const { return (conv_kernel - 1) * conv_dilation; }
};

class PleLayer {
 public:
  bool Init(const PleLayerShape& shape, const PleLayerWeights& w, std::string& err);

  // hidden_in  [t * hc_hidden]   widened residual
  // embeddings [t * ple_embed_dim]
  // out        [t * hc_hidden]   the PLE contribution, to be added to hidden_in
  bool Forward(const float* hidden_in, const float* embeddings, uint32_t t, float* out) const;

  const std::vector<float>& LastGate() const { return gate_; }
  const PleLayerShape& Shape() const { return shape_; }

 private:
  PleLayerShape shape_;
  PleLayerWeights w_;
  mutable std::vector<float> gate_;

  // Scratch, sized once.
  mutable std::vector<float> key_;      // [t * hc_hidden]
  mutable std::vector<float> value_;    // [t * hidden]
  mutable std::vector<float> qnorm_;    // [t * hc_hidden]
  mutable std::vector<float> gated_;    // [t * hc_hidden]
  mutable std::vector<float> gn_;       // [t * hc_hidden]
  mutable std::vector<float> conv_;     // [t * hc_hidden]
};

}  // namespace tmade
