// Taylormade — PLE layer (n-gram embeddings injected into the widened residual).
//
// Reference: Qwen4ExpTextPLELayer in transformers/models/qwen4_exp/modeling_qwen4_exp.py.
//
// Shape story, which is why this is not a plain embedding add: the residual
// stream is four-branch (hc_count = 4), so the layer projects the concatenated
// n-gram embedding to a key per branch and one shared value, gates the value by
// the normalised key/query agreement, then adds a dilated depthwise convolution
// so the injected features carry local lexical context.
//
// The convolution is dilate-by-ngram_size with a kernel of four taps, so it
// reaches back (kernel - 1) * dilation = 9 positions. That history is stateful:
// Forward() carries a conv state across calls, which is what makes one-token
// decode match a full prefill. A stateless version silently drops three of the
// four taps on every decode step.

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

  // Clears the convolution history. Call once at the start of a sequence.
  void ResetState();

  // KV / GDN rollback (Part B): the conv1d history is folded forward in place and
  // cannot be rewound by a position counter, so a 1-step speculative rollback
  // must snapshot and restore it byte-for-byte. `conv_state_` is host-resident
  // f32, `short_conv_state_len() * hc_hidden()` elems (no GPU sync needed).
  //   SnapshotConvState(): copy of conv_state_ (bit-identical restore source).
  //   RestoreConvState(): restore; size must match; zero-pad shorter / truncate
  //                       longer input to short_conv_state_len()*hc_hidden();
  //                       empty/short snapshots zero-fill, matching ResetState.
  [[nodiscard]] std::vector<float> SnapshotConvState() const { return conv_state_; }
  void RestoreConvState(const std::vector<float>& s);

  // hidden_in  [t * hc_hidden]      widened residual
  // embeddings [t * ple_embed_dim]
  // out        [t * hc_hidden]      the PLE contribution, added to hidden_in by
  //                                 the caller
  // Consumes and advances the convolution state, so t = 1 per call gives the
  // same result as one call with t = N for the same tokens.
  bool Forward(const float* hidden_in, const float* embeddings, uint32_t t, float* out);

  const std::vector<float>& LastGate() const { return gate_; }
  const PleLayerShape& Shape() const { return shape_; }

 private:
  PleLayerShape shape_;
  PleLayerWeights w_;
  std::vector<float> gate_;  // [t * hc_count]

  // Convolution history: short_conv_state_len() rows of hc_hidden, oldest first.
  std::vector<float> conv_state_;

  // Scratch, grown on demand.
  std::vector<float> key_;    // [t * hc_hidden]
  std::vector<float> value_;  // [t * hidden]
  std::vector<float> qnorm_;  // [t * hc_hidden]
  std::vector<float> gated_;  // [t * hc_hidden]
  std::vector<float> gn_;     // [t * hc_hidden]
  std::vector<float> conv_;   // [t * hc_hidden]
  std::vector<float> combined_;  // [(state_len + t) * hc_hidden]
};

}  // namespace tmade
