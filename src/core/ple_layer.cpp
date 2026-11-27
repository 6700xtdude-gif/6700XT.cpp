#include "core/ple_layer.h"

#include <cmath>
#include <cstdio>

namespace tmade {
namespace {

// out[o] = sum_i W[o, i] * x[i]
void Gemv(const float* w, const float* x, uint32_t out_features, uint32_t in_features,
          float* out) {
  for (uint32_t o = 0; o < out_features; ++o) {
    const float* row = w + static_cast<size_t>(o) * in_features;
    float acc = 0.0f;
    for (uint32_t i = 0; i < in_features; ++i) acc += row[i] * x[i];
    out[o] = acc;
  }
}

}  // namespace

bool PleLayer::Init(const PleLayerShape& shape, const PleLayerWeights& w, std::string& err) {
  shape_ = shape;
  w_ = w;
  if (shape_.hidden == 0 || shape_.hc_count == 0 || shape_.ple_embed_dim == 0 ||
      shape_.conv_kernel == 0 || shape_.conv_dilation == 0 || shape_.rms_eps <= 0.0f) {
    err = "PleLayerShape is incomplete; load it from MODEL_SPEC.json";
    return false;
  }
  const size_t hcH = shape_.hc_hidden();
  const size_t emb = shape_.ple_embed_dim;

  if (w_.key_proj.size() != hcH * emb) { err = "key_proj size mismatch"; return false; }
  if (w_.value_proj.size() != static_cast<size_t>(shape_.hidden) * emb) {
    err = "value_proj size mismatch";
    return false;
  }
  if (w_.norm_key.size() != hcH) { err = "norm_key size mismatch"; return false; }
  if (w_.norm_query.size() != hcH) { err = "norm_query size mismatch"; return false; }
  if (w_.norm_conv.size() != hcH) { err = "norm_conv size mismatch"; return false; }
  if (w_.conv1d.size() != hcH * shape_.conv_kernel) { err = "conv1d size mismatch"; return false; }
  return true;
}

bool PleLayer::Forward(const float* hidden_in, const float* embeddings, uint32_t t, float* out) const {
  const uint32_t H = shape_.hidden;
  const uint32_t hc = shape_.hc_count;
  const uint32_t hcH = shape_.hc_hidden();
  const uint32_t K = shape_.conv_kernel;
  const uint32_t dil = shape_.conv_dilation;
  const uint32_t pad = shape_.short_conv_state_len();
  const float eps = shape_.rms_eps;
  const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));

  key_.assign(static_cast<size_t>(t) * hcH, 0.0f);
  value_.assign(static_cast<size_t>(t) * H, 0.0f);
  qnorm_.assign(static_cast<size_t>(t) * hcH, 0.0f);
  gated_.assign(static_cast<size_t>(t) * hcH, 0.0f);
  gn_.assign(static_cast<size_t>(t) * hcH, 0.0f);
  conv_.assign(static_cast<size_t>(t) * hcH, 0.0f);
  gate_.assign(static_cast<size_t>(t) * hc, 0.0f);

  // key = key_proj @ emb ; value = value_proj @ emb
  for (uint32_t i = 0; i < t; ++i) {
    Gemv(w_.key_proj.data(), embeddings + static_cast<size_t>(i) * H, hcH, H,
         key_.data() + static_cast<size_t>(i) * hcH);
    Gemv(w_.value_proj.data(), embeddings + static_cast<size_t>(i) * H, H, H,
         value_.data() + static_cast<size_t>(i) * H);
  }

  // Grouped RMSNorm in place, then gate, then value scaling.
  for (uint32_t i = 0; i < t; ++i) {
    const size_t bas = static_cast<size_t>(i) * hcH;
    // norm_key over key_
    for (uint32_t g = 0; g < hcH; g += H) {
      float ss = 0.0f;
      for (uint32_t d = 0; d < H; ++d) {
        const float v = key_[bas + g + d];
        ss += v * v;
      }
      const float inv = 1.0f / std::sqrt(ss / static_cast<float>(H) + eps);
      for (uint32_t d = 0; d < H; ++d) {
        key_[bas + g + d] = key_[bas + g + d] * inv * (1.0f + w_.norm_key[g + d]);
      }
    }
    // norm_query over the incoming widened residual
    for (uint32_t g = 0; g < hcH; g += H) {
      float ss = 0.0f;
      for (uint32_t d = 0; d < H; ++d) {
        const float v = hidden_in[bas + g + d];
        ss += v * v;
      }
      const float inv = 1.0f / std::sqrt(ss / static_cast<float>(H) + eps);
      for (uint32_t d = 0; d < H; ++d) {
        qnorm_[bas + g + d] = hidden_in[bas + g + d] * inv * (1.0f + w_.norm_query[g + d]);
      }
    }
    // per-branch gate
    for (uint32_t b = 0; b < hc; ++b) {
      float dot = 0.0f;
      for (uint32_t d = 0; d < H; ++d) {
        dot += key_[bas + b * H + d] * qnorm_[bas + b * H + d];
      }
      float g = dot * inv_sqrt_h;
      // |g| clamped away from zero, then signed sqrt -- matches the reference.
      float mag = std::fabs(g);
      if (mag < 1e-6f) mag = 1e-6f;
      const float s = std::sqrt(mag) * (g < 0.0f ? -1.0f : 1.0f);
      gate_[static_cast<size_t>(i) * hc + b] = s;
      const float sig = 1.0f / (1.0f + std::exp(-s));
      for (uint32_t d = 0; d < H; ++d) {
        gated_[bas + b * H + d] = sig * value_[static_cast<size_t>(i) * H + d];
      }
    }
    // norm_conv over the flattened gated value -> gn_
    for (uint32_t g = 0; g < hcH; g += H) {
      float ss = 0.0f;
      for (uint32_t d = 0; d < H; ++d) {
        const float v = gated_[bas + g + d];
        ss += v * v;
      }
      const float inv = 1.0f / std::sqrt(ss / static_cast<float>(H) + eps);
      for (uint32_t d = 0; d < H; ++d) {
        gn_[bas + g + d] = gated_[bas + g + d] * inv * (1.0f + w_.norm_conv[g + d]);
      }
    }
  }

  // Depthwise dilated conv with left zero padding, then SiLU.
  for (uint32_t i = 0; i < t; ++i) {
    for (uint32_t ch = 0; ch < hcH; ++ch) {
      float acc = 0.0f;
      for (uint32_t k = 0; k < K; ++k) {
        const int64_t src = static_cast<int64_t>(i) - static_cast<int64_t>(pad) +
                            static_cast<int64_t>(k * dil);
        if (src < 0 || src >= static_cast<int64_t>(t)) continue;  // left pad is zero
        acc += w_.conv1d[static_cast<size_t>(ch) * K + k] * gn_[static_cast<size_t>(src) * hcH + ch];
      }
      conv_[static_cast<size_t>(i) * hcH + ch] = acc * (1.0f / (1.0f + std::exp(-acc)));
    }
  }

  for (size_t idx = 0; idx < static_cast<size_t>(t) * hcH; ++idx) {
    out[idx] = gated_[idx] + conv_[idx];
  }
  return true;
}

}  // namespace tmade
