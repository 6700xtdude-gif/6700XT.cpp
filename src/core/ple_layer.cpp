#include "core/ple_layer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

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

// Grouped RMSNorm: runs of `group` elements normalised independently, with the
// (1 + w) output scaling the reference uses (weights are stored zero-initialised,
// so the effective scale starts at 1).
inline void RmsNormGroup(const float* src, const float* w, float* dst, uint32_t count,
                         uint32_t group, float eps) {
  for (uint32_t base = 0; base < count; base += group) {
    float ss = 0.0f;
    for (uint32_t d = 0; d < group; ++d) {
      const float v = src[base + d];
      ss += v * v;
    }
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(group) + eps);
    for (uint32_t d = 0; d < group; ++d) {
      dst[base + d] = src[base + d] * inv * (1.0f + w[base + d]);
    }
  }
}

inline float Silu(float v) { return v / (1.0f + std::exp(-v)); }

}  // namespace

bool PleLayer::Init(const PleLayerShape& shape, const PleLayerWeights& w, std::string& err) {
  shape_ = shape;
  w_ = w;
  if (shape_.hidden == 0 || shape_.hc_count == 0 || shape_.ple_embed_dim == 0 ||
      shape_.conv_kernel < 1 || shape_.conv_dilation < 1 || shape_.rms_eps <= 0.0f) {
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

  conv_state_.assign(static_cast<size_t>(shape_.short_conv_state_len()) * hcH, 0.0f);
  return true;
}

void PleLayer::ResetState() {
  std::fill(conv_state_.begin(), conv_state_.end(), 0.0f);
}

void PleLayer::RestoreConvState(const std::vector<float>& s) {
  const size_t n = conv_state_.size();
  // Restore bit-for-bit; zero-pad shorter snapshots and truncate longer ones so
  // the conv history length is always short_conv_state_len()*hc_hidden().
  for (size_t i = 0; i < n; ++i) conv_state_[i] = (i < s.size()) ? s[i] : 0.0f;
}

bool PleLayer::Forward(const float* hidden_in, const float* embeddings, uint32_t t, float* out) {
  if (t == 0) return true;

  const uint32_t H = shape_.hidden;
  const uint32_t hc = shape_.hc_count;
  const uint32_t hcH = shape_.hc_hidden();
  const uint32_t E = shape_.ple_embed_dim;  // embedding width, not hidden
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

  for (uint32_t i = 0; i < t; ++i) {
    const float* emb_i = embeddings + static_cast<size_t>(i) * E;
    const size_t bas = static_cast<size_t>(i) * hcH;

    // key = key_proj @ emb (E -> hcH) ; value = value_proj @ emb (E -> H)
    Gemv(w_.key_proj.data(), emb_i, hcH, E, key_.data() + bas);
    Gemv(w_.value_proj.data(), emb_i, H, E, value_.data() + static_cast<size_t>(i) * H);

    RmsNormGroup(key_.data() + bas, w_.norm_key.data(), key_.data() + bas, hcH, H, eps);
    RmsNormGroup(hidden_in + bas, w_.norm_query.data(), qnorm_.data() + bas, hcH, H, eps);

    for (uint32_t b = 0; b < hc; ++b) {
      const size_t off = bas + static_cast<size_t>(b) * H;
      float dot = 0.0f;
      for (uint32_t d = 0; d < H; ++d) dot += key_[off + d] * qnorm_[off + d];

      float g = dot * inv_sqrt_h;
      float mag = std::fabs(g);
      if (mag < 1e-6f) mag = 1e-6f;
      const float s = std::sqrt(mag) * (g < 0.0f ? -1.0f : 1.0f);
      gate_[static_cast<size_t>(i) * hc + b] = s;

      const float sig = 1.0f / (1.0f + std::exp(-s));
      for (uint32_t d = 0; d < H; ++d) {
        gated_[off + d] = sig * value_[static_cast<size_t>(i) * H + d];
      }
    }
    RmsNormGroup(gated_.data() + bas, w_.norm_conv.data(), gn_.data() + bas, hcH, H, eps);
  }

  // Depthwise dilated conv over the state history followed by the new positions.
  combined_.assign(static_cast<size_t>(pad + t) * hcH, 0.0f);
  if (pad) {
    std::memcpy(combined_.data(), conv_state_.data(), static_cast<size_t>(pad) * hcH * sizeof(float));
  }
  std::memcpy(combined_.data() + static_cast<size_t>(pad) * hcH, gn_.data(),
              static_cast<size_t>(t) * hcH * sizeof(float));

  for (uint32_t i = 0; i < t; ++i) {
    for (uint32_t ch = 0; ch < hcH; ++ch) {
      float acc = 0.0f;
      for (uint32_t k = 0; k < K; ++k) {
        // New position i sits at combined[pad + i]; tap k reaches back
        // (K-1-k)*dil steps, which is combined[i + k*dil].
        acc += w_.conv1d[static_cast<size_t>(ch) * K + k] * combined_[static_cast<size_t>(i + k * dil) * hcH + ch];
      }
      conv_[static_cast<size_t>(i) * hcH + ch] = Silu(acc);
    }
  }

  for (size_t idx = 0; idx < static_cast<size_t>(t) * hcH; ++idx) {
    out[idx] = gated_[idx] + conv_[idx];
  }

  // Advance the history to the last `pad` rows of the combined stream.
  if (pad) {
    std::memcpy(conv_state_.data(),
                combined_.data() + static_cast<size_t>(t) * hcH,
                static_cast<size_t>(pad) * hcH * sizeof(float));
  }
  return true;
}

}  // namespace tmade
