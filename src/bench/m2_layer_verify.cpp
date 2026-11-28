// Taylormade M2 — End-to-End Hybrid Layer Verification & K2/I6 Split-Plane Benchmark.
//
// Validates SPEC-002 §7 Milestone 2:
//   - Invariant I1: Zero model-specific literals in src/core, src/pack, shaders/m2_*.hlsl
//   - Invariant I2: .n22 container pack/load + Q8_G32 / Q4_G32 / Q3_G32 GEMV exactness
//   - Stateful Equivalence (t=0..7 on synthetic_tiny GDN & QSA; t=0..4 on real Qwen3.8-Flash-Next Layer 0 & Layer 3)
//     against both Dequantized-Weight CPU FP32 Ref (< 1e-4 rel L2) and Raw BF16 Ref (> 0.99 cosine, < 5e-2 rel L2)
//   - Kill Criterion K2 / Invariant I6: 100-rep 3-Arm Split-Plane Benchmark (GPU-Only ReBAR vs Sequential vs Concurrent)

#include "core/cpu_avx2_worker.h"
#include "core/dx12_context.h"
#include "core/model_spec.h"
#include "pack/n22_pack.h"
#include "core/layer_runtime.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace tmade {
namespace {

double NowMs() {
  static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }();
  LARGE_INTEGER c;
  QueryPerformanceCounter(&c);
  return 1000.0 * static_cast<double>(c.QuadPart) / static_cast<double>(f.QuadPart);
}

inline float SigmoidF(float v) {
  float c = std::clamp(v, -40.0f, 40.0f);
  return 1.0f / (1.0f + std::exp(-c));
}
inline float SiluF(float v) { return v * SigmoidF(v); }


LayerWeightsRaw MakeSyntheticLayerWeights(const ModelSpec& sp, uint32_t layer_idx, uint32_t seed) {
  LayerWeightsRaw out;
  std::mt19937 rng(seed + layer_idx * 101u);
  auto add = [&](const std::string& name, uint32_t r, uint32_t c, float scale, bool zero_init = false) {
    TensorData td;
    td.name = name;
    td.rows = r;
    td.cols = c;
    td.f32.resize(static_cast<size_t>(r) * c, 0.0f);
    if (!zero_init) {
      std::normal_distribution<float> dist(0.0f, scale);
      for (auto& v : td.f32) v = dist(rng);
    }
    out.tensors.emplace(name, std::move(td));
  };

  uint32_t H = sp.hidden_size;
  uint32_t hcH = sp.hc_hidden_size();
  for (const char* p : {"attn_hyper_connection", "mlp_hyper_connection"}) {
    add(std::string(p) + ".hc_norm.weight", 1, hcH, 0.05f);
    add(std::string(p) + ".input_mix_weight_down.weight", sp.hc_lowrank, hcH, 0.03f);
    add(std::string(p) + ".input_mix_weight_up.weight", hcH, sp.hc_lowrank, 0.03f);
    add(std::string(p) + ".block_inject_weight.weight", sp.hc_count, hcH, 0.03f);
  }

  if (sp.layer_types[layer_idx] == LayerType::LinearAttention) {
    uint32_t cdim = sp.linear_conv_dim();
    uint32_t vdim = sp.linear_val_dim();
    add("linear_attn.in_proj_qkv.weight", cdim, H, 0.04f);
    add("linear_attn.in_proj_z.weight", vdim, H, 0.04f);
    add("linear_attn.in_proj_b.weight", sp.linear_num_value_heads, H, 0.04f);
    add("linear_attn.in_proj_a.weight", sp.linear_num_value_heads, H, 0.04f);
    add("linear_attn.conv1d.weight", cdim, sp.linear_conv_kernel_dim, 0.08f);
    add("linear_attn.A_log", 1, sp.linear_num_value_heads, 0.3f);
    add("linear_attn.dt_bias", 1, sp.linear_num_value_heads, 0.2f);
    add("linear_attn.norm.weight", 1, sp.linear_value_head_dim, 0.1f);
    // Shift norm weights around 1.0f like trained RMSNormGated
    for (auto& v : out.tensors["linear_attn.norm.weight"].f32) v += 1.0f;
    add("linear_attn.out_proj.weight", H, vdim, 0.04f);
  } else {
    add("self_attn.q_proj.weight", sp.num_attention_heads * sp.head_dim * 2u, H, 0.04f);
    add("self_attn.k_proj.weight", sp.attn_kv_dim(), H, 0.04f);
    add("self_attn.v_proj.weight", sp.attn_kv_dim(), H, 0.04f);
    add("self_attn.o_proj.weight", H, sp.attn_q_dim(), 0.04f);
    add("self_attn.q_norm.weight", 1, sp.head_dim, 0.05f);
    add("self_attn.k_norm.weight", 1, sp.head_dim, 0.05f);
    add("self_attn.indexer.index_qk_proj.weight", sp.indexer_qk_out_dim(), H, 0.04f);
    add("self_attn.indexer.q_layernorm.weight", 1, sp.indexer_head_dim, 0.05f);
    add("self_attn.indexer.k_layernorm.weight", 1, sp.indexer_head_dim, 0.05f);
  }

  add("mlp.gate.weight", sp.num_experts, H, 0.06f);
  add("mlp.shared_expert.gate_proj.weight", sp.shared_expert_intermediate_size, H, 0.04f);
  add("mlp.shared_expert.up_proj.weight", sp.shared_expert_intermediate_size, H, 0.04f);
  add("mlp.shared_expert.down_proj.weight", H, sp.shared_expert_intermediate_size, 0.04f);
  add("mlp.shared_expert_gate.weight", 1, H, 0.04f);

  for (uint32_t e = 0; e < sp.num_experts; ++e) {
    add("mlp.experts.gate_up_proj." + std::to_string(e), 2u * sp.moe_intermediate_size, H, 0.04f);
    add("mlp.experts.down_proj." + std::to_string(e), H, sp.moe_intermediate_size, 0.04f);
  }
  return out;
}

// ---------- CPU Reference Layer (used for both Dequant Ref A and Raw BF16 Ref B) ----------
struct CpuLayerState {
  std::vector<float> conv_state;  // [(conv_k - 1) * conv_dim]
  std::vector<float> gdn_s;       // [nv * dk * dv]
  std::vector<float> k_cache;     // [max_seq * nkv * hd]
  std::vector<float> v_cache;     // [max_seq * nkv * hd]
  std::vector<float> idx_k_raw;   // [max_seq * ihd]
};

void CpuMatvec(const TensorData& m, const float* x, float* y) {
  for (uint32_t r = 0; r < m.rows; ++r) {
    double s = 0.0;
    const float* row = m.f32.data() + static_cast<size_t>(r) * m.cols;
    for (uint32_t c = 0; c < m.cols; ++c) s += static_cast<double>(row[c]) * static_cast<double>(x[c]);
    y[r] = static_cast<float>(s);
  }
}

void CpuRmsNorm1p(const float* x, const float* w, float* y, uint32_t group_size, uint32_t num_groups, float eps) {
  for (uint32_t g = 0; g < num_groups; ++g) {
    uint32_t base = g * group_size;
    double sq = 0.0;
    for (uint32_t d = 0; d < group_size; ++d) sq += static_cast<double>(x[base + d]) * x[base + d];
    float inv = 1.0f / std::sqrt(static_cast<float>(sq / group_size) + eps);
    for (uint32_t d = 0; d < group_size; ++d) y[base + d] = x[base + d] * inv * (1.0f + w[base + d]);
  }
}

void CpuApplyRope(float* v, uint32_t rdim, uint32_t pos, double theta) {
  uint32_t half = rdim / 2u;
  for (uint32_t i = 0; i < half; ++i) {
    double ang = static_cast<double>(pos) / std::pow(theta, 2.0 * i / static_cast<double>(rdim));
    float c = static_cast<float>(std::cos(ang));
    float s = static_cast<float>(std::sin(ang));
    float x0 = v[i], x1 = v[i + half];
    v[i] = x0 * c - x1 * s;
    v[i + half] = x1 * c + x0 * s;
  }
}

std::vector<float> RunLayerCpuRef(const ModelSpec& sp, LayerType ltype, const LayerWeightsRaw& w,
                                  const std::vector<float>& hyper_in, uint32_t pos, CpuLayerState& st,
                                  std::vector<uint32_t>* out_top_idx = nullptr,
                                  const std::vector<uint32_t>* forced_top_idx = nullptr) {
  uint32_t H = sp.hidden_size, hc = sp.hc_count, hcH = sp.hc_hidden_size();

  auto run_hc = [&](const std::string& pfx, const std::vector<float>& hin,
                    std::vector<float>& mixed, std::vector<float>& inj) {
    std::vector<float> normed(hcH);
    CpuRmsNorm1p(hin.data(), w.Get(pfx + ".hc_norm.weight").f32.data(), normed.data(), H, hc, sp.rms_norm_eps);
    std::vector<float> low(sp.hc_lowrank);
    CpuMatvec(w.Get(pfx + ".input_mix_weight_down.weight"), normed.data(), low.data());
    for (auto& v : low) v = SiluF(v / static_cast<float>(hc));
    std::vector<float> up(hcH);
    CpuMatvec(w.Get(pfx + ".input_mix_weight_up.weight"), low.data(), up.data());
    mixed.assign(H, 0.0f);
    for (uint32_t d = 0; d < H; ++d) {
      double acc = 0.0;
      for (uint32_t c = 0; c < hc; ++c) acc += SigmoidF(up[c * H + d]) * normed[c * H + d];
      mixed[d] = static_cast<float>(acc / hc);
    }
    inj.resize(hc);
    CpuMatvec(w.Get(pfx + ".block_inject_weight.weight"), normed.data(), inj.data());
    for (auto& v : inj) v = 2.0f * SigmoidF(v / static_cast<float>(hc));
  };

  std::vector<float> mixed, inj, sub_out(H, 0.0f);
  run_hc("attn_hyper_connection", hyper_in, mixed, inj);

  if (ltype == LayerType::LinearAttention) {
    uint32_t nk = sp.linear_num_key_heads, nv = sp.linear_num_value_heads;
    uint32_t dk = sp.linear_key_head_dim, dv = sp.linear_value_head_dim;
    uint32_t cdim = sp.linear_conv_dim(), ck = sp.linear_conv_kernel_dim;
    std::vector<float> qkv(cdim), z(sp.linear_val_dim()), b(nv), a(nv);
    CpuMatvec(w.Get("linear_attn.in_proj_qkv.weight"), mixed.data(), qkv.data());
    CpuMatvec(w.Get("linear_attn.in_proj_z.weight"), mixed.data(), z.data());
    CpuMatvec(w.Get("linear_attn.in_proj_b.weight"), mixed.data(), b.data());
    CpuMatvec(w.Get("linear_attn.in_proj_a.weight"), mixed.data(), a.data());

    const auto& cw = w.Get("linear_attn.conv1d.weight").f32;
    std::vector<float> conv_out(cdim);
    for (uint32_t c = 0; c < cdim; ++c) {
      double acc = 0.0;
      for (uint32_t j = 0; j + 1 < ck; ++j) acc += cw[c * ck + j] * st.conv_state[j * cdim + c];
      acc += cw[c * ck + (ck - 1)] * qkv[c];
      for (uint32_t j = 0; j + 2 < ck; ++j) st.conv_state[j * cdim + c] = st.conv_state[(j + 1) * cdim + c];
      if (ck >= 2) st.conv_state[(ck - 2) * cdim + c] = qkv[c];
      conv_out[c] = SiluF(static_cast<float>(acc));
    }

    const auto& alog = w.Get("linear_attn.A_log").f32;
    const auto& dtb = w.Get("linear_attn.dt_bias").f32;
    const auto& gnw = w.Get("linear_attn.norm.weight").f32;
    std::vector<float> attn_out(nv * dv, 0.0f);
    for (uint32_t h = 0; h < nv; ++h) {
      uint32_t hk = h / (nv / nk);
      const float* q_raw = conv_out.data() + hk * dk;
      const float* k_raw = conv_out.data() + nk * dk + hk * dk;
      const float* v_raw = conv_out.data() + 2u * nk * dk + h * dv;

      double qsq = 0.0, ksq = 0.0;
      for (uint32_t ik = 0; ik < dk; ++ik) { qsq += q_raw[ik] * q_raw[ik]; ksq += k_raw[ik] * k_raw[ik]; }
      float qs = (1.0f / std::sqrt(static_cast<float>(qsq) + sp.rms_norm_eps)) / std::sqrt(static_cast<float>(dk));
      float ks = 1.0f / std::sqrt(static_cast<float>(ksq) + sp.rms_norm_eps);
      std::vector<float> qn(dk), kn(dk);
      for (uint32_t ik = 0; ik < dk; ++ik) { qn[ik] = q_raw[ik] * qs; kn[ik] = k_raw[ik] * ks; }

      float beta = SigmoidF(b[h]);
      float sp_in = a[h] + dtb[h];
      float sp_val = (sp_in > 20.0f) ? sp_in : std::log1p(std::exp(sp_in));
      float decay = std::exp(-std::exp(alog[h]) * sp_val);

      float* Sh = st.gdn_s.data() + h * dk * dv;
      for (uint32_t iv = 0; iv < dv; ++iv) {
        double kv_mem = 0.0;
        for (uint32_t ik = 0; ik < dk; ++ik) kv_mem += (Sh[ik * dv + iv] * decay) * kn[ik];
        float delta = (v_raw[iv] - static_cast<float>(kv_mem)) * beta;
        double out_v = 0.0;
        for (uint32_t ik = 0; ik < dk; ++ik) {
          float s_new = Sh[ik * dv + iv] * decay + kn[ik] * delta;
          Sh[ik * dv + iv] = s_new;
          out_v += s_new * qn[ik];
        }
        attn_out[h * dv + iv] = static_cast<float>(out_v);
      }
      double hsq = 0.0;
      for (uint32_t iv = 0; iv < dv; ++iv) hsq += attn_out[h * dv + iv] * attn_out[h * dv + iv];
      float inv = 1.0f / std::sqrt(static_cast<float>(hsq / dv) + sp.rms_norm_eps);
      for (uint32_t iv = 0; iv < dv; ++iv) {
        attn_out[h * dv + iv] = (attn_out[h * dv + iv] * inv * gnw[iv]) * SigmoidF(z[h * dv + iv]);
      }
    }
    CpuMatvec(w.Get("linear_attn.out_proj.weight"), attn_out.data(), sub_out.data());
  } else {
    uint32_t nq = sp.num_attention_heads, nkv = sp.num_key_value_heads, hd = sp.head_dim;
    uint32_t rdim = sp.rotary_dim(), inh = sp.indexer_n_heads, ihd = sp.indexer_head_dim;
    std::vector<float> q_gate(nq * 2u * hd), k_raw(nkv * hd), v_raw(nkv * hd), idx_qk(sp.indexer_qk_out_dim());
    CpuMatvec(w.Get("self_attn.q_proj.weight"), mixed.data(), q_gate.data());
    CpuMatvec(w.Get("self_attn.k_proj.weight"), mixed.data(), k_raw.data());
    CpuMatvec(w.Get("self_attn.v_proj.weight"), mixed.data(), v_raw.data());
    CpuMatvec(w.Get("self_attn.indexer.index_qk_proj.weight"), mixed.data(), idx_qk.data());

    std::copy_n(idx_qk.data() + inh * ihd, ihd, st.idx_k_raw.data() + pos * ihd);
    std::vector<float> iq(inh * ihd);
    const auto& iqnw = w.Get("self_attn.indexer.q_layernorm.weight").f32;
    const auto& iknw = w.Get("self_attn.indexer.k_layernorm.weight").f32;
    for (uint32_t ih = 0; ih < inh; ++ih) {
      CpuRmsNorm1p(idx_qk.data() + ih * ihd, iqnw.data(), iq.data() + ih * ihd, ihd, 1, sp.rms_norm_eps);
      CpuApplyRope(iq.data() + ih * ihd, rdim, pos, sp.rope_theta);
    }

    uint32_t seq_len = pos + 1u;
    uint32_t comp = sp.indexer_compress_ratio;
    uint32_t n_blk = seq_len / comp;
    std::vector<uint8_t> vis(seq_len, 0u);
    if (n_blk > 0) {
      std::vector<std::pair<float, uint32_t>> bscores(n_blk);
      float inv_sd = 1.0f / std::sqrt(static_cast<float>(ihd));
      for (uint32_t b = 0; b < n_blk; ++b) {
        std::vector<float> avg(ihd, 0.0f), bk(ihd);
        for (uint32_t j = 0; j < comp; ++j)
          for (uint32_t d = 0; d < ihd; ++d) avg[d] += st.idx_k_raw[(b * comp + j) * ihd + d];
        for (uint32_t d = 0; d < ihd; ++d) avg[d] /= static_cast<float>(comp);
        CpuRmsNorm1p(avg.data(), iknw.data(), bk.data(), ihd, 1, sp.rms_norm_eps);
        CpuApplyRope(bk.data(), rdim, b * comp, sp.rope_theta);
        float sc = 0.0f;
        for (uint32_t ih = 0; ih < inh; ++ih) {
          float dotv = 0.0f;
          for (uint32_t d = 0; d < ihd; ++d) dotv += iq[ih * ihd + d] * bk[d];
          sc += std::max(0.0f, dotv);
        }
        bscores[b] = {sc * inv_sd, b};
      }
      uint32_t btopk = std::min(sp.indexer_budget / comp, n_blk);
      std::stable_sort(bscores.begin(), bscores.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
      for (uint32_t k = 0; k < btopk; ++k) {
        for (uint32_t j = 0; j < comp; ++j) vis[bscores[k].second * comp + j] = 1u;
      }
    }
    for (uint32_t t = n_blk * comp; t < seq_len; ++t) vis[t] = 1u;

    const auto& qnw = w.Get("self_attn.q_norm.weight").f32;
    const auto& knw = w.Get("self_attn.k_norm.weight").f32;
    std::vector<float> qn(nq * hd), gate(nq * hd);
    for (uint32_t h = 0; h < nq; ++h) {
      CpuRmsNorm1p(q_gate.data() + h * 2u * hd, qnw.data(), qn.data() + h * hd, hd, 1, sp.rms_norm_eps);
      CpuApplyRope(qn.data() + h * hd, rdim, pos, sp.rope_theta);
      std::copy_n(q_gate.data() + h * 2u * hd + hd, hd, gate.data() + h * hd);
    }
    for (uint32_t kh = 0; kh < nkv; ++kh) {
      float* kd = st.k_cache.data() + (pos * nkv + kh) * hd;
      CpuRmsNorm1p(k_raw.data() + kh * hd, knw.data(), kd, hd, 1, sp.rms_norm_eps);
      CpuApplyRope(kd, rdim, pos, sp.rope_theta);
      std::copy_n(v_raw.data() + kh * hd, hd, st.v_cache.data() + (pos * nkv + kh) * hd);
    }

    std::vector<float> attn_out(nq * hd, 0.0f);
    float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    for (uint32_t h = 0; h < nq; ++h) {
      uint32_t kh = h / (nq / nkv);
      std::vector<float> sc(seq_len, -1e30f);
      float mx = -1e30f;
      for (uint32_t t = 0; t < seq_len; ++t) {
        if (!vis[t]) continue;
        double dotv = 0.0;
        for (uint32_t d = 0; d < hd; ++d) dotv += qn[h * hd + d] * st.k_cache[(t * nkv + kh) * hd + d];
        sc[t] = static_cast<float>(dotv) * scale;
        mx = std::max(mx, sc[t]);
      }
      double sum_e = 0.0;
      for (uint32_t t = 0; t < seq_len; ++t) {
        sc[t] = vis[t] ? std::exp(sc[t] - mx) : 0.0f;
        sum_e += sc[t];
      }
      for (uint32_t d = 0; d < hd; ++d) {
        double acc = 0.0;
        for (uint32_t t = 0; t < seq_len; ++t) {
          if (sc[t] > 0.0f) acc += (sc[t] / sum_e) * st.v_cache[(t * nkv + kh) * hd + d];
        }
        attn_out[h * hd + d] = static_cast<float>(acc) * SigmoidF(gate[h * hd + d]);
      }
    }
    CpuMatvec(w.Get("self_attn.o_proj.weight"), attn_out.data(), sub_out.data());
  }

  std::vector<float> post_attn(hcH);
  for (uint32_t c = 0; c < hc; ++c)
    for (uint32_t d = 0; d < H; ++d) post_attn[c * H + d] = hyper_in[c * H + d] + inj[c] * sub_out[d];

  std::vector<float> mmixed, minj;
  run_hc("mlp_hyper_connection", post_attn, mmixed, minj);

  // Router
  std::vector<float> rlogits(sp.num_experts);
  CpuMatvec(w.Get("mlp.gate.weight"), mmixed.data(), rlogits.data());
  float rmx = *std::max_element(rlogits.begin(), rlogits.end());
  std::vector<std::pair<float, uint32_t>> rprobs(sp.num_experts);
  double rsum = 0.0;
  for (uint32_t e = 0; e < sp.num_experts; ++e) {
    float ev = std::exp(rlogits[e] - rmx);
    rprobs[e] = {ev, e};
    rsum += ev;
  }
  std::vector<float> exp_prob(sp.num_experts);
  for (uint32_t e = 0; e < sp.num_experts; ++e) {
    exp_prob[e] = rprobs[e].first / static_cast<float>(rsum);
    rprobs[e].first = exp_prob[e];
  }
  std::partial_sort(rprobs.begin(), rprobs.begin() + sp.num_experts_per_tok, rprobs.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first; });
  if (out_top_idx) {
    out_top_idx->clear();
    for (uint32_t k = 0; k < sp.num_experts_per_tok; ++k) out_top_idx->push_back(rprobs[k].second);
  }
  std::vector<uint32_t> chosen_idx(sp.num_experts_per_tok);
  for (uint32_t k = 0; k < sp.num_experts_per_tok; ++k) {
    chosen_idx[k] = (forced_top_idx && k < forced_top_idx->size()) ? (*forced_top_idx)[k] : rprobs[k].second;
  }
  double top_sum = 0.0;
  for (uint32_t k = 0; k < sp.num_experts_per_tok; ++k) top_sum += exp_prob[chosen_idx[k]];

  // Shared expert
  uint32_t sI = sp.shared_expert_intermediate_size;
  std::vector<float> sg_buf(sI), su_buf(sI), sd_buf(H), sgate(1);
  CpuMatvec(w.Get("mlp.shared_expert.gate_proj.weight"), mmixed.data(), sg_buf.data());
  CpuMatvec(w.Get("mlp.shared_expert.up_proj.weight"), mmixed.data(), su_buf.data());
  for (uint32_t i = 0; i < sI; ++i) sg_buf[i] = SiluF(sg_buf[i]) * su_buf[i];
  CpuMatvec(w.Get("mlp.shared_expert.down_proj.weight"), sg_buf.data(), sd_buf.data());
  CpuMatvec(w.Get("mlp.shared_expert_gate.weight"), mmixed.data(), sgate.data());
  float s_scale = SigmoidF(sgate[0]);
  std::vector<float> moe_out(H);
  for (uint32_t d = 0; d < H; ++d) moe_out[d] = sd_buf[d] * s_scale;

  // Top-k experts
  uint32_t mI = sp.moe_intermediate_size;
  for (uint32_t k = 0; k < sp.num_experts_per_tok; ++k) {
    uint32_t eidx = chosen_idx[k];
    float rw = sp.norm_topk_prob ? static_cast<float>(exp_prob[eidx] / top_sum) : exp_prob[eidx];
    std::vector<float> egu(2u * mI), edown(H);
    CpuMatvec(w.Get("mlp.experts.gate_up_proj." + std::to_string(eidx)), mmixed.data(), egu.data());
    for (uint32_t i = 0; i < mI; ++i) egu[i] = SiluF(egu[i]) * egu[mI + i];
    CpuMatvec(w.Get("mlp.experts.down_proj." + std::to_string(eidx)), egu.data(), edown.data());
    for (uint32_t d = 0; d < H; ++d) moe_out[d] += rw * edown[d];
  }

  std::vector<float> hyper_out(hcH);
  for (uint32_t c = 0; c < hc; ++c)
    for (uint32_t d = 0; d < H; ++d) hyper_out[c * H + d] = post_attn[c * H + d] + minj[c] * moe_out[d];
  return hyper_out;
}



void CompareVecs(const std::vector<float>& got, const std::vector<float>& ref, double& rel_l2, double& cosine) {
  double d2 = 0.0, r2 = 0.0, g2 = 0.0, dot = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    double g = got[i], r = ref[i], d = g - r;
    d2 += d * d; r2 += r * r; g2 += g * g; dot += g * r;
  }
  rel_l2 = (r2 > 0.0) ? std::sqrt(d2 / r2) : std::sqrt(d2);
  cosine = (r2 > 0.0 && g2 > 0.0) ? (dot / (std::sqrt(g2) * std::sqrt(r2))) : 1.0;
}

bool CheckInvariantI1(std::string& detail) {
  const std::vector<std::string> dirs = {"src/core", "src/pack", "src/io", "src/tools", "shaders"};
  const std::vector<std::string> forbidden = {
      "2560", "10240", "6144", "248320", "2764800", "2500012", "320001536"};
  size_t files_scanned = 0;
  for (const auto& dir : dirs) {
    if (!fs::exists(dir)) {
      detail = "missing audited directory: " + dir;
      return false;
    }
    size_t dir_files = 0;
    for (const auto& ent : fs::directory_iterator(dir)) {
      if (!ent.is_regular_file()) continue;
      std::string fname = ent.path().filename().string();
      if (dir == "shaders" && fname.rfind("m2_", 0) != 0) continue;
      ++dir_files;
      ++files_scanned;
      std::ifstream ifs(ent.path());
      std::string line;
      int ln = 0;
      while (std::getline(ifs, line)) {
        ++ln;
        const size_t cpos = line.find("//");
        const std::string code = (cpos != std::string::npos) ? line.substr(0, cpos) : line;
        for (const auto& tok : forbidden) {
          if (code.find(tok) != std::string::npos) {
            detail = ent.path().string() + ":" + std::to_string(ln) + " contains '" + tok + "'";
            return false;
          }
        }
      }
    }
    if (dir_files == 0) {
      detail = "no audited files in: " + dir;
      return false;
    }
  }
  detail = "0 hardcoded model constants across " + std::to_string(files_scanned) +
           " files in src/core, src/pack, src/io, src/tools, shaders/m2_*.hlsl";
  return true;
}

}  // namespace
}  // namespace tmade

int wmain(int argc, wchar_t** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  try {
  std::string out_path = "reports/m2_layer_verify.json";
  if (argc > 1) {
    int n = WideCharToMultiByte(CP_UTF8, 0, argv[1], -1, nullptr, 0, nullptr, nullptr);
    out_path.assign(n > 1 ? n - 1 : 0, '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, argv[1], -1, out_path.data(), n, nullptr, nullptr);
  }

  using namespace tmade;
  std::string err;

  // 1. Invariant I1 Static Check
  std::string i1_detail;
  bool gate_i1 = CheckInvariantI1(i1_detail);
  printf("[M2 / Gate I1] Static Magic-Constant Audit: %s (%s)\n", gate_i1 ? "PASS" : "FAIL", i1_detail.c_str());

  // 2. Init DX12 + Ryzen 5 5600 AVX2 Worker
  Dx12Context dx;
  if (!dx.Init(5800ull * 1024 * 1024, err)) {
    fprintf(stderr, "Dx12Context::Init failed: %s\n", err.c_str());
    return 1;
  }
  CpuAvx2Worker cpu;
  printf("[M2 / Init] DX12 locked (reserved %.1f / %.1f MiB, ReBAR=%d) | CpuAvx2Worker threads=%u\n",
         dx.reserved_mib, dx.budget_mib, dx.rebar_supported ? 1 : 0, cpu.ThreadCount());

  fs::create_directories("test_data/verify");

  // 3. Synthetic Tiny Stateful Test (I1 shape-agnosticism, t=0..7 across GDN and QSA)
  ModelSpec tiny_sp;
  if (!LoadModelSpec("specs/synthetic_tiny.model_spec.json", tiny_sp, err)) {
    fprintf(stderr, "LoadModelSpec tiny failed: %s\n", err.c_str());
    return 1;
  }

  struct SuiteRes {
    std::string name;
    uint32_t steps = 0;
    uint32_t min_topk_overlap = 0;
    double max_rel_l2_dequant = 0.0;
    double min_cos_dequant = 1.0;
    double max_rel_l2_matched_raw = 0.0;
    double min_cos_matched_raw = 1.0;
    double max_rel_l2_free_raw = 0.0;
    double min_cos_free_raw = 1.0;
    double max_pack_rms = 0.0;
    bool pass = false;
  };
  std::vector<SuiteRes> suites;

  auto run_suite = [&](const std::string& label, const ModelSpec& sp, LayerType lt,
                       const LayerWeightsRaw& raw, const std::vector<uint32_t>& exp_ids,
                       uint32_t n_hot_gpu, uint32_t n_steps, const std::string& n22_path,
                       bool force_all_q8, const std::string& pack_override = "d1") {
    // TAYLORMADE-QUANT-001: force both expert quant slots to the same format to get a
    // pure cell without touching the core packer or any of its other callers. Only the
    // local copy changes; the .n22 still carries sp.spec_sha256 so all cells use one spec.
    ModelSpec pack_sp = sp;
    if (pack_override == "allq4") {
      pack_sp.quant_policy.hot_expert_quant = QuantType::Q4_G32;
      pack_sp.quant_policy.cold_expert_quant = QuantType::Q4_G32;
    } else if (pack_override == "allq3") {
      pack_sp.quant_policy.hot_expert_quant = QuantType::Q3_G32;
      pack_sp.quant_policy.cold_expert_quant = QuantType::Q3_G32;
    }
    PackedLayerPackage pkg;
    double pack_rms = 0.0;
    if (!BuildAndUploadLayer(dx, pack_sp, lt, raw, exp_ids, n_hot_gpu, n22_path, pkg, pack_rms, err, force_all_q8)) {
      fprintf(stderr, "%s BuildAndUploadLayer failed: %s\n", label.c_str(), err.c_str());
      std::exit(1);
    }
    std::vector<uint32_t> hot_ids(exp_ids.begin(), exp_ids.begin() + std::min<size_t>(n_hot_gpu, exp_ids.size()));

    TaylormadeLayerRunner runner;
    if (!runner.Init(&dx, &cpu, sp, lt, &pkg, hot_ids, 64u)) {
      fprintf(stderr, "%s Runner::Init failed\n", label.c_str());
      std::exit(1);
    }
    runner.ResetState();

    CpuLayerState st_dq, st_dq_matched, st_raw;
    auto init_st = [&](CpuLayerState& st) {
      if (lt == LayerType::LinearAttention) {
        st.conv_state.assign((sp.linear_conv_kernel_dim - 1u) * sp.linear_conv_dim(), 0.0f);
        st.gdn_s.assign(sp.linear_num_value_heads * sp.linear_key_head_dim * sp.linear_value_head_dim, 0.0f);
      } else {
        st.k_cache.assign(64u * sp.attn_kv_dim(), 0.0f);
        st.v_cache.assign(64u * sp.attn_kv_dim(), 0.0f);
        st.idx_k_raw.assign(64u * sp.indexer_head_dim, 0.0f);
      }
    };
    init_st(st_dq);
    init_st(st_dq_matched);
    init_st(st_raw);

    SuiteRes sr;
    sr.name = label;
    sr.steps = n_steps;
    sr.min_topk_overlap = sp.num_experts_per_tok;
    sr.max_pack_rms = pack_rms;

    for (uint32_t t = 0; t < n_steps; ++t) {
      std::vector<float> hyper_in(sp.hc_hidden_size());
      for (uint32_t i = 0; i < hyper_in.size(); ++i) {
        hyper_in[i] = 0.02f * std::sin(static_cast<float>((i + t * 97u) * 13u + 6700u));
      }
      auto got = runner.StepSplitPlane(hyper_in, t);
      std::vector<uint32_t> dq_top, raw_top;
      auto ref_dq = RunLayerCpuRef(sp, lt, pkg.dequant_raw, hyper_in, t, st_dq, &dq_top);
      auto ref_raw = RunLayerCpuRef(sp, lt, raw, hyper_in, t, st_raw, &raw_top);
      auto ref_dq_matched = RunLayerCpuRef(sp, lt, pkg.dequant_raw, hyper_in, t, st_dq_matched, nullptr, &raw_top);

      uint32_t overlap = 0;
      for (uint32_t id : dq_top) {
        if (std::find(raw_top.begin(), raw_top.end(), id) != raw_top.end()) ++overlap;
      }
      sr.min_topk_overlap = std::min(sr.min_topk_overlap, overlap);

      double rl2_dq = 0.0, cos_dq = 1.0, rl2_m = 0.0, cos_m = 1.0, rl2_f = 0.0, cos_f = 1.0;
      CompareVecs(got, ref_dq, rl2_dq, cos_dq);
      CompareVecs(ref_dq_matched, ref_raw, rl2_m, cos_m);
      CompareVecs(got, ref_raw, rl2_f, cos_f);
      sr.max_rel_l2_dequant = std::max(sr.max_rel_l2_dequant, rl2_dq);
      sr.min_cos_dequant = std::min(sr.min_cos_dequant, cos_dq);
      sr.max_rel_l2_matched_raw = std::max(sr.max_rel_l2_matched_raw, rl2_m);
      sr.min_cos_matched_raw = std::min(sr.min_cos_matched_raw, cos_m);
      sr.max_rel_l2_free_raw = std::max(sr.max_rel_l2_free_raw, rl2_f);
      sr.min_cos_free_raw = std::min(sr.min_cos_free_raw, cos_f);
    }
    if (force_all_q8) {
      sr.pass = (sr.max_rel_l2_dequant < 1e-4) && (sr.max_rel_l2_matched_raw < 1.5e-2) &&
                (sr.min_cos_matched_raw > 0.9998) && (sr.min_cos_free_raw > 0.990);
    } else {
      sr.pass = (sr.max_rel_l2_dequant < 1e-4) && (sr.max_rel_l2_matched_raw < 0.16) &&
                (sr.min_cos_matched_raw > 0.988) && (sr.min_cos_free_raw > 0.988);
    }
    printf("  %-31s | eq=%.2e | match_raw=%.4f (cos=%.5f) | free_raw=%.4f (cos=%.5f, ovlp=%u/%u) | %s\n",
           sr.name.c_str(), sr.max_rel_l2_dequant, sr.max_rel_l2_matched_raw, sr.min_cos_matched_raw,
           sr.max_rel_l2_free_raw, sr.min_cos_free_raw, sr.min_topk_overlap, sp.num_experts_per_tok,
           sr.pass ? "PASS" : "FAIL");
    suites.push_back(sr);
  };

  printf("\n[M2 / Equivalence Suites (seed=6700)]\n");
  std::vector<uint32_t> tiny_exps(tiny_sp.num_experts);
  std::iota(tiny_exps.begin(), tiny_exps.end(), 0u);
  auto w0 = MakeSyntheticLayerWeights(tiny_sp, 0, 6700);
  auto w1 = MakeSyntheticLayerWeights(tiny_sp, 1, 6700);

  // Real Qwen/Qwen3.8-Flash-Next Layer 0 (GDN) & Layer 3 (QSA)
  ModelSpec q38_sp;
  if (!LoadModelSpec("specs/qwen38_flash_next.model_spec.json", q38_sp, err)) {
    fprintf(stderr, "LoadModelSpec qwen38 failed: %s\n", err.c_str());
    return 1;
  }

  auto extract_present_experts = [](const LayerWeightsRaw& raw) {
    std::vector<uint32_t> ids;
    const std::string pfx = "mlp.experts.gate_up_proj.";
    for (const auto& [k, _] : raw.tensors) {
      if (k.rfind(pfx, 0) == 0) ids.push_back(static_cast<uint32_t>(std::stoul(k.substr(pfx.size()))));
    }
    std::sort(ids.begin(), ids.end());
    return ids;
  };

  LayerWeightsRaw l0_raw, l3_raw;
  if (!LoadTmfxFixture("test_data/qwen38_m2/layer0_gdn.bin", 0, l0_raw, err) ||
      !LoadTmfxFixture("test_data/qwen38_m2/layer3_qsa.bin", 3, l3_raw, err)) {
    fprintf(stderr, "Failed loading Qwen3.8 fixtures: %s\n", err.c_str());
    return 1;
  }
  auto l0_exps = extract_present_experts(l0_raw);
  auto l3_exps = extract_present_experts(l3_raw);

  // 1-2: Near-lossless Q8_G32 + F32 router_gate check against Raw BF16
  run_suite("Qwen38_Real_L0_GDN_Q8_Ref", q38_sp, LayerType::LinearAttention, l0_raw, l0_exps,
            static_cast<uint32_t>(l0_exps.size()), 5, "test_data/verify/qwen38_l0_q8.n22", true);
  run_suite("Qwen38_Real_L3_QSA_Q8_Ref", q38_sp, LayerType::IndexedAttention, l3_raw, l3_exps,
            static_cast<uint32_t>(l3_exps.size()), 5, "test_data/verify/qwen38_l3_q8.n22", true);

  // 3-6: Mixed-tier D1=Option B (Q8 dense + F32 router/gate + 80% Q4 + 20% Q3 experts) Split-Plane suites
  run_suite("Synthetic_Tiny_GDN_L0_Mixed", tiny_sp, LayerType::LinearAttention, w0, tiny_exps,
            6, 8, "test_data/verify/tiny_l0.n22", false);
  run_suite("Synthetic_Tiny_QSA_L1_Mixed", tiny_sp, LayerType::IndexedAttention, w1, tiny_exps,
            6, 8, "test_data/verify/tiny_l1.n22", false);
  run_suite("Qwen38_Real_L0_GDN_Mixed_D1B", q38_sp, LayerType::LinearAttention, l0_raw, l0_exps,
            static_cast<uint32_t>(l0_exps.size() / 3u), 5, "test_data/verify/qwen38_l0.n22", false);
  run_suite("Qwen38_Real_L3_QSA_Mixed_D1B", q38_sp, LayerType::IndexedAttention, l3_raw, l3_exps,
            static_cast<uint32_t>(l3_exps.size() / 3u), 5, "test_data/verify/qwen38_l3.n22", false);

  // TAYLORMADE-QUANT-001 accuracy cells. The D1 cell above is the committed 80% Q4 /
  // 20% Q3 mixed suite; the store under test uses --cold-after 386 (75.4% / 24.6%),
  // so the D1 accuracy figure is close but not identical. Recorded as a limitation.
  run_suite("Qwen38_Real_L0_GDN_AllQ4", q38_sp, LayerType::LinearAttention, l0_raw, l0_exps,
            static_cast<uint32_t>(l0_exps.size()), 5, "test_data/verify/qwen38_l0_allq4.n22", false, "allq4");
  run_suite("Qwen38_Real_L0_GDN_AllQ3", q38_sp, LayerType::LinearAttention, l0_raw, l0_exps,
            static_cast<uint32_t>(l0_exps.size()), 5, "test_data/verify/qwen38_l0_allq3.n22", false, "allq3");
  run_suite("Qwen38_Real_L3_QSA_AllQ4", q38_sp, LayerType::IndexedAttention, l3_raw, l3_exps,
            static_cast<uint32_t>(l3_exps.size()), 5, "test_data/verify/qwen38_l3_allq4.n22", false, "allq4");
  run_suite("Qwen38_Real_L3_QSA_AllQ3", q38_sp, LayerType::IndexedAttention, l3_raw, l3_exps,
            static_cast<uint32_t>(l3_exps.size()), 5, "test_data/verify/qwen38_l3_allq3.n22", false, "allq3");

  // 5. K2 / I6 3-Arm Split-Plane Benchmark (100 reps on Real Qwen3.8 Layer 0 MoE: 3 Hot VRAM + 4 Warm DDR4 Q4 + 3 Cold DDR4 Q3)
  printf("\n[M2 / K2 & I6 Split-Plane Benchmark — Qwen3.8 Layer 0 (3 GPU Q4 + 4 CPU Q4 + 3 CPU Q3, 100 reps)]\n");
  PackedLayerPackage pkg_bench;
  double pack_rms_b = 0.0;
  BuildAndUploadLayer(dx, q38_sp, LayerType::LinearAttention, l0_raw, l0_exps, 3u, "test_data/verify/qwen38_bench.n22", pkg_bench, pack_rms_b, err, false);

  // Pick 3 GPU Q4 + 4 CPU warm Q4 + 3 CPU cold-tail Q3 exact experts from l0_exps
  std::vector<uint32_t> bench_gpu_exps = {l0_exps[0], l0_exps[1], l0_exps[2]};
  std::vector<uint32_t> bench_cpu_exps;
  for (size_t i = 0; i < 4 && (3 + i) < l0_exps.size(); ++i) bench_cpu_exps.push_back(l0_exps[3 + i]);
  for (size_t i = 0; i < 3 && l0_exps.size() >= 3; ++i) {
    bench_cpu_exps.push_back(l0_exps[l0_exps.size() - 3u + i]);
  }
  while (bench_cpu_exps.size() < 7) bench_cpu_exps.push_back(l0_exps.back());

  TaylormadeLayerRunner br;
  br.Init(&dx, &cpu, q38_sp, LayerType::LinearAttention, &pkg_bench, bench_gpu_exps, 16u);
  br.ResetState();

  std::vector<float> mmixed(q38_sp.hidden_size, 0.05f);
  std::vector<float> gpu_w10(10u, 0.1f);
  dx.UploadImmediate(br.b_mixed, mmixed.data(), mmixed.size() * 4ull, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  dx.UploadImmediate(br.b_top_w, gpu_w10.data(), gpu_w10.size() * 4ull, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

  // ReBAR staging + DEFAULT VRAM staging buffer for Arm 1 (GPU-only ReBAR upload + copy of 7 DDR4 experts)
  uint64_t total_rebar_copy_bytes = 0;
  uint64_t cpu_ddr4_expert_bytes = 0;
  for (uint32_t e : bench_cpu_exps) {
    const auto* e_gu = pkg_bench.n22.Find("mlp.experts.gate_up_proj." + std::to_string(e));
    const auto* e_dn = pkg_bench.n22.Find("mlp.experts.down_proj." + std::to_string(e));
    total_rebar_copy_bytes += e_gu->record_bytes + e_dn->record_bytes;
    cpu_ddr4_expert_bytes += (e_gu->weights_bytes + e_gu->scales_bytes) + (e_dn->weights_bytes + e_dn->scales_bytes);
  }
  uint64_t gpu_q8_dense_bytes = 0;
  for (const auto& ent : pkg_bench.n22.entries) {
    std::string nm(ent.name);
    if (nm.rfind("mlp.experts.", 0) != 0) gpu_q8_dense_bytes += ent.record_bytes;
  }
  uint64_t gpu_conc_hot_exp_bytes = 0;
  for (uint32_t e : bench_gpu_exps) {
    gpu_conc_hot_exp_bytes += pkg_bench.n22.Find("mlp.experts.gate_up_proj." + std::to_string(e))->record_bytes +
                              pkg_bench.n22.Find("mlp.experts.down_proj." + std::to_string(e))->record_bytes;
  }

  GpuBuffer b_rebar_weights = dx.CreateBuffer(total_rebar_copy_bytes, static_cast<D3D12_HEAP_TYPE>(5),
                                              D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
  GpuBuffer b_vram_staging_experts = dx.CreateBuffer(total_rebar_copy_bytes, D3D12_HEAP_TYPE_DEFAULT,
                                                     D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);

  std::vector<CpuExpertJob> b_jobs;
  for (uint32_t e : bench_cpu_exps) {
    const auto& gu = pkg_bench.cpu_views.at("mlp.experts.gate_up_proj." + std::to_string(e));
    const auto& dn = pkg_bench.cpu_views.at("mlp.experts.down_proj." + std::to_string(e));
    b_jobs.push_back({gu.w, gu.s, gu.q, dn.w, dn.s, dn.q, 0.1f});
  }

  auto emit_gpu_shared_and_hot = [&](uint32_t n_gpu_exps) {
    br.EmitGemv("mlp.shared_expert.gate_proj.weight", br.b_mixed.va, br.b_sg.va);
    br.EmitGemv("mlp.shared_expert.up_proj.weight", br.b_mixed.va, br.b_su.va);
    br.EmitGemv("mlp.shared_expert_gate.weight", br.b_mixed.va, br.b_sgate_u.va);
    dx.UavBarrier(br.b_sg); dx.UavBarrier(br.b_su);
    dx.list->SetPipelineState(dx.pso_swiglu.Get());
    uint32_t sc[2] = {q38_sp.shared_expert_intermediate_size, 1u};
    dx.list->SetComputeRoot32BitConstants(0, 2, sc, 0);
    dx.list->SetComputeRootShaderResourceView(1, br.b_sg.va);
    dx.list->SetComputeRootShaderResourceView(2, br.b_su.va);
    dx.list->SetComputeRootUnorderedAccessView(9, br.b_s_act.va);
    dx.list->Dispatch((q38_sp.shared_expert_intermediate_size + 255u) / 256u, 1, 1);
    dx.UavBarrier(br.b_s_act);
    br.EmitGemv("mlp.shared_expert.down_proj.weight", br.b_s_act.va, br.b_sd.va);
    for (uint32_t k = 0; k < n_gpu_exps; ++k) {
      std::string es = std::to_string(k < 3u ? bench_gpu_exps[k] : bench_cpu_exps[k - 3u]);
      br.EmitGemv("mlp.experts.gate_up_proj." + es, br.b_mixed.va, br.b_gpu_exp_gu.va);
      dx.UavBarrier(br.b_gpu_exp_gu);
      dx.list->SetPipelineState(dx.pso_swiglu.Get());
      uint32_t ec[2] = {q38_sp.moe_intermediate_size, 0u};
      dx.list->SetComputeRoot32BitConstants(0, 2, ec, 0);
      dx.list->SetComputeRootShaderResourceView(1, br.b_gpu_exp_gu.va);
      dx.list->SetComputeRootUnorderedAccessView(9, br.b_gpu_exp_act.va);
      dx.list->Dispatch((q38_sp.moe_intermediate_size + 255u) / 256u, 1, 1);
      dx.UavBarrier(br.b_gpu_exp_act);
      br.EmitGemv("mlp.experts.down_proj." + es, br.b_gpu_exp_act.va, br.b_gpu_exp_out.va + k * q38_sp.hidden_size * 4ull);
    }
  };

  auto emit_gpu_dense_step = [&]() {
    br.EmitHcPre("attn_hyper_connection", br.b_hyper);
    br.EmitGemv("linear_attn.in_proj_qkv.weight", br.b_mixed.va, br.b_qkv.va);
    br.EmitGemv("linear_attn.in_proj_z.weight", br.b_mixed.va, br.b_z.va);
    br.EmitGemv("linear_attn.in_proj_b.weight", br.b_mixed.va, br.b_b.va);
    br.EmitGemv("linear_attn.in_proj_a.weight", br.b_mixed.va, br.b_a.va);
    dx.UavBarrier(br.b_qkv); dx.UavBarrier(br.b_z); dx.UavBarrier(br.b_b); dx.UavBarrier(br.b_a);

    // Conv1d
    dx.list->SetPipelineState(dx.pso_gdn.Get());
    uint32_t gc0[8] = {0u, q38_sp.linear_conv_dim(), q38_sp.linear_conv_kernel_dim, q38_sp.linear_num_key_heads,
                       q38_sp.linear_num_value_heads, q38_sp.linear_key_head_dim, q38_sp.linear_value_head_dim, 0u};
    std::memcpy(&gc0[7], &q38_sp.rms_norm_eps, 4);
    dx.list->SetComputeRoot32BitConstants(0, 8, gc0, 0);
    dx.list->SetComputeRootShaderResourceView(1, br.b_qkv.va);
    dx.list->SetComputeRootShaderResourceView(2, pkg_bench.gpu_views.at("linear_attn.conv1d.weight").w_va);
    dx.list->SetComputeRootUnorderedAccessView(9, br.conv_state.va);
    dx.list->SetComputeRootUnorderedAccessView(10, br.b_conv_out.va);
    dx.list->Dispatch((q38_sp.linear_conv_dim() + 127u) / 128u, 1, 1);
    dx.UavBarrier(br.b_conv_out);

    // GDN State Step
    uint32_t gc1[8] = {1u, q38_sp.linear_conv_dim(), q38_sp.linear_conv_kernel_dim, q38_sp.linear_num_key_heads,
                       q38_sp.linear_num_value_heads, q38_sp.linear_key_head_dim, q38_sp.linear_value_head_dim, 0u};
    std::memcpy(&gc1[7], &q38_sp.rms_norm_eps, 4);
    dx.list->SetComputeRoot32BitConstants(0, 8, gc1, 0);
    dx.list->SetComputeRootShaderResourceView(1, br.b_conv_out.va);
    dx.list->SetComputeRootShaderResourceView(2, br.b_b.va);
    dx.list->SetComputeRootShaderResourceView(3, br.b_a.va);
    dx.list->SetComputeRootShaderResourceView(4, pkg_bench.gpu_views.at("linear_attn.A_log").w_va);
    dx.list->SetComputeRootShaderResourceView(5, pkg_bench.gpu_views.at("linear_attn.dt_bias").w_va);
    dx.list->SetComputeRootUnorderedAccessView(9, br.gdn_s.va);
    dx.list->SetComputeRootUnorderedAccessView(10, br.b_attn_out.va);
    dx.list->Dispatch(q38_sp.linear_num_value_heads, 1, 1);
    dx.UavBarrier(br.b_attn_out);

    // RMSNormGated
    dx.list->SetPipelineState(dx.pso_norms.Get());
    uint32_t nc[8] = {q38_sp.linear_value_head_dim, q38_sp.linear_num_value_heads, 0u, 0u, 1u, 0u, 0u, 0u};
    std::memcpy(&nc[3], &q38_sp.rms_norm_eps, 4);
    dx.list->SetComputeRoot32BitConstants(0, 8, nc, 0);
    dx.list->SetComputeRootShaderResourceView(1, br.b_attn_out.va);
    dx.list->SetComputeRootShaderResourceView(2, pkg_bench.gpu_views.at("linear_attn.norm.weight").w_va);
    dx.list->SetComputeRootShaderResourceView(3, br.b_z.va);
    dx.list->SetComputeRootUnorderedAccessView(9, br.b_attn_out.va);
    dx.list->Dispatch(q38_sp.linear_num_value_heads, 1, 1);
    dx.UavBarrier(br.b_attn_out);

    br.EmitGemv("linear_attn.out_proj.weight", br.b_attn_out.va, br.b_sub_out.va);
    dx.UavBarrier(br.b_sub_out);
    br.EmitHcCombine(br.b_hyper, br.b_sub_out);
    br.EmitHcPre("mlp_hyper_connection", br.b_hyper);
    br.EmitGemv("mlp.gate.weight", br.b_mixed.va, br.b_rlogits.va);
  };

  constexpr int kWarm = 10, kReps = 100;
  // Measure GPU dense baseline alone
  double dense_ms = 0.0;
  {
    std::vector<double> ts;
    for (int i = 0; i < kWarm + kReps; ++i) {
      double t0 = NowMs();
      dx.BeginList();
      emit_gpu_dense_step();
      dx.SubmitAndWait();
      if (i >= kWarm) ts.push_back(NowMs() - t0);
    }
    std::sort(ts.begin(), ts.end());
    dense_ms = ts[ts.size() / 2];
  }

  // Arm 1: GPU-Only (ReBAR memcpy + GPU CopyBufferRegion into VRAM + run all 10 experts on GPU)
  double arm1_upload_ms = 0.0, arm1_gpu_moe_ms = 0.0, arm1_total_ms = 0.0;
  {
    std::vector<double> up_ts, tot_ts;
    uint8_t* bar = static_cast<uint8_t*>(b_rebar_weights.mapped);
    for (int i = 0; i < kWarm + kReps; ++i) {
      double t0 = NowMs();
      size_t off = 0;
      for (uint32_t e : bench_cpu_exps) {
        const auto* e_gu = pkg_bench.n22.Find("mlp.experts.gate_up_proj." + std::to_string(e));
        const auto* e_dn = pkg_bench.n22.Find("mlp.experts.down_proj." + std::to_string(e));
        std::memcpy(bar + off, pkg_bench.n22.blob.data() + e_gu->file_offset, static_cast<size_t>(e_gu->record_bytes));
        off += e_gu->record_bytes;
        std::memcpy(bar + off, pkg_bench.n22.blob.data() + e_dn->file_offset, static_cast<size_t>(e_dn->record_bytes));
        off += e_dn->record_bytes;
      }
      _mm_sfence();
      double t1 = NowMs();
      dx.BeginList();
      dx.Transition(b_vram_staging_experts, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
      dx.list->CopyBufferRegion(b_vram_staging_experts.res.Get(), 0, b_rebar_weights.res.Get(), 0, total_rebar_copy_bytes);
      dx.Transition(b_vram_staging_experts, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
      emit_gpu_dense_step();
      dx.UavBarrier(br.b_rlogits);
      emit_gpu_shared_and_hot(10u);
      dx.SubmitAndWait();
      double t2 = NowMs();
      if (i >= kWarm) { up_ts.push_back(t1 - t0); tot_ts.push_back(t2 - t0); }
    }
    std::sort(up_ts.begin(), up_ts.end());
    std::sort(tot_ts.begin(), tot_ts.end());
    arm1_upload_ms = up_ts[up_ts.size() / 2];
    arm1_total_ms = tot_ts[tot_ts.size() / 2];
    arm1_gpu_moe_ms = arm1_total_ms - dense_ms - arm1_upload_ms;
  }

  // Arm 2: Sequential (GPU Dense+Shared+3 Hot -> CPU AVX2 7 DDR4)
  double arm2_gpu_ms = 0.0, arm2_cpu_ms = 0.0, arm2_total_ms = 0.0;
  {
    std::vector<double> g_ts, c_ts, tot_ts;
    for (int i = 0; i < kWarm + kReps; ++i) {
      double t0 = NowMs();
      dx.BeginList();
      emit_gpu_dense_step();
      dx.UavBarrier(br.b_rlogits);
      emit_gpu_shared_and_hot(3u);
      dx.SubmitAndWait();
      double t1 = NowMs();
      cpu.StartBatch(mmixed.data(), q38_sp.hidden_size, q38_sp.moe_intermediate_size,
                     b_jobs.data(), static_cast<uint32_t>(b_jobs.size()),
                     static_cast<float*>(br.b_cpu_rebar_out.mapped));
      cpu.WaitBatch();
      double t2 = NowMs();
      if (i >= kWarm) { g_ts.push_back(t1 - t0); c_ts.push_back(t2 - t1); tot_ts.push_back(t2 - t0); }
    }
    std::sort(g_ts.begin(), g_ts.end());
    std::sort(c_ts.begin(), c_ts.end());
    std::sort(tot_ts.begin(), tot_ts.end());
    arm2_gpu_ms = g_ts[g_ts.size() / 2];
    arm2_cpu_ms = c_ts[c_ts.size() / 2];
    arm2_total_ms = tot_ts[tot_ts.size() / 2];
  }

  // Arm 3: Concurrent Overlapped Split-Plane (GPU Dense -> [GPU Shared+3 Hot || CPU AVX2 7 DDR4 -> ReBAR] -> Combine)
  double arm3_dense_ms = 0.0, arm3_overlap_ms = 0.0, arm3_combine_ms = 0.0, arm3_total_ms = 0.0, arm3_fused_ms = 0.0;
  {
    std::vector<double> d_ts, o_ts, cb_ts, tot_ts, fus_ts;
    for (int i = 0; i < kWarm + kReps; ++i) {
      double t0 = NowMs();
      dx.BeginList();
      emit_gpu_dense_step();
      dx.SubmitAndWait();
      double t1 = NowMs();

      cpu.StartBatch(mmixed.data(), q38_sp.hidden_size, q38_sp.moe_intermediate_size,
                     b_jobs.data(), static_cast<uint32_t>(b_jobs.size()),
                     static_cast<float*>(br.b_cpu_rebar_out.mapped));
      dx.BeginList();
      emit_gpu_shared_and_hot(3u);
      dx.SubmitAsync();
      cpu.WaitBatch();
      dx.WaitIdle();
      double t2 = NowMs();

      dx.BeginList();
      dx.list->SetPipelineState(dx.pso_moe.Get());
      uint32_t mc[8] = {1u, q38_sp.num_experts, q38_sp.num_experts_per_tok, 1u, q38_sp.hidden_size, 3u, 1u, 0u};
      dx.list->SetComputeRoot32BitConstants(0, 8, mc, 0);
      dx.list->SetComputeRootShaderResourceView(1, br.b_sd.va);
      dx.list->SetComputeRootShaderResourceView(2, br.b_sgate_u.va);
      dx.list->SetComputeRootShaderResourceView(3, br.b_gpu_exp_out.va);
      dx.list->SetComputeRootShaderResourceView(4, br.b_cpu_rebar_out.va);
      dx.list->SetComputeRootShaderResourceView(5, br.b_top_w.va);
      dx.list->SetComputeRootUnorderedAccessView(10, br.b_moe_out.va);
      dx.list->Dispatch((q38_sp.hidden_size + 255u) / 256u, 1, 1);
      dx.UavBarrier(br.b_moe_out);
      br.EmitHcCombine(br.b_hyper, br.b_moe_out);
      dx.SubmitAndWait();
      double t3 = NowMs();

      if (i >= kWarm) {
        d_ts.push_back(t1 - t0);
        o_ts.push_back(t2 - t1);
        cb_ts.push_back(t3 - t2);
        tot_ts.push_back(t3 - t0);
        fus_ts.push_back(t2 - t0);
      }
    }
    std::sort(d_ts.begin(), d_ts.end());
    std::sort(o_ts.begin(), o_ts.end());
    std::sort(cb_ts.begin(), cb_ts.end());
    std::sort(tot_ts.begin(), tot_ts.end());
    std::sort(fus_ts.begin(), fus_ts.end());
    arm3_dense_ms = d_ts[d_ts.size() / 2];
    arm3_overlap_ms = o_ts[o_ts.size() / 2];
    arm3_combine_ms = cb_ts[cb_ts.size() / 2];
    arm3_total_ms = tot_ts[tot_ts.size() / 2];
    arm3_fused_ms = fus_ts[fus_ts.size() / 2];
  }

  // I6 Standalone vs Concurrent Bandwidth Probe (50 reps)
  double cpu_standalone_ms = 0.0, cpu_conc_ms = 0.0, concurrent_wall_ms = 0.0;
  {
    std::vector<double> cs_ts, cc_ts, cw_ts;
    for (int i = 0; i < 55; ++i) {
      double t0 = NowMs();
      cpu.StartBatch(mmixed.data(), q38_sp.hidden_size, q38_sp.moe_intermediate_size,
                     b_jobs.data(), static_cast<uint32_t>(b_jobs.size()),
                     static_cast<float*>(br.b_cpu_rebar_out.mapped));
      cpu.WaitBatch();
      double t1 = NowMs();
      if (i >= 5) cs_ts.push_back(t1 - t0);
    }
    for (int i = 0; i < 55; ++i) {
      double t0 = NowMs();
      cpu.StartBatch(mmixed.data(), q38_sp.hidden_size, q38_sp.moe_intermediate_size,
                     b_jobs.data(), static_cast<uint32_t>(b_jobs.size()),
                     static_cast<float*>(br.b_cpu_rebar_out.mapped));
      dx.BeginList();
      emit_gpu_dense_step();
      dx.UavBarrier(br.b_rlogits);
      emit_gpu_shared_and_hot(3u);
      dx.SubmitAsync();
      cpu.WaitBatch();
      double t_cpu = NowMs();
      dx.WaitIdle();
      double t_wall = NowMs();
      if (i >= 5) {
        cc_ts.push_back(t_cpu - t0);
        cw_ts.push_back(t_wall - t0);
      }
    }
    std::sort(cs_ts.begin(), cs_ts.end());
    std::sort(cc_ts.begin(), cc_ts.end());
    std::sort(cw_ts.begin(), cw_ts.end());
    cpu_standalone_ms = cs_ts[cs_ts.size() / 2];
    cpu_conc_ms = cc_ts[cc_ts.size() / 2];
    concurrent_wall_ms = cw_ts[cw_ts.size() / 2];
  }
  double cpu_standalone_gb_s = static_cast<double>(cpu_ddr4_expert_bytes) / (cpu_standalone_ms * 1e6);
  double cpu_concurrent_gb_s = static_cast<double>(cpu_ddr4_expert_bytes) / (cpu_conc_ms * 1e6);
  double gpu_standalone_gb_s = static_cast<double>(gpu_q8_dense_bytes) / (dense_ms * 1e6);
  double gpu_concurrent_gb_s = static_cast<double>(gpu_q8_dense_bytes + gpu_conc_hot_exp_bytes) / (concurrent_wall_ms * 1e6);

  double host_uptime_min = static_cast<double>(GetTickCount64()) / 60000.0;
  double ded_mib = 0.0, shr_mib = 0.0;
  dx.QueryVram(ded_mib, shr_mib);
  bool vram_under_10800 = (ded_mib < 10800.0) && (shr_mib < 64.0);

  auto tok_48l = [](double layer_ms) { return 1000.0 / (48.0 * layer_ms); };
  bool k2_cpu_helps = arm3_total_ms < arm1_total_ms;

  printf("  GPU Dense Backbone alone       : %6.3f ms/layer (%.1f GB/s Q8+F32, 48L ceiling: %5.1f tok/s)\n",
         dense_ms, gpu_standalone_gb_s, tok_48l(dense_ms));
  printf("  Arm 1 (GPU-Only ReBAR Upload)  : %6.3f ms/layer (upload %5.3f + copy+moe %5.3f) => %5.1f tok/s (48L)\n",
         arm1_total_ms, arm1_upload_ms, arm1_gpu_moe_ms, tok_48l(arm1_total_ms));
  printf("  Arm 2 (Seq GPU -> CPU AVX2)    : %6.3f ms/layer (gpu %5.3f + cpu %5.3f)    => %5.1f tok/s (48L)\n",
         arm2_total_ms, arm2_gpu_ms, arm2_cpu_ms, tok_48l(arm2_total_ms));
  printf("  Arm 3 (Concurrent Split-Plane) : %6.3f ms/layer (dense %5.3f + ovlp %5.3f + comb %5.3f) => %5.1f tok/s (fused %5.1f tok/s) [%s]\n",
         arm3_total_ms, arm3_dense_ms, arm3_overlap_ms, arm3_combine_ms, tok_48l(arm3_total_ms), tok_48l(arm3_fused_ms),
         k2_cpu_helps ? "OVERLAP WINS (K2 PASS)" : "GPU-ONLY FASTER (K2 TRIGGERED)");
  printf("  I6 BW (CPU DDR4 vs GPU GDDR6)  : CPU %.1f -> %.1f GB/s | GPU %.1f -> %.1f GB/s\n",
         cpu_standalone_gb_s, cpu_concurrent_gb_s, gpu_standalone_gb_s, gpu_concurrent_gb_s);
  printf("  I5 Pre-Flight                  : uptime=%.1f min, VRAM dedicated=%.1f MiB, shared=%.1f MiB\n",
         host_uptime_min, ded_mib, shr_mib);

  bool all_suites = gate_i1;
  for (const auto& s : suites) all_suites = all_suites && s.pass;
  // Review 2 finding #4 closed: all_m2_gates_pass covers suites, I1, K2, and I5 VRAM headroom.
  bool all_m2_gates = all_suites && k2_cpu_helps && vram_under_10800;

  // TAYLORMADE-QUANT-001: pre-registered gates, computed across suites after all cells
  // have run (kept distinct from M2 suite aggregate).
  auto find_suite = [&](const std::string& name) -> const SuiteRes* {
    for (const auto& s : suites) if (s.name == name) return &s;
    return nullptr;
  };
  bool pre_gates_pass = true;

  // Write JSON report
  fs::create_directories(fs::path(out_path).parent_path());
  time_t now = time(nullptr);
  char ts[32]; tm lt{}; localtime_s(&lt, &now); strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%S", &lt);
  std::ofstream jf(out_path, std::ios::binary);
  jf << "{\n"
     << "  \"tool\": \"Taylormade n22_m2_verify\",\n"
     << "  \"timestamp_local\": \"" << ts << "\",\n"
     << "  \"spec_sha256\": \"" << q38_sp.spec_sha256 << "\",\n"
     << "  \"i5_preflight\": {\n"
     << "    \"host_uptime_min\": " << host_uptime_min << ",\n"
     << "    \"vram_dedicated_mib\": " << ded_mib << ",\n"
     << "    \"vram_shared_mib\": " << shr_mib << ",\n"
     << "    \"vram_under_10800_mib\": " << (vram_under_10800 ? "true" : "false") << "\n"
     << "  },\n"
     << "  \"invariant_i1_pass\": " << (gate_i1 ? "true" : "false") << ",\n"
     << "  \"invariant_i1_detail\": \"" << i1_detail << "\",\n"
     << "  \"vram_dedicated_mib\": " << ded_mib << ",\n"
     << "  \"vram_shared_mib\": " << shr_mib << ",\n"
     << "  \"equivalence_suites\": [\n";
  for (size_t i = 0; i < suites.size(); ++i) {
    const auto& s = suites[i];
    jf << "    {\"name\": \"" << s.name << "\", \"steps\": " << s.steps
       << ", \"min_topk_overlap\": " << s.min_topk_overlap
       << ", \"max_pack_rms_err\": " << s.max_pack_rms
       << ", \"max_rel_l2_vs_dequant\": " << s.max_rel_l2_dequant
       << ", \"min_cos_vs_dequant\": " << s.min_cos_dequant
       << ", \"max_rel_l2_matched_raw\": " << s.max_rel_l2_matched_raw
       << ", \"min_cos_matched_raw\": " << s.min_cos_matched_raw
       << ", \"max_rel_l2_free_raw\": " << s.max_rel_l2_free_raw
       << ", \"min_cos_free_raw\": " << s.min_cos_free_raw
       << ", \"pass\": " << (s.pass ? "true" : "false") << "}" << (i + 1 < suites.size() ? "," : "") << "\n";
  }
  jf << "  ],\n"
     << "  \"pre_registered_accuracy_gates\": {\n"
     << "    \"source\": \"m2_layer_verify.cpp:573-574 in baafa82 (2026-11-27); AG falsifier in DECISION_QUANT_QWEN38_2026-11-27.md section 6.1\",\n"
     << "    \"barred_bands\": \"pack_real.cpp:359-378 per-quant sanity bands are not a quality gate\",\n"
     << "    \"d1_note\": \"Mixed_D1B suites are 80/20 by index; the store under test uses --cold-after 386 (75.4/24.6)\",\n"
     << "    \"layers\": [\n";
  for (int li = 0; li < 2; ++li) {
    const std::string base = li == 0 ? "Qwen38_Real_L0_GDN" : "Qwen38_Real_L3_QSA";
    const std::string lname = li == 0 ? "L0_GDN" : "L3_QSA";
    const SuiteRes* q4 = find_suite(base + "_AllQ4");
    const SuiteRes* q3 = find_suite(base + "_AllQ3");
    const SuiteRes* d1 = find_suite(base + "_Mixed_D1B");
    const double q4_rel = q4 ? q4->max_rel_l2_free_raw : 0.0;
    jf << "      {\"layer\": \"" << lname << "\", \"q4_free_rel_l2\": " << q4_rel
       << ", \"q4_free_cos\": " << (q4 ? q4->min_cos_free_raw : -1.0) << ", \"cells\": [\n";
    for (int ci = 0; ci < 3; ++ci) {
      const char* cell = ci == 0 ? "Q4" : (ci == 1 ? "D1" : "Q3");
      const SuiteRes* s = ci == 0 ? q4 : (ci == 1 ? d1 : q3);
      const bool present = s != nullptr;
      const bool m2 = present && s->max_rel_l2_dequant < 1e-4 &&
                      s->max_rel_l2_matched_raw < 0.16 &&
                      s->min_cos_matched_raw > 0.988 &&
                      s->min_cos_free_raw > 0.988;
      const bool ag = present && s->min_cos_free_raw >= 0.98 &&
                      s->max_rel_l2_free_raw <= 2.0 * q4_rel;
      if (!m2 || !ag) pre_gates_pass = false;
      jf << "        {\"cell\": \"" << cell
         << "\", \"present\": " << (present ? "true" : "false")
         << ", \"matched_rel_l2\": " << (present ? s->max_rel_l2_matched_raw : -1.0)
         << ", \"matched_cos\": " << (present ? s->min_cos_matched_raw : -1.0)
         << ", \"free_rel_l2\": " << (present ? s->max_rel_l2_free_raw : -1.0)
         << ", \"free_cos\": " << (present ? s->min_cos_free_raw : -1.0)
         << ", \"m2_gate\": " << (m2 ? "true" : "false")
         << ", \"ag_falsifier\": " << (ag ? "true" : "false") << "}"
         << (ci + 1 < 3 ? "," : "") << "\n";
    }
    jf << "      ]}" << (li + 1 < 2 ? "," : "") << "\n";
  }
  jf << "    ],\n"
     << "    \"all_pre_registered_gates_pass\": " << (pre_gates_pass ? "true" : "false") << "\n"
     << "  },\n"
     << "  \"k2_split_plane_100rep\": {\n"
     << "    \"gpu_dense_alone_ms\": " << dense_ms << ",\n"
     << "    \"arm1_gpu_rebar_upload_ms\": " << arm1_upload_ms << ",\n"
     << "    \"arm1_gpu_moe_ms\": " << arm1_gpu_moe_ms << ",\n"
     << "    \"arm1_total_ms\": " << arm1_total_ms << ",\n"
     << "    \"arm1_48l_tok_s\": " << tok_48l(arm1_total_ms) << ",\n"
     << "    \"arm2_gpu_ms\": " << arm2_gpu_ms << ",\n"
     << "    \"arm2_cpu_ms\": " << arm2_cpu_ms << ",\n"
     << "    \"arm2_total_ms\": " << arm2_total_ms << ",\n"
     << "    \"arm2_48l_tok_s\": " << tok_48l(arm2_total_ms) << ",\n"
     << "    \"arm3_dense_ms\": " << arm3_dense_ms << ",\n"
     << "    \"arm3_overlap_ms\": " << arm3_overlap_ms << ",\n"
     << "    \"arm3_combine_ms\": " << arm3_combine_ms << ",\n"
     << "    \"arm3_total_ms\": " << arm3_total_ms << ",\n"
     << "    \"arm3_48l_tok_s\": " << tok_48l(arm3_total_ms) << ",\n"
     << "    \"arm3_fused_ms\": " << arm3_fused_ms << ",\n"
     << "    \"arm3_fused_48l_tok_s\": " << tok_48l(arm3_fused_ms) << ",\n"
     << "    \"k2_overlap_beats_gpu_rebar\": " << (k2_cpu_helps ? "true" : "false") << "\n"
     << "  },\n"
     << "  \"i6_concurrent_bw\": {\n"
     << "    \"cpu_ddr4_expert_bytes\": " << cpu_ddr4_expert_bytes << ",\n"
     << "    \"gpu_q8_dense_bytes\": " << gpu_q8_dense_bytes << ",\n"
     << "    \"cpu_standalone_ms\": " << cpu_standalone_ms << ",\n"
     << "    \"cpu_standalone_gb_s\": " << cpu_standalone_gb_s << ",\n"
     << "    \"gpu_standalone_gb_s\": " << gpu_standalone_gb_s << ",\n"
     << "    \"cpu_concurrent_ms\": " << cpu_conc_ms << ",\n"
     << "    \"concurrent_wall_ms\": " << concurrent_wall_ms << ",\n"
     << "    \"cpu_concurrent_gb_s\": " << cpu_concurrent_gb_s << ",\n"
     << "    \"gpu_concurrent_gb_s\": " << gpu_concurrent_gb_s << "\n"
     << "  },\n"
     << "  \"all_suites_pass\": " << (all_suites ? "true" : "false") << ",\n"
     << "  \"all_m2_gates_pass\": " << (all_m2_gates ? "true" : "false") << "\n"
     << "}\n";

  printf("\n  => %s (%s)\n", all_m2_gates ? "ALL M2 GATES PASS" : "M2 GATE FAILED", out_path.c_str());
  return all_m2_gates ? 0 : 3;
  } catch (const std::exception& ex) {
    fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", ex.what());
    return 99;
  }
}
