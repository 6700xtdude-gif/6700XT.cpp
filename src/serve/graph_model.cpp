#include "serve/graph_model.h"

#include "pack/n22_stream.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace tmade {
namespace {

namespace fs = std::filesystem;

// Stage-level GPU timing is opt-in (same switch as layer_runtime).
bool StageProfileOn() {
  static const bool on = std::getenv("TM_PROFILE_STAGES") != nullptr;
  return on;
}

#if defined(__AVX2__)
// Horizontal sum of 8 floats (SSE3/SSE4.1 free helpers only).
inline float Hsum256(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_add_ps(lo, hi);
  __m128 t = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
  t = _mm_add_ss(t, _mm_shuffle_ps(t, t, 1));
  return _mm_cvtss_f32(t);
}

// dot(a, b, n) with AVX2 FMA, tail handled scalar.
inline float DotAvx2(const float* a, const float* b, uint32_t n) {
  __m256 acc = _mm256_setzero_ps();
  uint32_t i = 0;
  for (; i + 8 <= n; i += 8) {
    acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
  }
  float s = Hsum256(acc);
  for (; i < n; ++i) s += a[i] * b[i];
  return s;
}
#endif

double NowMs() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

bool DequantizeN22Record(const N22LoadedFile& f, const std::string& name, std::vector<float>& out,
                         std::string& err) {
  const N22RecordEntry* e = f.Find(name);
  if (!e) {
    err = "missing record in .n22: " + name;
    return false;
  }
  const QuantType q = static_cast<QuantType>(e->quant_type);
  if (q == QuantType::I64) {
    err = "cannot dequantize I64 record to float: " + name;
    return false;
  }
  QuantizedTensor qt;
  qt.name = name;
  qt.rows = e->rows;
  qt.cols = e->cols;
  qt.quant_type = q;
  qt.weights_bytes = e->weights_bytes;
  qt.scales_offset = e->scales_offset;
  qt.scales_bytes = e->scales_bytes;
  qt.total_record_bytes = e->record_bytes;
  qt.payload.resize(static_cast<size_t>(e->record_bytes));
  std::memcpy(qt.payload.data(), f.blob.data() + e->file_offset,
              static_cast<size_t>(e->record_bytes));
  out = DequantizeMatrix(qt);
  return true;
}

bool ReadI64N22Record(const N22LoadedFile& f, const std::string& name, std::vector<uint64_t>& out,
                      std::string& err) {
  const N22RecordEntry* e = f.Find(name);
  if (!e) {
    err = "missing I64 record in .n22: " + name;
    return false;
  }
  if (static_cast<QuantType>(e->quant_type) != QuantType::I64) {
    err = "expected I64 record for " + name;
    return false;
  }
  const size_t n = static_cast<size_t>(e->rows) * static_cast<size_t>(e->cols);
  out.resize(n);
  if (n > 0) {
    std::memcpy(out.data(), f.blob.data() + e->file_offset, n * sizeof(uint64_t));
  }
  return true;
}

// RMSNorm: x * rsqrt(mean(x^2) + eps) * (1 + w). Matches m2_norms / Logits mixer.
void RmsNorm(const float* x, size_t n, const float* w, float eps, float* out) {
  float ss = 0.0f;
  for (size_t i = 0; i < n; ++i) ss += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
  for (size_t i = 0; i < n; ++i) out[i] = x[i] * inv * (1.0f + w[i]);
}

std::string FindExistingFile(const std::string& dir_a, const std::string& dir_b,
                             const std::vector<std::string>& names) {
  for (const auto& dir : {dir_a, dir_b}) {
    if (dir.empty()) continue;
    for (const auto& nm : names) {
      const fs::path p = fs::path(dir) / nm;
      if (fs::exists(p)) return p.string();
    }
  }
  return {};
}

LayerWeightsRaw MakeSyntheticLayerWeights(const ModelSpec& sp, uint32_t layer_idx, uint32_t seed) {
  LayerWeightsRaw out;
  std::mt19937 rng(seed + layer_idx * 101u);
  auto add = [&](const std::string& name, uint32_t r, uint32_t c, float scale) {
    TensorData td;
    td.name = name;
    td.rows = r;
    td.cols = c;
    td.f32.resize(static_cast<size_t>(r) * c, 0.0f);
    std::normal_distribution<float> dist(0.0f, scale);
    for (auto& v : td.f32) v = dist(rng);
    out.tensors.emplace(name, std::move(td));
  };

  const uint32_t H = sp.hidden_size;
  const uint32_t hcH = sp.hc_hidden_size();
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

}  // namespace

// Parse a ranked hot-set file ("layer,count,id,id,..." per line; '#' comments).
// Empty result means "not configured"; a malformed line is an error.
bool LoadHotSets(const std::string& path, std::vector<std::vector<uint32_t>>& out,
                 std::string& err) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    err = "hot_set_file not readable: " + path;
    return false;
  }
  char line[8192];
  while (std::fgets(line, sizeof line, f)) {
    if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
    std::vector<uint32_t> vals;
    const char* p = line;
    while (*p) {
      while (*p == ' ' || *p == ',') ++p;
      if (*p < '0' || *p > '9') break;
      char* end = nullptr;
      const unsigned long v = std::strtoul(p, &end, 10);
      vals.push_back(static_cast<uint32_t>(v));
      p = end;
    }
    if (vals.size() < 3) {
      std::fclose(f);
      err = "hot_set_file: malformed line in " + path;
      return false;
    }
    const uint32_t layer = vals[0];
    const uint32_t count = vals[1];
    if (out.size() <= layer) out.resize(layer + 1);
    out[layer].assign(vals.begin() + 2,
                      vals.begin() + 2 + std::min<size_t>(count, vals.size() - 2));
  }
  std::fclose(f);
  return true;
}

GraphModel::~GraphModel() = default;

bool GraphModel::Init(const Config& cfg, std::string& err) {
  cfg_ = cfg;
  name_ = cfg.name;
  ready_ = false;
  has_ple_ = false;
  has_mtp_ = false;
  ple_layer_idx_ = 0xFFFFFFFFu;
  pkgs_.clear();
  runners_.clear();
  mtp_runner_.reset();
  pkg_mtp_l0_.reset();
  embed_.clear();
  cached_ids_.clear();
  cached_ple_ctx_.clear();

  if (!cfg.store_dir.empty()) {
    return InitFromStore(cfg, err);
  }

  if (!dx_.Init(4096ull * 1024 * 1024, err)) return false;
  if (!LoadModelSpec(cfg.spec_path, sp_, err)) return false;

  const uint32_t H = sp_.hidden_size;
  const uint32_t hcH = sp_.hc_hidden_size();
  const uint32_t V = sp_.vocab_size;

  std::mt19937 grng(static_cast<uint32_t>(cfg.seed));
  std::normal_distribution<float> edist(0.0f, 0.05f);
  embed_.assign(static_cast<size_t>(V) * H, 0.0f);
  for (auto& v : embed_) v = edist(grng);
  std::vector<float> lmhead(static_cast<size_t>(V) * H, 0.0f);
  for (auto& v : lmhead) v = edist(grng);

  // Drawn after the embeddings so their synthetic values do not shift.
  mixer_hc_norm_.assign(hcH, 0.0f);
  for (auto& v : mixer_hc_norm_) v = edist(grng) * 0.1f;
  mixer_down_.assign(static_cast<size_t>(sp_.hc_lowrank) * hcH, 0.0f);
  for (auto& v : mixer_down_) v = edist(grng);
  mixer_up_.assign(static_cast<size_t>(hcH) * sp_.hc_lowrank, 0.0f);
  for (auto& v : mixer_up_) v = edist(grng);

  std::vector<QuantizedTensor> globals;
  globals.push_back(QuantizeMatrix("embed_tokens.weight", embed_.data(), V, H, QuantType::Q8_G32));
  globals.push_back(QuantizeMatrix("lm_head.weight", lmhead.data(), V, H, QuantType::Q8_G32));
  globals.push_back(QuantizeMatrix("hyper_connection_mixer.hc_norm.weight", mixer_hc_norm_.data(), 1,
                                   hcH, QuantType::F32));
  globals.push_back(QuantizeMatrix("hyper_connection_mixer.input_mix_weight_down.weight",
                                   mixer_down_.data(), sp_.hc_lowrank, hcH, QuantType::F32));
  globals.push_back(QuantizeMatrix("hyper_connection_mixer.input_mix_weight_up.weight",
                                   mixer_up_.data(), hcH, sp_.hc_lowrank, QuantType::F32));

  fs::create_directories(cfg.workdir);
  const std::string gpath = cfg.workdir + "/globals.n22";
  if (!WriteN22File(gpath, sp_.spec_sha256, globals, err, kN22FlagComplete)) return false;
  if (!LoadN22File(gpath, pkg_globals_.n22, err, kN22LoadMaxBytes, true)) return false;
  {
    uint64_t data_base = pkg_globals_.n22.header.data_offset;
    uint64_t bytes = pkg_globals_.n22.blob.size() - data_base;
    pkg_globals_.vram_weights = dx_.CreateBuffer(bytes, D3D12_HEAP_TYPE_DEFAULT,
                                                 D3D12_RESOURCE_FLAG_NONE,
                                                 D3D12_RESOURCE_STATE_COPY_DEST);
    if (!dx_.UploadImmediate(pkg_globals_.vram_weights, pkg_globals_.n22.blob.data() + data_base,
                             bytes))
      return false;
    for (const auto& e : pkg_globals_.n22.entries) {
      uint64_t rel = e.file_offset - data_base;
      GpuMatrixView gv{};
      gv.w_va = pkg_globals_.vram_weights.va + rel;
      gv.s_va = pkg_globals_.vram_weights.va + rel + e.scales_offset;
      gv.rows = e.rows;
      gv.cols = e.cols;
      gv.q = static_cast<QuantType>(e.quant_type);
      pkg_globals_.gpu_views.emplace(e.name, gv);
    }
  }

  std::vector<uint32_t> all_exps(sp_.num_experts);
  for (uint32_t i = 0; i < sp_.num_experts; ++i) all_exps[i] = i;

  for (uint32_t li = 0; li < sp_.num_hidden_layers; ++li) {
    auto raw = MakeSyntheticLayerWeights(sp_, li, static_cast<uint32_t>(cfg.seed));
    auto pkg = std::make_unique<PackedLayerPackage>();
    double rms = 0.0;
    std::string path = cfg.workdir + "/layer" + std::to_string(li) + ".n22";
    if (!BuildAndUploadLayer(dx_, sp_, sp_.layer_types[li], raw, all_exps, sp_.num_experts, path,
                             *pkg, rms, err, false))
      return false;
    auto run = std::make_unique<TaylormadeLayerRunner>();
    // Was hardcoded to 64u, so the synthetic graph ignored cfg.max_seq entirely and any
    // longer run overflowed the KV buffers silently. Honour the config like the store path.
    if (!run->Init(&dx_, &cpu_, sp_, sp_.layer_types[li], pkg.get(), all_exps, cfg.max_seq)) return false;
    run->SetExpertSubsetMode(true);
    run->SetExpertAvailableMask(all_exps);
    pkgs_.push_back(std::move(pkg));
    runners_.push_back(std::move(run));
  }

  b_final_ = dx_.CreateBuffer(H * 4ull, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE,
                              D3D12_RESOURCE_STATE_COPY_DEST);
  b_logits_ = dx_.CreateBuffer(V * 4ull, D3D12_HEAP_TYPE_DEFAULT,
                               D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                               D3D12_RESOURCE_STATE_COMMON);
  if (!b_final_.res || !b_logits_.res) return false;

  {
    std::vector<float> hyper_zero(sp_.hc_hidden_size(), 0.0f);
    for (auto& r : runners_) r->UploadHyper(hyper_zero);
  }

  EnsureCheckpointSlot();
  ready_ = true;
  return true;
}

bool GraphModel::InitFromStore(const Config& cfg, std::string& err) {
  cached_ids_.clear();
  cached_ple_ctx_.clear();
  if (!dx_.Init(4096ull * 1024 * 1024, err)) return false;
  if (!LoadModelSpec(cfg.spec_path, sp_, err)) return false;

  const std::string gpath = FindExistingFile(cfg.store_dir, cfg.stripe_dir, {"globals.n22"});
  if (gpath.empty()) {
    err = "globals.n22 not found in " + cfg.store_dir;
    return false;
  }
  if (!LoadN22File(gpath, pkg_globals_.n22, err, kN22LoadMaxBytes, cfg.require_complete)) {
    return false;
  }

  if (!DequantizeN22Record(pkg_globals_.n22, "hyper_connection_mixer.hc_norm.weight",
                           mixer_hc_norm_, err) ||
      !DequantizeN22Record(pkg_globals_.n22, "hyper_connection_mixer.input_mix_weight_down.weight",
                           mixer_down_, err) ||
      !DequantizeN22Record(pkg_globals_.n22, "hyper_connection_mixer.input_mix_weight_up.weight",
                           mixer_up_, err)) {
    return false;
  }
  if (!pkg_globals_.n22.Find("embed_tokens.weight")) {
    err = "globals.n22 missing embed_tokens.weight";
    return false;
  }
  const N22RecordEntry* lm = pkg_globals_.n22.Find("lm_head.weight");
  if (!lm) {
    err = "globals.n22 missing lm_head.weight";
    return false;
  }
  pkg_globals_.vram_weights = dx_.CreateBuffer(lm->record_bytes, D3D12_HEAP_TYPE_DEFAULT,
                                               D3D12_RESOURCE_FLAG_NONE,
                                               D3D12_RESOURCE_STATE_COPY_DEST);
  if (!pkg_globals_.vram_weights.res) {
    err = "Failed to allocate VRAM for lm_head.weight";
    return false;
  }
  if (!dx_.UploadImmediate(pkg_globals_.vram_weights,
                           pkg_globals_.n22.blob.data() + lm->file_offset, lm->record_bytes)) {
    err = "UploadImmediate failed for lm_head.weight";
    return false;
  }
  {
    GpuMatrixView gv{};
    gv.w_va = pkg_globals_.vram_weights.va;
    gv.s_va = pkg_globals_.vram_weights.va + lm->scales_offset;
    gv.rows = lm->rows;
    gv.cols = lm->cols;
    gv.q = static_cast<QuantType>(lm->quant_type);
    pkg_globals_.gpu_views.emplace("lm_head.weight", gv);
  }

  const uint32_t n_layers = (cfg.max_layers > 0 && cfg.max_layers < sp_.num_hidden_layers)
                                ? cfg.max_layers
                                : sp_.num_hidden_layers;

  std::vector<std::vector<uint32_t>> hot_sets;
  if (!cfg.hot_set_file.empty() && !LoadHotSets(cfg.hot_set_file, hot_sets, err)) return false;

  for (uint32_t li = 0; li < n_layers; ++li) {
    const std::string lpath = FindExistingFile(
        cfg.store_dir, cfg.stripe_dir,
        {"layer" + std::to_string(li) + ".n22", "layer" + std::to_string(li) + "_full.n22"});
    if (lpath.empty()) {
      err = "layer " + std::to_string(li) + ".n22 not found in store_dir/stripe_dir";
      return false;
    }

    // Peek TOC first to discover which experts are present in this layer store.
    N22FileReader peek;
    if (!peek.Open(lpath, err, cfg.require_complete)) return false;
    std::vector<uint32_t> present_exps;
    const std::string exp_pfx = "mlp.experts.gate_up_proj.";
    for (const auto& e : peek.Entries()) {
      const std::string nm(e.name, strnlen(e.name, sizeof(e.name)));
      if (nm.rfind(exp_pfx, 0) == 0) {
        present_exps.push_back(static_cast<uint32_t>(std::stoul(nm.substr(exp_pfx.size()))));
      }
    }
    std::sort(present_exps.begin(), present_exps.end());
    std::vector<uint32_t> hot_ids;
    if (li < hot_sets.size() && !hot_sets[li].empty()) {
      for (uint32_t e : hot_sets[li]) {
        if (hot_ids.size() >= cfg.hot_experts_per_layer) break;
        if (std::binary_search(present_exps.begin(), present_exps.end(), e)) hot_ids.push_back(e);
      }
    }
    if (hot_ids.empty()) {  // no ranked list (or none present): lowest ids
      for (uint32_t i = 0; i < present_exps.size() && i < cfg.hot_experts_per_layer; ++i) {
        hot_ids.push_back(present_exps[i]);
      }
    }

    auto pkg = std::make_unique<PackedLayerPackage>();
    if (!LoadPackedLayerFromN22(dx_, sp_, lpath, hot_ids, *pkg, err, cfg.require_complete)) {
      return false;
    }

    // Initialize PLE on the configured 1-based layer (ple_layer_ids = [2] -> li = 1).
    const bool is_ple =
        std::find(sp_.ple_layer_ids.begin(), sp_.ple_layer_ids.end(), li + 1u) !=
        sp_.ple_layer_ids.end();
    // A PLE layer without its 102.47 GB table produces a model that loads and generates
    // plausible text while missing 28.5% of its parameters. Refuse instead of skipping.
    if (is_ple && cfg.ple_path.empty()) {
      err = "layer " + std::to_string(li) + " requires PLE but no ple_path is configured; "
            "serving without it silently drops 102.47 GB (28.5%) of the model";
      return false;
    }
    if (is_ple) {
      if (!ple_reader_.Open(cfg.ple_path, err)) return false;
      std::vector<uint64_t> mults, vsizes, offsets;
      if (!ReadI64N22Record(pkg->n22, "ple.ple_embedding.layer_multipliers", mults, err) ||
          !ReadI64N22Record(pkg->n22, "ple.ple_embedding.ngram_heads_vocab_sizes", vsizes, err) ||
          !ReadI64N22Record(pkg->n22, "ple.ple_embedding.ngram_heads_offsets", offsets, err)) {
        return false;
      }
      PleLayerWeights pw;
      if (!DequantizeN22Record(pkg->n22, "ple.key_proj.weight", pw.key_proj, err) ||
          !DequantizeN22Record(pkg->n22, "ple.value_proj.weight", pw.value_proj, err) ||
          !DequantizeN22Record(pkg->n22, "ple.norm_key.weight", pw.norm_key, err) ||
          !DequantizeN22Record(pkg->n22, "ple.norm_query.weight", pw.norm_query, err) ||
          !DequantizeN22Record(pkg->n22, "ple.norm_conv.weight", pw.norm_conv, err) ||
          !DequantizeN22Record(pkg->n22, "ple.conv1d.weight", pw.conv1d, err)) {
        return false;
      }

      const N22RecordEntry* kp = pkg->n22.Find("ple.key_proj.weight");
      const N22RecordEntry* cv = pkg->n22.Find("ple.conv1d.weight");
      const uint32_t ngram_sz = static_cast<uint32_t>(mults.size());

      PleConfig pc;
      pc.ngram_size = ngram_sz;
      pc.heads_per_ngram =
          (ngram_sz > 1) ? static_cast<uint32_t>(vsizes.size()) / (ngram_sz - 1u) : 0u;
      pc.ple_embed_dim = kp->cols;
      pc.eos_token_id = EosId();
      pc.rows_per_shard = ple_reader_.Header().rows;
      pc.num_shards = 1u;
      pc.layer_multipliers = std::move(mults);
      pc.head_vocab_sizes = std::move(vsizes);
      pc.head_offsets = std::move(offsets);
      if (!ple_indexer_.Init(pc, err)) return false;

      PleLayerShape ps;
      ps.hidden = sp_.hidden_size;
      ps.hc_count = sp_.hc_count;
      ps.ple_embed_dim = kp->cols;
      ps.conv_kernel = cv->cols;
      ps.conv_dilation = ngram_sz;
      ps.rms_eps = sp_.rms_norm_eps;
      if (!ple_layer_.Init(ps, pw, err)) return false;

      has_ple_ = true;
      ple_layer_idx_ = li;
    }

    auto run = std::make_unique<TaylormadeLayerRunner>();
    if (!run->Init(&dx_, &cpu_, sp_, sp_.layer_types[li], pkg.get(), hot_ids, cfg.max_seq)) {
      err = "TaylormadeLayerRunner::Init failed on layer " + std::to_string(li);
      return false;
    }
    run->SetExpertSubsetMode(true);
    run->SetExpertAvailableMask(present_exps);
    pkgs_.push_back(std::move(pkg));
    runners_.push_back(std::move(run));
  }

  b_final_ = dx_.CreateBuffer(sp_.hidden_size * 4ull, D3D12_HEAP_TYPE_DEFAULT,
                              D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
  b_logits_ = dx_.CreateBuffer(sp_.vocab_size * 4ull, D3D12_HEAP_TYPE_DEFAULT,
                               D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                               D3D12_RESOURCE_STATE_COMMON);
  if (!b_final_.res || !b_logits_.res) {
    err = "Failed to allocate final/logits buffers";
    return false;
  }

  {
    std::vector<float> hyper_zero(sp_.hc_hidden_size(), 0.0f);
    for (auto& r : runners_) r->UploadHyper(hyper_zero);
  }

  // --- MTP draft head (additive; off by default) ---------------------------
  has_mtp_ = false;
  mtp_runner_.reset();
  pkg_mtp_l0_.reset();
  {
    const std::string mtp_dir = cfg.mtp_store_dir.empty() ? cfg.store_dir : cfg.mtp_store_dir;
    const std::string mtp_globals_path =
        FindExistingFile(mtp_dir, cfg.stripe_dir, {"mtp_globals.n22"});
    const std::string mtp_l0_path =
        FindExistingFile(mtp_dir, cfg.stripe_dir, {"mtp_layer0.n22"});
    const bool mtp_files_present = !mtp_globals_path.empty() && !mtp_l0_path.empty();
    if (cfg.enable_mtp || mtp_files_present) {
      if (!mtp_files_present) {
        err = "enable_mtp set but mtp_globals.n22 / mtp_layer0.n22 not found in " + mtp_dir;
        return false;
      }
      if (!LoadN22File(mtp_globals_path, pkg_mtp_globals_, err, kN22LoadMaxBytes,
                       cfg.require_complete)) {
        return false;
      }
      const bool ok =
          DequantizeN22Record(pkg_mtp_globals_, "pre_fc_norm_embedding.weight",
                              mtp_pre_fc_norm_embedding_, err) &&
          DequantizeN22Record(pkg_mtp_globals_, "pre_fc_norm_hidden.weight",
                              mtp_pre_fc_norm_hidden_, err) &&
          DequantizeN22Record(pkg_mtp_globals_, "fc_embedding.weight", mtp_fc_embedding_, err) &&
          DequantizeN22Record(pkg_mtp_globals_, "fc_hidden.weight", mtp_fc_hidden_, err) &&
          DequantizeN22Record(pkg_mtp_globals_, "hyper_connection_mixer.hc_norm.weight",
                              mtp_mixer_hc_norm_, err) &&
          DequantizeN22Record(pkg_mtp_globals_,
                              "hyper_connection_mixer.input_mix_weight_down.weight",
                              mtp_mixer_down_, err) &&
          DequantizeN22Record(pkg_mtp_globals_,
                              "hyper_connection_mixer.input_mix_weight_up.weight",
                              mtp_mixer_up_, err);
      if (!ok) return false;

      // Discover present experts in mtp_layer0.n22; hot set = first N (sorted).
      N22FileReader peek;
      if (!peek.Open(mtp_l0_path, err, cfg.require_complete)) return false;
      std::vector<uint32_t> present_exps;
      const std::string exp_pfx = "mlp.experts.gate_up_proj.";
      for (const auto& e : peek.Entries()) {
        const std::string nm(e.name, strnlen(e.name, sizeof(e.name)));
        if (nm.rfind(exp_pfx, 0) == 0) {
          present_exps.push_back(static_cast<uint32_t>(std::stoul(nm.substr(exp_pfx.size()))));
        }
      }
      std::sort(present_exps.begin(), present_exps.end());
      std::vector<uint32_t> hot_ids;
      if (hot_sets.size() > sp_.num_hidden_layers &&
          !hot_sets[sp_.num_hidden_layers].empty()) {
        // Ranked MTP hot set: last line of the hot file (layer = num_hidden_layers).
        for (uint32_t e : hot_sets[sp_.num_hidden_layers]) {
          if (hot_ids.size() >= cfg.mtp_hot_experts) break;
          if (std::binary_search(present_exps.begin(), present_exps.end(), e)) hot_ids.push_back(e);
        }
      }
      if (hot_ids.empty()) {
        for (uint32_t i = 0; i < present_exps.size() && i < cfg.mtp_hot_experts; ++i) {
          hot_ids.push_back(present_exps[i]);
        }
      }

      pkg_mtp_l0_ = std::make_unique<PackedLayerPackage>();
      if (!LoadPackedLayerFromN22(dx_, sp_, mtp_l0_path, hot_ids, *pkg_mtp_l0_, err,
                                  cfg.require_complete)) {
        return false;
      }
      mtp_runner_ = std::make_unique<TaylormadeLayerRunner>();
      if (!mtp_runner_->Init(&dx_, &cpu_, sp_, LayerType::IndexedAttention, pkg_mtp_l0_.get(),
                             hot_ids, cfg.max_seq)) {
        err = "TaylormadeLayerRunner::Init failed on mtp_layer0";
        return false;
      }
      {
        std::vector<float> hyper_zero(sp_.hc_hidden_size(), 0.0f);
        mtp_runner_->UploadHyper(hyper_zero);
      }
      has_mtp_ = true;
    }
  }

  EnsureCheckpointSlot();
  ready_ = true;
  return true;
}

std::vector<float> GraphModel::EmbedRow(uint32_t id) const {
  const uint32_t H = sp_.hidden_size;
  const uint32_t hcH = sp_.hc_hidden_size();
  id = std::min(id, sp_.vocab_size - 1);
  std::vector<float> h(hcH, 0.0f);

  if (!embed_.empty()) {
    for (uint32_t c = 0; c < sp_.hc_count; ++c) {
      for (uint32_t d = 0; d < H; ++d) h[c * H + d] = embed_[static_cast<size_t>(id) * H + d];
    }
    return h;
  }

  const N22RecordEntry* e = pkg_globals_.n22.Find("embed_tokens.weight");
  if (!e) return h;
  std::vector<float> row(H, 0.0f);
  const QuantType q = static_cast<QuantType>(e->quant_type);
  const uint32_t cols = e->cols;
  const uint32_t groups_per_row = cols / 32u;
  const uint8_t* w_base = pkg_globals_.n22.WeightsPtr(*e);
  const uint16_t* s_base = pkg_globals_.n22.ScalesPtr(*e);

  if (q == QuantType::F32) {
    const float* src = reinterpret_cast<const float*>(w_base) + static_cast<size_t>(id) * cols;
    for (uint32_t d = 0; d < H; ++d) row[d] = src[d];
  } else if (q == QuantType::Q8_G32) {
    const uint64_t g0 = static_cast<uint64_t>(id) * groups_per_row;
    const int8_t* src = reinterpret_cast<const int8_t*>(w_base) + static_cast<size_t>(id) * cols;
    for (uint32_t g = 0; g < groups_per_row; ++g) {
      const float sc = F16ToF32(s_base[g0 + g]);
      for (uint32_t k = 0; k < 32; ++k) row[g * 32u + k] = static_cast<float>(src[g * 32u + k]) * sc;
    }
  } else if (q == QuantType::Q4_G32) {
    const uint64_t g0 = static_cast<uint64_t>(id) * groups_per_row;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(w_base) + g0 * 4ull;
    for (uint32_t g = 0; g < groups_per_row; ++g) {
      const float sc = F16ToF32(s_base[g0 + g]);
      for (uint32_t w = 0; w < 4; ++w) {
        const uint32_t word = src[g * 4u + w];
        for (uint32_t j = 0; j < 8; ++j) {
          const float qv = static_cast<float>((word >> (j * 4)) & 0xFu) - 8.0f;
          row[g * 32u + w * 8u + j] = qv * sc;
        }
      }
    }
  } else if (q == QuantType::Q3_G32) {
    const uint64_t g0 = static_cast<uint64_t>(id) * groups_per_row;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(w_base) + g0 * 3ull;
    for (uint32_t g = 0; g < groups_per_row; ++g) {
      const float sc = F16ToF32(s_base[g0 + g]);
      const uint32_t u0 = src[g * 3u + 0];
      const uint32_t u1 = src[g * 3u + 1];
      const uint32_t u2 = src[g * 3u + 2];
      for (uint32_t k = 0; k < 32; ++k) {
        const uint32_t lo = (k < 16) ? ((u0 >> (k * 2)) & 3u) : ((u1 >> ((k - 16) * 2)) & 3u);
        const uint32_t hi = (u2 >> k) & 1u;
        const float qv = static_cast<float>(lo | (hi << 2)) - 4.0f;
        row[g * 32u + k] = qv * sc;
      }
    }
  }

  for (uint32_t c = 0; c < sp_.hc_count; ++c) {
    for (uint32_t d = 0; d < H; ++d) h[c * H + d] = row[d];
  }
  return h;
}

std::vector<float> GraphModel::ForwardHidden(const std::vector<uint32_t>& ids) {
  const bool can_continue =
      !ids.empty() && !cached_ids_.empty() &&
      ids.size() > cached_ids_.size() &&
      std::equal(cached_ids_.begin(), cached_ids_.end(), ids.begin());

  if (!can_continue) {
    ResetState();
  }

  if (ids.empty()) return EmbedRow(0u);

  const size_t start = can_continue ? cached_ids_.size() : 0u;
  std::vector<uint64_t> ple_indices;
  std::vector<uint16_t> ple_bf16;
  std::vector<float> ple_emb;
  std::vector<float> ple_delta;
  if (has_ple_) {
    ple_indices.resize(ple_indexer_.Config().head_count());
    const uint32_t emb_dim = ple_indexer_.Config().ple_embed_dim;
    ple_bf16.resize(emb_dim);
    ple_emb.resize(emb_dim);
    ple_delta.resize(sp_.hc_hidden_size());
  }

  std::vector<float> hstate;
  for (size_t i = start; i < ids.size(); ++i) {
    const uint32_t tok = ids[i];
    hstate = EmbedRow(tok);
    const uint32_t pos = static_cast<uint32_t>(i);
    TaylormadeLayerRunner* prev = nullptr;
    for (uint32_t li = 0; li < runners_.size(); ++li) {
      TaylormadeLayerRunner* r = runners_[li].get();
      if (has_ple_ && li == ple_layer_idx_) {
        const double t_ple = NowMs();
        if (prev != nullptr) {
          dx_.BeginList();
          prev->EmitResidualCombine(true);
          dx_.SubmitAndWait();
          hstate = prev->ReadHyper();
          prev = nullptr;
        }
        ple_indexer_.ComputeIndices(&tok, 1, cached_ple_ctx_.data(), ple_indices.data());
        std::string ple_err;
        if (ple_reader_.Gather(ple_indices.data(), ple_indexer_.Config().head_count(),
                               ple_bf16.data(), ple_err)) {
          for (size_t k = 0; k < ple_bf16.size(); ++k) ple_emb[k] = Bf16ToF32(ple_bf16[k]);
          if (ple_layer_.Forward(hstate.data(), ple_emb.data(), 1, ple_delta.data())) {
            for (size_t k = 0; k < hstate.size(); ++k) hstate[k] += ple_delta[k];
          }
        }
        ple_indexer_.AdvanceContext(cached_ple_ctx_, &tok, 1);
        prefill_profile_.ple_ms += NowMs() - t_ple;
      }

      const double t_dense = NowMs();
      if (prev == nullptr) {
        r->UploadHyper(hstate);
        dx_.BeginList();
        r->EmitDenseAndRouter(pos);
        dx_.SubmitAndWait();
      } else {
        dx_.BeginList();
        prev->EmitResidualCombine(false);
        dx_.Transition(prev->b_hyper, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                       D3D12_RESOURCE_STATE_COPY_SOURCE);
        dx_.Transition(r->b_hyper, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                       D3D12_RESOURCE_STATE_COPY_DEST);
        dx_.list->CopyBufferRegion(r->b_hyper.res.Get(), 0, prev->b_hyper.res.Get(), 0,
                                   sp_.hc_hidden_size() * 4ull);
        dx_.Transition(prev->b_hyper, D3D12_RESOURCE_STATE_COPY_SOURCE,
                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dx_.Transition(r->b_hyper, D3D12_RESOURCE_STATE_COPY_DEST,
                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        r->EmitDenseAndRouter(pos);
        dx_.SubmitAndWait();
      }
      if (StageProfileOn()) {
        const char* names[32];
        double ms[32];
        const uint32_t n = dx_.ResolveTsMarks(names, ms, 32);
        for (uint32_t i = 0; i < n; ++i) stage_ms_[names[i]] += ms[i];
      }
      prefill_profile_.dense_ms += NowMs() - t_dense;

      const double t_exp = NowMs();
      RoutingInfo ri = r->ReadRouting();
      if (routing_obs_) routing_obs_(li, pos, ri.top_idx, ri.top_w);
      r->BeginExpertPass(ri);
      dx_.BeginList(); r->EmitExpertPass(); dx_.SubmitAndWait(); r->WaitExperts();
      prefill_profile_.expert_ms += NowMs() - t_exp;
      prev = r;
    }
    if (prev != nullptr) {
      const double t_comb = NowMs();
      const bool is_last = (i + 1 == ids.size());
      const bool want_h = is_last || has_mtp_;
      dx_.BeginList();
      prev->EmitResidualCombine(want_h);
      dx_.SubmitAndWait();
      if (want_h) hstate = prev->ReadHyper();
      prefill_profile_.combine_ms += NowMs() - t_comb;
      if (has_mtp_) {
        if (mtp_hstate_hist_.size() <= i) mtp_hstate_hist_.resize(i + 1);
        mtp_hstate_hist_[i] = hstate;
      }
    }
    ++prefill_profile_.tokens;
  }
  cached_ids_ = ids;
  return hstate;
}

void GraphModel::ResetState() {
  for (auto& r : runners_) {
    if (r) r->ResetState();
  }
  if (has_ple_) {
    ple_layer_.ResetState();
    cached_ple_ctx_.assign(ple_indexer_.Config().context_len(), EosId());
  } else {
    cached_ple_ctx_.clear();
  }
  cached_ids_.clear();
  last_logits_.clear();
  mtp_hstate_hist_.clear();
  mtp_filled_ = 1;
  if (has_mtp_ && mtp_runner_) mtp_runner_->ResetState();
}

std::vector<float> GraphModel::Logits(const std::vector<uint32_t>& ids) {
  std::vector<float> out(sp_.vocab_size, 0.0f);
  if (!ready_) return out;

  std::vector<float> hstate = ForwardHidden(ids);
  last_hstate_ = hstate;  // pre-mixer hcH residual for MTP draft head
  LogitsFromHstate(hstate, out);
  last_logits_ = out;
  return out;
}

void GraphModel::LogitsFromHstate(const std::vector<float>& hstate,
                                  std::vector<float>& out) {
  const uint32_t H = sp_.hidden_size;
  const uint32_t V = sp_.vocab_size;
  const uint32_t hcH = sp_.hc_hidden_size();
  out.assign(V, 0.0f);

  // Global hyper-connection mixer (Qwen4ExpTextGatedResidual, use_combine=False):
  // grouped RMSNorm, low-rank gate, then mean over the four branches directly into lm_head.
  const uint32_t hc = sp_.hc_count;
  const uint32_t lowrank = sp_.hc_lowrank;

  std::vector<float> hn(hcH, 0.0f);
  for (uint32_t base = 0; base < hcH; base += H) {
    float ss = 0.0f;
    for (uint32_t d = 0; d < H; ++d) ss += hstate[base + d] * hstate[base + d];
    const float inv_n = 1.0f / std::sqrt(ss / static_cast<float>(H) + sp_.rms_norm_eps);
    for (uint32_t d = 0; d < H; ++d) {
      hn[base + d] = hstate[base + d] * inv_n * (1.0f + mixer_hc_norm_[base + d]);
    }
  }

  std::vector<float> low(lowrank, 0.0f);
  for (uint32_t r = 0; r < lowrank; ++r) {
    const float* row = mixer_down_.data() + static_cast<size_t>(r) * hcH;
    float acc = 0.0f;
    for (uint32_t i = 0; i < hcH; ++i) acc += row[i] * hn[i];
    low[r] = acc / static_cast<float>(hc);  // silu(x / hc_count)
    low[r] = low[r] / (1.0f + std::exp(-low[r]));
  }

  std::vector<float> gate(hcH, 0.0f);
  for (uint32_t r = 0; r < hcH; ++r) {
    const float* row = mixer_up_.data() + static_cast<size_t>(r) * lowrank;
    float acc = 0.0f;
    for (uint32_t i = 0; i < lowrank; ++i) acc += row[i] * low[i];
    gate[r] = 1.0f / (1.0f + std::exp(-acc));
  }

  std::vector<float> h(H, 0.0f);
  for (uint32_t d = 0; d < H; ++d) {
    float acc = 0.0f;
    for (uint32_t b = 0; b < hc; ++b) acc += gate[b * H + d] * hn[b * H + d];
    h[d] = acc / static_cast<float>(hc);
  }

  dx_.UploadImmediate(b_final_, h.data(), H * 4ull);

  const auto& mv = pkg_globals_.gpu_views.at("lm_head.weight");
  ID3D12PipelineState* pso = (mv.q == QuantType::F32)    ? dx_.pso_gemv_f32.Get()
                           : (mv.q == QuantType::Q8_G32) ? dx_.pso_gemv_q8.Get()
                           : (mv.q == QuantType::Q4_G32) ? dx_.pso_gemv_q4.Get()
                           : dx_.pso_gemv_q3.Get();
  dx_.BeginList();
  dx_.list->SetPipelineState(pso);
  uint32_t c[4] = {mv.rows, mv.cols, mv.cols / 32u, 0u};
  dx_.list->SetComputeRoot32BitConstants(0, 4, c, 0);
  dx_.list->SetComputeRootShaderResourceView(1, mv.w_va);
  dx_.list->SetComputeRootShaderResourceView(2, (mv.q == QuantType::F32) ? mv.w_va : mv.s_va);
  dx_.list->SetComputeRootShaderResourceView(3, b_final_.va);
  dx_.list->SetComputeRootUnorderedAccessView(9, b_logits_.va);
  dx_.list->Dispatch((mv.rows + 31u) / 32u, 1, 1);
  dx_.SubmitAndWait();
  dx_.ReadbackImmediate(b_logits_, out.data(), V * 4ull);
  return;
}

// --- Multi-token wavefront verify (batch groundwork) -------------------------
//
// Runs T consecutive tokens (T = 2 or 3) with token k lagging k layers behind:
// at step s, token k processes layer s-k. One CPU expert batch is in flight at
// a time, so each token's GPU dense pass overlaps the previous token's AVX2
// expert batch. Returns logits after every token.
//
// With checkpoint=true it also captures one boundary checkpoint per token except
// the last: state exactly after that token (per-GDN-layer GPU snapshots taken as
// that token finishes each layer, plus PLE conv state and n-gram context). A
// rejected draft at any depth rolls back to its boundary without reprocessing.

bool GraphModel::LogitsBurst(const std::vector<uint32_t>& ids,
                             const std::vector<uint32_t>& toks,
                             std::vector<std::vector<float>>& logits, bool checkpoint) {
  const uint32_t T = static_cast<uint32_t>(toks.size());
  if (!ready_ || T < 1 || T > 32) return false;
  const uint32_t hcH = sp_.hc_hidden_size();
  const uint32_t n = static_cast<uint32_t>(runners_.size());
  if (n == 0) return false;

  if (checkpoint) {
    EnsureBurstSlots(T - 1);
    for (auto& c : burst_ckpts_) c.valid = false;
  }
  // Layer -> GDN slot index (-1 for QSA).
  std::vector<int> gdn_slot_of(n, -1);
  if (checkpoint) {
    int gi = 0;
    for (uint32_t li = 0; li < n; ++li) {
      if (runners_[li]->ltype == LayerType::LinearAttention) gdn_slot_of[li] = gi++;
    }
  }

  // Establish the prefix: continue if `ids` extends the cache, otherwise re-prefill.
  if (cached_ids_ != ids) {
    const bool extends = !cached_ids_.empty() && ids.size() > cached_ids_.size() &&
                         std::equal(cached_ids_.begin(), cached_ids_.end(), ids.begin());
    if (!extends) ResetState();
    if (cached_ids_.size() < ids.size()) {
      std::vector<float> throwaway = Logits(ids);
      (void)throwaway;
    }
  }
  if (cached_ids_ != ids) return false;

  const uint32_t pos0 = static_cast<uint32_t>(ids.size());
  std::vector<std::vector<float>> embed(T);
  for (uint32_t k = 0; k < T; ++k) embed[k] = EmbedRow(toks[k]);

  struct Job {
    TaylormadeLayerRunner* runner;
    TaylormadeLayerRunner* prev;  // holds this token's previous-layer output
    uint32_t tok;
    uint32_t pos;
    uint32_t layer;
    uint32_t slot;  // token index within the burst
    bool ple;
    bool last;
  };

  std::vector<Job> jobs;
  jobs.reserve(T * n);
  for (uint32_t s = 0; s + 1 < n + T; ++s) {
    for (uint32_t k = 0; k < T; ++k) {
      if (s < k) continue;
      const uint32_t li = s - k;
      if (li >= n) continue;
      jobs.push_back({runners_[li].get(), li ? runners_[li - 1].get() : nullptr, toks[k], pos0 + k,
                      li, k, li == ple_layer_idx_, li + 1 == n});
    }
  }

  std::vector<std::vector<float>> hfinal(T);
  std::vector<char> have_final(T, 0);
  Job* pending = nullptr;

  auto copy_hyper = [&](TaylormadeLayerRunner* from, TaylormadeLayerRunner* to) {
    dx_.Transition(from->b_hyper, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_COPY_SOURCE);
    dx_.Transition(to->b_hyper, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_COPY_DEST);
    dx_.list->CopyBufferRegion(to->b_hyper.res.Get(), 0, from->b_hyper.res.Get(), 0, hcH * 4ull);
    dx_.Transition(from->b_hyper, D3D12_RESOURCE_STATE_COPY_SOURCE,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    dx_.Transition(to->b_hyper, D3D12_RESOURCE_STATE_COPY_DEST,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  };

  auto retire = [&](Job* j) {
    j->runner->WaitExperts();
    dx_.BeginList();
    j->runner->EmitResidualCombine(true);  // readback copy; math is identical to is_last
    if (checkpoint && j->slot + 1 < T) {
      const int gs = gdn_slot_of[j->layer];
      if (gs >= 0 && burst_ckpts_[j->slot].gdn_slots.size() > static_cast<size_t>(gs)) {
        j->runner->RecordSnapshotTo(burst_ckpts_[j->slot].gdn_slots[gs]);  // batched copy
      }
    }
    dx_.SubmitAndWait();
    if (j->last) {
      hfinal[j->slot] = j->runner->ReadHyper();
      have_final[j->slot] = 1;
    }
  };

  // PLE scratch (host side), same shapes as ForwardHidden.
  std::vector<uint64_t> ple_indices;
  std::vector<uint16_t> ple_bf16;
  std::vector<float> ple_emb;
  std::vector<float> ple_delta;
  if (has_ple_) {
    ple_indices.resize(ple_indexer_.Config().head_count());
    ple_bf16.resize(ple_indexer_.Config().ple_embed_dim);
    ple_emb.resize(ple_indexer_.Config().ple_embed_dim);
    ple_delta.resize(hcH);
  }

  auto run_ple = [&](const Job& j, std::vector<float>& h) {
    ple_indexer_.ComputeIndices(&j.tok, 1, cached_ple_ctx_.data(), ple_indices.data());
    std::string ple_err;
    if (ple_reader_.Gather(ple_indices.data(), ple_indexer_.Config().head_count(),
                           ple_bf16.data(), ple_err)) {
      for (size_t k = 0; k < ple_bf16.size(); ++k) ple_emb[k] = Bf16ToF32(ple_bf16[k]);
      if (ple_layer_.Forward(h.data(), ple_emb.data(), 1, ple_delta.data())) {
        for (size_t k = 0; k < h.size(); ++k) h[k] += ple_delta[k];
      }
    }
    ple_indexer_.AdvanceContext(cached_ple_ctx_, &j.tok, 1);
    if (checkpoint && j.slot + 1 < T) {
      burst_ckpts_[j.slot].ple_conv = ple_layer_.SnapshotConvState();
      burst_ckpts_[j.slot].ple_ctx = cached_ple_ctx_;
    }
  };

  for (Job& j : jobs) {
    // Reusing the pending runner (or reading it as input) requires its combine first.
    if (pending != nullptr && (pending->runner == j.prev || pending->runner == j.runner)) {
      retire(pending);
      pending = nullptr;
    }

    // ---- Input staging ----
    if (j.prev == nullptr) {
      std::vector<float> h = embed[j.slot];
      if (j.ple && has_ple_) run_ple(j, h);
      j.runner->UploadHyper(h);
    } else if (j.ple && has_ple_) {
      std::vector<float> h = j.prev->ReadHyper();
      run_ple(j, h);
      j.runner->UploadHyper(h);
    } else {
      dx_.BeginList();
      copy_hyper(j.prev, j.runner);
      dx_.SubmitAndWait();
    }

    // ---- Dense + router (overlaps the pending expert batch) ----
    dx_.BeginList();
    j.runner->EmitDenseAndRouter(j.pos);
    dx_.SubmitAndWait();
    RoutingInfo ri = j.runner->ReadRouting();
    if (routing_obs_) routing_obs_(j.layer, j.pos, ri.top_idx, ri.top_w);

    // One CPU expert batch at a time: retire the previous one, then start this one.
    if (pending != nullptr) {
      retire(pending);
      pending = nullptr;
    }
    j.runner->BeginExpertPass(ri);
    dx_.BeginList();
    j.runner->EmitExpertPass();
    dx_.SubmitAndWait();
    pending = &j;
  }
  if (pending != nullptr) retire(pending);

  for (uint32_t k = 0; k < T; ++k) {
    if (!have_final[k]) return false;
  }

  // ---- Logits for every position ----
  logits.resize(T);
  for (uint32_t k = 0; k < T; ++k) LogitsFromHstate(hfinal[k], logits[k]);
  last_logits_ = logits.back();

  // ---- Commit state ----
  cached_ids_ = ids;
  for (uint32_t k = 0; k < T; ++k) cached_ids_.push_back(toks[k]);
  if (has_mtp_) {
    if (mtp_hstate_hist_.size() < pos0 + T) mtp_hstate_hist_.resize(pos0 + T);
    for (uint32_t k = 0; k < T; ++k) mtp_hstate_hist_[pos0 + k] = hfinal[k];
  }
  last_hstate_ = hfinal[T - 1];

  if (checkpoint) {
    for (uint32_t k = 0; k + 1 < T; ++k) {
      BurstCheckpoint& ck = burst_ckpts_[k];
      ck.valid = true;
      ck.n_tokens = pos0 + k + 1;
      ck.cached_ids = ids;
      for (uint32_t i = 0; i <= k; ++i) ck.cached_ids.push_back(toks[i]);
      ck.h = hfinal[k];
    }
  }
  return true;
}

bool GraphModel::LogitsPair(const std::vector<uint32_t>& ids, uint32_t t1, uint32_t t2,
                            std::vector<float>& logits1, std::vector<float>& logits2,
                            bool checkpoint) {
  const std::vector<uint32_t> toks = {t1, t2};
  std::vector<std::vector<float>> lg;
  if (!LogitsBurst(ids, toks, lg, checkpoint)) return false;
  logits1 = std::move(lg[0]);
  logits2 = std::move(lg[1]);
  return true;
}

std::vector<float> GraphModel::PrefillBatched(const std::vector<uint32_t>& ids, uint32_t chunk,
                                              const std::function<void(uint32_t, uint32_t)>& progress) {
  std::vector<float> out;
  if (!ready_ || ids.empty()) return out;

  // Continue if `ids` extends the cache, otherwise re-prefill from scratch.
  if (cached_ids_.size() > ids.size() ||
      !std::equal(cached_ids_.begin(), cached_ids_.end(), ids.begin())) {
    ResetState();
  }
  if (cached_ids_ == ids) return last_logits_;  // exact repeat (client retry): reuse

  size_t pos = cached_ids_.size();
  const uint32_t total = static_cast<uint32_t>(ids.size());
  while (pos < ids.size()) {
    const size_t n = std::min<size_t>(chunk ? chunk : kPrefillChunk, ids.size() - pos);
    std::vector<uint32_t> chunk_ids(ids.begin() + pos, ids.begin() + pos + n);
    std::vector<std::vector<float>> lg;
    if (!LogitsBurst(cached_ids_, chunk_ids, lg, false)) return {};
    out = std::move(lg.back());
    pos += n;
    if (progress) progress(static_cast<uint32_t>(pos), total);
  }
  return out;
}

void GraphModel::EnsureBurstSlots(size_t boundaries) {
  uint32_t n_gdn = 0;
  for (const auto& r : runners_)
    if (r->ltype == LayerType::LinearAttention) ++n_gdn;
  if (burst_ckpts_.size() < boundaries) burst_ckpts_.resize(boundaries);
  for (size_t b = 0; b < boundaries; ++b) {
    if (burst_ckpts_[b].gdn_slots.size() != n_gdn) burst_ckpts_[b].gdn_slots.resize(n_gdn);
  }
  uint32_t gi = 0;
  for (const auto& r : runners_) {
    if (r->ltype != LayerType::LinearAttention) continue;
    const uint64_t bytes = r->GdnSnapshotBytes();
    for (size_t b = 0; b < boundaries; ++b) {
      GpuBuffer& slot = burst_ckpts_[b].gdn_slots[gi];
      if (!slot.res || slot.size < bytes) {
        slot = dx_.CreateBuffer(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE,
                                D3D12_RESOURCE_STATE_COPY_DEST);
      }
    }
    ++gi;
  }
}

void GraphModel::RollbackBurst(uint32_t boundary) {
  if (boundary >= burst_ckpts_.size() || !burst_ckpts_[boundary].valid) return;
  BurstCheckpoint& ck = burst_ckpts_[boundary];
  dx_.WaitIdle();
  cpu_.WaitBatch();
  const uint32_t N = ck.n_tokens;

  // QSA: drop later tokens' slots (and stale tail); GDN: restore per-layer state.
  for (auto& r : runners_) r->Truncate(N);
  uint32_t gi = 0;
  dx_.BeginList();
  for (auto& r : runners_) {
    if (r->ltype != LayerType::LinearAttention) continue;
    if (gi < ck.gdn_slots.size()) r->RecordRestoreFrom(ck.gdn_slots[gi]);
    ++gi;
  }
  dx_.SubmitAndWait();

  cached_ids_ = ck.cached_ids;
  if (has_ple_) {
    ple_layer_.RestoreConvState(ck.ple_conv);
    cached_ple_ctx_ = ck.ple_ctx;
  }
  if (mtp_hstate_hist_.size() > N) mtp_hstate_hist_.resize(N);
  if (mtp_filled_ > N) mtp_filled_ = N;  // draft slots past N were speculative
  last_hstate_ = ck.h;
  ck.valid = false;
  for (uint32_t i = boundary + 1; i < burst_ckpts_.size(); ++i) burst_ckpts_[i].valid = false;
}



// --- MTP draft head (§A.1-A.3; Qwen4ExpForCausalLMMTP semantics) ------------

bool GraphModel::MtpStep(const std::vector<float>& last_hstate, uint32_t next_token_id,
                         uint32_t pos, std::vector<float>* out_hstate) {
  if (!ready_ || !has_mtp_ || !mtp_runner_) return false;

  const uint32_t H = sp_.hidden_size;        // hidden_size
  const uint32_t hc = sp_.hc_count;          // hyper-connection branch count
  const uint32_t hcH = sp_.hc_hidden_size(); // hc_count * hidden_size
  const float eps = sp_.rms_norm_eps;

  // Inputs must be full-width; pad/trim defensively rather than read OOB.
  if (last_hstate.size() < hcH) return false;
  if (mtp_pre_fc_norm_embedding_.size() < H || mtp_pre_fc_norm_hidden_.size() < hcH ||
      mtp_fc_embedding_.size() < static_cast<size_t>(H) * H ||
      mtp_fc_hidden_.size() < static_cast<size_t>(H) * H) {
    return false;
  }

  // ---- Fusion (§A.1.1, §A.2): e' + h'_s per branch, summed -----------------
  const double fuse0 = NowMs();
  // e = EmbedRow(next_token_id) -> first H floats (token embedding; shared table).
  std::vector<float> e_full = EmbedRow(next_token_id);
  if (e_full.size() < H) return false;
  const float* e = e_full.data();  // first H floats are the token embedding

  // e_n = RMSNorm(e ; pre_fc_norm_embedding[H])
  std::vector<float> e_norm(H, 0.0f);
  RmsNorm(e, H, mtp_pre_fc_norm_embedding_.data(), eps, e_norm.data());
  // e' = e_n @ fc_embedding^T   [H] (fc_embedding [H,H] row-major [out,in])
  std::vector<float> e_proj(H, 0.0f);
#if defined(__AVX2__)
  for (uint32_t o = 0; o < H; ++o) {
    const float* row = mtp_fc_embedding_.data() + static_cast<size_t>(o) * H;
    e_proj[o] = DotAvx2(e_norm.data(), row, H);
  }
#else
  for (uint32_t o = 0; o < H; ++o) {
    const float* row = mtp_fc_embedding_.data() + static_cast<size_t>(o) * H;
    float acc = 0.0f;
    for (uint32_t i = 0; i < H; ++i) acc += e_norm[i] * row[i];
    e_proj[o] = acc;
  }
#endif

  // h_n = RMSNorm(h ; pre_fc_norm_hidden[hcH]) SINGLE group over all hcH
  std::vector<float> h_norm(hcH, 0.0f);
  RmsNorm(last_hstate.data(), hcH, mtp_pre_fc_norm_hidden_.data(), eps, h_norm.data());

  // R_s = e' + h'_s ; h'_s = h_n[s] @ fc_hidden^T per branch, shared weights.
  std::vector<float> R(hcH, 0.0f);
#if defined(__AVX2__)
  if (hc == 4) {
    // One pass over each fc_hidden row feeds all four branches (shared weights).
    for (uint32_t o = 0; o < H; ++o) {
      const float* row = mtp_fc_hidden_.data() + static_cast<size_t>(o) * H;
      __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
      __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
      uint32_t i = 0;
      for (; i + 8 <= H; i += 8) {
        const __m256 w = _mm256_loadu_ps(row + i);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(h_norm.data() + 0 * H + i), w, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(h_norm.data() + 1 * H + i), w, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(h_norm.data() + 2 * H + i), w, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(h_norm.data() + 3 * H + i), w, a3);
      }
      float v0 = Hsum256(a0), v1 = Hsum256(a1), v2 = Hsum256(a2), v3 = Hsum256(a3);
      for (; i < H; ++i) {
        const float w = row[i];
        v0 += h_norm[0 * H + i] * w;
        v1 += h_norm[1 * H + i] * w;
        v2 += h_norm[2 * H + i] * w;
        v3 += h_norm[3 * H + i] * w;
      }
      R[0 * H + o] = e_proj[o] + v0;
      R[1 * H + o] = e_proj[o] + v1;
      R[2 * H + o] = e_proj[o] + v2;
      R[3 * H + o] = e_proj[o] + v3;
    }
  } else
#endif
  {
    for (uint32_t s = 0; s < hc; ++s) {
      const float* hs = h_norm.data() + static_cast<size_t>(s) * H;
      float* rs = R.data() + static_cast<size_t>(s) * H;
      for (uint32_t o = 0; o < H; ++o) {
        const float* row = mtp_fc_hidden_.data() + static_cast<size_t>(o) * H;
        float acc = 0.0f;
        for (uint32_t i = 0; i < H; ++i) acc += hs[i] * row[i];
        rs[o] = e_proj[o] + acc;  // per-branch broadcast sum
      }
    }
  }

  // ---- MTP QSA layer (LayerType::IndexedAttention), own KV cache -----------
  mtp_profile_.fusion_ms += NowMs() - fuse0;
  const double layer0 = NowMs();
  mtp_runner_->UploadHyper(R);
  dx_.BeginList();
  mtp_runner_->EmitDenseAndRouter(pos);
  dx_.SubmitAndWait();
  RoutingInfo ri = mtp_runner_->ReadRouting();
  if (mtp_routing_obs_) {
    mtp_routing_obs_(sp_.num_hidden_layers, pos, ri.top_idx, ri.top_w);
  }
  mtp_runner_->BeginExpertPass(ri);
  dx_.BeginList();
  mtp_runner_->EmitExpertPass();
  dx_.SubmitAndWait();
  mtp_runner_->WaitExperts();
  dx_.BeginList();
  mtp_runner_->EmitResidualCombine(true);
  dx_.SubmitAndWait();
  if (out_hstate) *out_hstate = mtp_runner_->ReadHyper();
  mtp_profile_.layer_ms += NowMs() - layer0;
  ++mtp_profile_.steps;
  return true;
}

bool GraphModel::PrimeMtp(uint32_t pos) {
  if (!ready_ || !has_mtp_ || !mtp_runner_) return false;
  const uint32_t have = static_cast<uint32_t>(cached_ids_.size());
  if (pos > have) return false;
  if (pos <= mtp_filled_) return true;  // already primed through pos-1
  // Need main-model hstates for positions [0, pos-1].
  if (mtp_hstate_hist_.size() < pos) return false;
  for (uint32_t j = mtp_filled_; j < pos; ++j) {
    if (j >= have) return false;
    if (mtp_hstate_hist_[j - 1].empty() || mtp_hstate_hist_[j - 1].size() < sp_.hc_hidden_size()) {
      return false;
    }
    // MTP input at position j is (hidden of j-1, token at j) — sglang forward
    // receives the shifted token ids with the previous positions' hidden states.
    if (!MtpStep(mtp_hstate_hist_[j - 1], cached_ids_[j], j, nullptr)) return false;
  }
  mtp_filled_ = pos;
  return true;
}

std::vector<float> GraphModel::DraftLogits(const std::vector<float>& last_hstate,
                                           uint32_t next_token_id, uint32_t pos, std::vector<float>* out_hstate) {
  if (!ready_ || !has_mtp_ || !mtp_runner_) return {};

  const uint32_t H = sp_.hidden_size;
  const uint32_t hc = sp_.hc_count;
  const uint32_t hcH = sp_.hc_hidden_size();
  const uint32_t V = sp_.vocab_size;
  const uint32_t lowrank = sp_.hc_lowrank;
  const float eps = sp_.rms_norm_eps;

  if (mtp_mixer_hc_norm_.size() < hcH ||
      mtp_mixer_down_.size() < static_cast<size_t>(lowrank) * hcH ||
      mtp_mixer_up_.size() < static_cast<size_t>(hcH) * lowrank) {
    return {};
  }

  // Prime the draft layer over the prefix so the draft attends to real history
  // (Part A.3). If history is unavailable the draft still runs, but its KV is
  // missing prefix slots and acceptance is not meaningful.
  const double prime0 = NowMs();
  PrimeMtp(pos);
  mtp_profile_.prime_ms += NowMs() - prime0;

  std::vector<float> mtp_hstate;
  if (!MtpStep(last_hstate, next_token_id, pos, &mtp_hstate)) return {};
  if (out_hstate) *out_hstate = mtp_hstate;
  if (pos + 1u > mtp_filled_) mtp_filled_ = pos + 1u;  // slot pos is now written

  // ---- MTP final mixer (identical math to Logits, mtp_mixer_*) -------------
  const double mix0 = NowMs();
  const size_t hcHn = mtp_hstate.size() < hcH ? mtp_hstate.size() : hcH;
  std::vector<float> hn(hcH, 0.0f);
  for (uint32_t base = 0; base + H <= hcHn; base += H) {
    float ss = 0.0f;
    for (uint32_t d = 0; d < H; ++d) ss += mtp_hstate[base + d] * mtp_hstate[base + d];
    const float inv_n = 1.0f / std::sqrt(ss / static_cast<float>(H) + eps);
    for (uint32_t d = 0; d < H; ++d) {
      hn[base + d] =
          mtp_hstate[base + d] * inv_n * (1.0f + mtp_mixer_hc_norm_[base + d]);
    }
  }
  // low[r] = silu((mtp_mixer_down_ @ hn)[r] / hc)   [lowrank]
  std::vector<float> low(lowrank, 0.0f);
  for (uint32_t r = 0; r < lowrank; ++r) {
    const float* row = mtp_mixer_down_.data() + static_cast<size_t>(r) * hcH;
#if defined(__AVX2__)
    float acc = DotAvx2(row, hn.data(), hcH);
#else
    float acc = 0.0f;
    for (uint32_t i = 0; i < hcH; ++i) acc += row[i] * hn[i];
#endif
    low[r] = acc / static_cast<float>(hc);
    low[r] = low[r] / (1.0f + std::exp(-low[r]));  // silu
  }
  // gate[i] = sigmoid((mtp_mixer_up_ @ low)[i])    [hcH]
  std::vector<float> gate(hcH, 0.0f);
  for (uint32_t r = 0; r < hcH; ++r) {
    const float* row = mtp_mixer_up_.data() + static_cast<size_t>(r) * lowrank;
#if defined(__AVX2__)
    const float acc = DotAvx2(row, low.data(), lowrank);
#else
    float acc = 0.0f;
    for (uint32_t i = 0; i < lowrank; ++i) acc += row[i] * low[i];
#endif
    gate[r] = 1.0f / (1.0f + std::exp(-acc));
  }
  // h[d] = mean_s gate[s*H+d] * hn[s*H+d]          [H]
  std::vector<float> h(H, 0.0f);
  for (uint32_t d = 0; d < H; ++d) {
    float acc = 0.0f;
    for (uint32_t b = 0; b < hc; ++b) acc += gate[b * H + d] * hn[b * H + d];
    h[d] = acc / static_cast<float>(hc);
  }

  // ---- Logits via shared lm_head (GEMV into b_final_ -> b_logits_) ---------
  mtp_profile_.mixer_ms += NowMs() - mix0;
  const double logit0 = NowMs();
  dx_.UploadImmediate(b_final_, h.data(), H * 4ull);
  const auto& mv = pkg_globals_.gpu_views.at("lm_head.weight");
  ID3D12PipelineState* pso = (mv.q == QuantType::F32)    ? dx_.pso_gemv_f32.Get()
                           : (mv.q == QuantType::Q8_G32) ? dx_.pso_gemv_q8.Get()
                           : (mv.q == QuantType::Q4_G32) ? dx_.pso_gemv_q4.Get()
                                                         : dx_.pso_gemv_q3.Get();
  dx_.BeginList();
  dx_.list->SetPipelineState(pso);
  uint32_t c[4] = {mv.rows, mv.cols, mv.cols / 32u, 0u};
  dx_.list->SetComputeRoot32BitConstants(0, 4, c, 0);
  dx_.list->SetComputeRootShaderResourceView(1, mv.w_va);
  dx_.list->SetComputeRootShaderResourceView(2, (mv.q == QuantType::F32) ? mv.w_va : mv.s_va);
  dx_.list->SetComputeRootShaderResourceView(3, b_final_.va);
  dx_.list->SetComputeRootUnorderedAccessView(9, b_logits_.va);
  dx_.list->Dispatch((mv.rows + 31u) / 32u, 1, 1);
  dx_.SubmitAndWait();
  std::vector<float> logits(V, 0.0f);
  dx_.ReadbackImmediate(b_logits_, logits.data(), V * 4ull);
  mtp_profile_.logits_ms += NowMs() - logit0;
  ++mtp_profile_.drafts;
  return logits;
}

uint32_t GraphModel::DraftToken(const std::vector<float>& last_hstate, uint32_t next_token_id,
                                uint32_t pos, std::vector<float>* out_hstate) {
  std::vector<float> logits = DraftLogits(last_hstate, next_token_id, pos, out_hstate);
  if (logits.empty()) return 0u;
  const auto it = std::max_element(logits.begin(), logits.end());
  return static_cast<uint32_t>(it - logits.begin());
}

// --- Speculative KV / GDN rollback (Part B) ---------------------------------

void GraphModel::EnsureCheckpointSlot() { EnsureCheckpointSlot(checkpoint_slot_); }

void GraphModel::EnsureCheckpointSlot(SpeculativeCheckpoint& slot) {
  uint32_t n_gdn = 0;
  for (const auto& r : runners_)
    if (r->ltype == LayerType::LinearAttention) ++n_gdn;
  if (slot.gpu_layers.size() != n_gdn) slot.gpu_layers.resize(n_gdn);
  uint32_t gi = 0;
  for (const auto& r : runners_) {
    if (r->ltype != LayerType::LinearAttention) continue;
    const uint64_t bytes = r->GdnSnapshotBytes();
    GpuBuffer& b = slot.gpu_layers[gi++];
    if (!b.res || b.size < bytes) {
      // D3D12_HEAP_TYPE_DEFAULT + no UAV flag; used only as COPY_DEST/COPY_SOURCE.
      // Kept in D3D12_RESOURCE_STATE_COPY_DEST for the whole checkpoint lifetime.
      b = dx_.CreateBuffer(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE,
                           D3D12_RESOURCE_STATE_COPY_DEST);
    }
  }
}

GraphModel::SpeculativeCheckpoint GraphModel::SnapshotSpeculativeState() {
  SpeculativeCheckpoint ck;
  // Drain order (blueprint B.3.2): no open list; CPU worker idle; WaitIdle.
  dx_.WaitIdle();
  cpu_.WaitBatch();
  ck.pos = static_cast<uint32_t>(cached_ids_.size());
  ck.cached_ids = cached_ids_;
  ck.cached_ple_ctx = cached_ple_ctx_;
  if (has_ple_) ck.ple_conv_state = ple_layer_.SnapshotConvState();
  ck.layers.resize(runners_.size());
  for (size_t li = 0; li < runners_.size(); ++li)
    ck.layers[li] = runners_[li]->SnapshotState();  // readback + WaitIdle inside
  ck.gpu_resident = false;
  dx_.WaitIdle();
  return ck;
}

void GraphModel::SnapshotSpeculativeStateInto(SpeculativeCheckpoint& slot) {
  // GPU-resident zero-copy variant (no host bytes for GDN; +same VRAM slot).
  dx_.WaitIdle();
  cpu_.WaitBatch();
  slot.pos = static_cast<uint32_t>(cached_ids_.size());
  slot.cached_ids = cached_ids_;
  slot.cached_ple_ctx = cached_ple_ctx_;
  if (has_ple_) slot.ple_conv_state = ple_layer_.SnapshotConvState();
  slot.layers.clear();
  slot.gpu_resident = true;
  EnsureCheckpointSlot(slot);
  uint32_t gi = 0;
  for (const auto& r : runners_) {
    if (r->ltype != LayerType::LinearAttention) continue;
    r->SnapshotStateTo(slot.gpu_layers[gi++]);  // GPU->GPU CopyBufferRegion; WaitIdle inside
  }
  dx_.WaitIdle();
}

void GraphModel::RollbackSpeculativeState(const SpeculativeCheckpoint& ckpt) {
  // Restore order (blueprint B.3.2): WaitIdle; no ResetState; no scratch clear.
  dx_.WaitIdle();
  cpu_.WaitBatch();
  const uint32_t N = ckpt.pos;
  uint32_t gi = 0;
  for (size_t li = 0; li < runners_.size(); ++li) {
    TaylormadeLayerRunner* r = runners_[li].get();
    r->Truncate(N);  // QSA: shrink seq_len + clear stale tail; GDN no-op
    if (r->ltype == LayerType::LinearAttention) {
      if (ckpt.gpu_resident) {
        if (gi < ckpt.gpu_layers.size()) r->RestoreStateFrom(ckpt.gpu_layers[gi]);
      } else if (li < ckpt.layers.size()) {
        r->RestoreState(ckpt.layers[li]);
      }
      ++gi;
    }
  }
  cached_ids_ = ckpt.cached_ids;                       // len N
  if (cached_ids_.size() > N) cached_ids_.resize(N);   // safety clamp
  if (has_ple_) {
    ple_layer_.RestoreConvState(ckpt.ple_conv_state);  // PLE conv1d host state
    cached_ple_ctx_ = ckpt.cached_ple_ctx;             // rolling n-gram context
  }
  dx_.WaitIdle();
}

void GraphModel::Truncate(uint32_t pos) {
  // QSA-only truncation; does NOT restore GDN/PLE. cached_ids_.resize(min).
  dx_.WaitIdle();
  cpu_.WaitBatch();
  for (auto& r : runners_) r->Truncate(pos);
  if (has_mtp_ && mtp_runner_) mtp_runner_->Truncate(pos);  // MTP QSA rolls back too
  if (cached_ids_.size() > pos) cached_ids_.resize(pos);
}

bool GraphModel::ReadbackAll(std::vector<uint8_t>& out) {
  dx_.WaitIdle();
  cpu_.WaitBatch();
  out.clear();
  auto append = [&](const void* p, size_t n) {
    if (n == 0) return;
    const uint8_t* b = static_cast<const uint8_t*>(p);
    out.insert(out.end(), b, b + n);
  };
  auto rb_gpu = [&](const GpuBuffer& g) -> bool {
    if (!g.res || g.size == 0) return true;
    std::vector<uint8_t> tmp(static_cast<size_t>(g.size));
    if (!dx_.ReadbackImmediate(g, tmp.data(), g.size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
      return false;
    append(tmp.data(), tmp.size());
    return true;
  };
  for (const auto& rp : runners_) {
    const TaylormadeLayerRunner* r = rp.get();
    if (r->ltype == LayerType::LinearAttention) {
      if (!rb_gpu(r->gdn_s)) return false;
      if (!rb_gpu(r->conv_state)) return false;
    } else {
      if (!rb_gpu(r->k_cache)) return false;
      if (!rb_gpu(r->v_cache)) return false;
      if (!rb_gpu(r->idx_k_raw)) return false;
      if (!rb_gpu(r->vis_mask)) return false;  // read as raw u32 bytes
    }
  }
  if (has_ple_) {
    const std::vector<float> ple_conv = ple_layer_.SnapshotConvState();
    append(ple_conv.data(), ple_conv.size() * sizeof(float));
    append(cached_ple_ctx_.data(), cached_ple_ctx_.size() * sizeof(uint32_t));
  }
  append(cached_ids_.data(), cached_ids_.size() * sizeof(uint32_t));
  dx_.WaitIdle();
  return true;
}

}  // namespace tmade
