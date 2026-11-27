#include "serve/graph_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>

namespace tmade {
namespace {

namespace fs = std::filesystem;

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

GraphModel::~GraphModel() = default;

bool GraphModel::Init(const Config& cfg, std::string& err) {
  cfg_ = cfg;
  name_ = cfg.name;

  if (!dx_.Init(4096ull * 1024 * 1024, err)) return false;
  if (!LoadModelSpec(cfg.spec_path, sp_, err)) return false;

  const uint32_t H = sp_.hidden_size;
  const uint32_t hcH = sp_.hc_hidden_size();
  const uint32_t V = sp_.vocab_size;

  std::mt19937 grng(static_cast<uint32_t>(cfg.seed));
  std::normal_distribution<float> edist(0.0f, 0.05f);
  embed_.assign(static_cast<size_t>(V) * H, 0.0f);
  for (auto& v : embed_) v = edist(grng);
  final_norm_.assign(H, 1.0f);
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
  globals.push_back(QuantizeMatrix("embed.weight", embed_.data(), V, H, QuantType::Q8_G32));
  globals.push_back(QuantizeMatrix("final_norm.weight", final_norm_.data(), 1, H, QuantType::F32));
  globals.push_back(QuantizeMatrix("lm_head.weight", lmhead.data(), V, H, QuantType::Q8_G32));
  globals.push_back(QuantizeMatrix("hyper_connection_mixer.hc_norm.weight", mixer_hc_norm_.data(), 1,
                                   hcH, QuantType::F32));
  globals.push_back(QuantizeMatrix("hyper_connection_mixer.input_mix_weight_down.weight",
                                   mixer_down_.data(), sp_.hc_lowrank, hcH, QuantType::Q8_G32));
  globals.push_back(QuantizeMatrix("hyper_connection_mixer.input_mix_weight_up.weight",
                                   mixer_up_.data(), hcH, sp_.hc_lowrank, QuantType::Q8_G32));

  fs::create_directories(cfg.workdir);
  const std::string gpath = cfg.workdir + "/globals.n22";
  if (!WriteN22File(gpath, sp_.spec_sha256, globals, err)) return false;
  if (!LoadN22File(gpath, pkg_globals_.n22, err)) return false;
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
    if (!run->Init(&dx_, &cpu_, sp_, sp_.layer_types[li], pkg.get(), all_exps, 64u)) return false;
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

  ready_ = true;
  return true;
}

std::vector<float> GraphModel::EmbedRow(uint32_t id) const {
  const uint32_t H = sp_.hidden_size;
  const uint32_t hcH = sp_.hc_hidden_size();
  id = std::min(id, sp_.vocab_size - 1);
  std::vector<float> h(hcH, 0.0f);
  for (uint32_t c = 0; c < sp_.hc_count; ++c) {
    for (uint32_t d = 0; d < H; ++d) h[c * H + d] = embed_[static_cast<size_t>(id) * H + d];
  }
  return h;
}

std::vector<float> GraphModel::ForwardHidden(const std::vector<uint32_t>& ids) {
  for (auto& r : runners_) r->ResetState();
  std::vector<float> hstate = EmbedRow(ids.empty() ? 0u : ids[0]);
  uint32_t pos = 0;
  for (size_t i = 0; i < ids.size(); ++i) {
    if (i > 0) hstate = EmbedRow(ids[i]);
    pos = static_cast<uint32_t>(i);
    for (auto& run : runners_) {
      TaylormadeLayerRunner* r = run.get();
      r->UploadHyper(hstate);
      dx_.BeginList(); r->EmitDenseAndRouter(pos); dx_.SubmitAndWait();
      RoutingInfo ri = r->ReadRouting();
      r->BeginExpertPass(ri);
      dx_.BeginList(); r->EmitExpertPass(); dx_.SubmitAndWait(); r->WaitExperts();
      dx_.BeginList(); r->EmitResidualCombine(true); dx_.SubmitAndWait();
      hstate = r->ReadHyper();
    }
  }
  return hstate;
}

std::vector<float> GraphModel::Logits(const std::vector<uint32_t>& ids) {
  const uint32_t H = sp_.hidden_size;
  const uint32_t V = sp_.vocab_size;
  const uint32_t hcH = sp_.hc_hidden_size();
  std::vector<float> out(V, 0.0f);
  if (!ready_) return out;

  std::vector<float> hstate = ForwardHidden(ids);

  // Global hyper-connection mixer (Qwen4ExpTextGatedResidual, use_combine=False):
  // grouped RMSNorm, low-rank gate, then a mean over the four branches. Using
  // branch 0 alone would not be the model.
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

  double sq = 0.0;
  for (float v : h) sq += static_cast<double>(v) * v;
  float inv = static_cast<float>(1.0 / std::sqrt(sq / H + sp_.rms_norm_eps));
  for (uint32_t d = 0; d < H; ++d) h[d] = h[d] * inv * (1.0f + final_norm_[d]);
  dx_.UploadImmediate(b_final_, h.data(), H * 4ull);

  const auto& mv = pkg_globals_.gpu_views.at("lm_head.weight");
  dx_.BeginList();
  dx_.list->SetPipelineState(dx_.pso_gemv_q8.Get());
  uint32_t c[4] = {mv.rows, mv.cols, mv.cols / 32u, 0u};
  dx_.list->SetComputeRoot32BitConstants(0, 4, c, 0);
  dx_.list->SetComputeRootShaderResourceView(1, mv.w_va);
  dx_.list->SetComputeRootShaderResourceView(2, mv.s_va);
  dx_.list->SetComputeRootShaderResourceView(3, b_final_.va);
  dx_.list->SetComputeRootUnorderedAccessView(9, b_logits_.va);
  dx_.list->Dispatch((mv.rows + 31u) / 32u, 1, 1);
  dx_.SubmitAndWait();
  dx_.ReadbackImmediate(b_logits_, out.data(), V * 4ull);
  return out;
}

}  // namespace tmade
