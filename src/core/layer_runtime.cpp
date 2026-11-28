// Taylormade shared layer runtime implementation.
// Bodies moved from src/bench/m2_layer_verify.cpp (M2) without changing kernel
// order, constants, or barrier placement. M2 re-run is the regression gate.

#include "core/layer_runtime.h"

#include "core/qsa_limits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

namespace tmade {
namespace {

// Stage-level GPU timing is opt-in: it adds a timestamp query per boundary and
// is only useful in the profiling harness.
bool StageProfileOn() {
  static const bool on = std::getenv("TM_PROFILE_STAGES") != nullptr;
  return on;
}

template <typename MapT>
const auto& MustFind(const MapT& m, const std::string& k, const char* ctx) {
  auto it = m.find(k);
  if (it == m.end()) throw std::runtime_error(std::string(ctx) + ": missing key '" + k + "'");
  return it->second;
}

}  // namespace

const TensorData& LayerWeightsRaw::Get(const std::string& suffix) const {
  auto it = tensors.find(suffix);
  if (it == tensors.end()) {
    fprintf(stderr, "FATAL: Missing tensor suffix '%s'\n", suffix.c_str());
    std::exit(2);
  }
  return it->second;
}

bool LoadTmfxFixture(const std::string& path, uint32_t layer_idx, LayerWeightsRaw& out,
                     std::string& err) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) { err = "Cannot open fixture: " + path; return false; }
  char magic[4]{};
  ifs.read(magic, 4);
  if (std::memcmp(magic, "TMFX", 4) != 0) { err = "Bad TMFX magic in " + path; return false; }
  uint32_t count = 0;
  ifs.read(reinterpret_cast<char*>(&count), 4);
  std::string prefix = "model.language_model.layers." + std::to_string(layer_idx) + ".";
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t nlen = 0, ndim = 0, nbytes = 0;
    ifs.read(reinterpret_cast<char*>(&nlen), 4);
    std::string full_name(nlen, '\0');
    ifs.read(full_name.data(), nlen);
    ifs.read(reinterpret_cast<char*>(&ndim), 4);
    std::vector<uint32_t> shape(ndim);
    ifs.read(reinterpret_cast<char*>(shape.data()), ndim * 4);
    ifs.read(reinterpret_cast<char*>(&nbytes), 4);
    std::vector<uint16_t> bf16(nbytes / 2);
    ifs.read(reinterpret_cast<char*>(bf16.data()), nbytes);

    TensorData td;
    if (full_name.rfind(prefix, 0) == 0) td.name = full_name.substr(prefix.size());
    else td.name = full_name;
    if (ndim == 1) { td.rows = 1; td.cols = shape[0]; }
    else if (ndim == 2) { td.rows = shape[0]; td.cols = shape[1]; }
    else if (ndim == 3) { td.rows = shape[0]; td.cols = shape[1] * shape[2]; }  // conv1d [C, 1, K]
    td.f32.resize(bf16.size());
    for (size_t j = 0; j < bf16.size(); ++j) td.f32[j] = Bf16ToF32(bf16[j]);
    out.tensors.emplace(td.name, std::move(td));
  }
  return static_cast<bool>(ifs);
}

bool BuildAndUploadLayer(Dx12Context& dx, const ModelSpec& sp, LayerType ltype,
                         const LayerWeightsRaw& raw, const std::vector<uint32_t>& expert_ids,
                         uint32_t num_hot_gpu_experts, const std::string& n22_path,
                         PackedLayerPackage& out, double& max_pack_rms_err, std::string& err,
                         bool force_all_q8) {
  std::vector<QuantizedTensor> qts;
  max_pack_rms_err = 0.0;
  out.dequant_raw.tensors.clear();

  auto pack_one = [&](const std::string& name, QuantType q) {
    const auto& td = raw.Get(name);
    QuantizedTensor qt = QuantizeMatrix(name, td.f32.data(), td.rows, td.cols, q);
    std::vector<float> dq = DequantizeMatrix(qt);
    double diff2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < td.f32.size(); ++i) {
      double d = static_cast<double>(dq[i]) - static_cast<double>(td.f32[i]);
      diff2 += d * d;
      ref2 += static_cast<double>(td.f32[i]) * td.f32[i];
    }
    if (ref2 > 1e-12) max_pack_rms_err = std::max(max_pack_rms_err, std::sqrt(diff2 / ref2));
    TensorData dq_td;
    dq_td.name = name; dq_td.rows = td.rows; dq_td.cols = td.cols; dq_td.f32 = std::move(dq);
    out.dequant_raw.tensors.emplace(name, std::move(dq_td));
    qts.push_back(std::move(qt));
  };

  for (const char* p : {"attn_hyper_connection", "mlp_hyper_connection"}) {
    std::string spfx(p);
    pack_one(spfx + ".hc_norm.weight", sp.quant_policy.norm_quant);
    pack_one(spfx + ".input_mix_weight_down.weight", sp.quant_policy.dense_quant);
    pack_one(spfx + ".input_mix_weight_up.weight", sp.quant_policy.dense_quant);
    pack_one(spfx + ".block_inject_weight.weight", sp.quant_policy.router_gate_quant);
  }

  if (ltype == LayerType::LinearAttention) {
    pack_one("linear_attn.in_proj_qkv.weight", sp.quant_policy.dense_quant);
    pack_one("linear_attn.in_proj_z.weight", sp.quant_policy.dense_quant);
    pack_one("linear_attn.in_proj_b.weight", sp.quant_policy.dense_quant);
    pack_one("linear_attn.in_proj_a.weight", sp.quant_policy.dense_quant);
    pack_one("linear_attn.conv1d.weight", sp.quant_policy.norm_quant);
    pack_one("linear_attn.A_log", sp.quant_policy.norm_quant);
    pack_one("linear_attn.dt_bias", sp.quant_policy.norm_quant);
    pack_one("linear_attn.norm.weight", sp.quant_policy.norm_quant);
    pack_one("linear_attn.out_proj.weight", sp.quant_policy.dense_quant);
  } else {
    pack_one("self_attn.q_proj.weight", sp.quant_policy.dense_quant);
    pack_one("self_attn.k_proj.weight", sp.quant_policy.dense_quant);
    pack_one("self_attn.v_proj.weight", sp.quant_policy.dense_quant);
    pack_one("self_attn.o_proj.weight", sp.quant_policy.dense_quant);
    pack_one("self_attn.q_norm.weight", sp.quant_policy.norm_quant);
    pack_one("self_attn.k_norm.weight", sp.quant_policy.norm_quant);
    pack_one("self_attn.indexer.index_qk_proj.weight", sp.quant_policy.dense_quant);
    pack_one("self_attn.indexer.q_layernorm.weight", sp.quant_policy.norm_quant);
    pack_one("self_attn.indexer.k_layernorm.weight", sp.quant_policy.norm_quant);
  }

  pack_one("mlp.gate.weight", sp.quant_policy.router_gate_quant);
  pack_one("mlp.shared_expert.gate_proj.weight", sp.quant_policy.dense_quant);
  pack_one("mlp.shared_expert.up_proj.weight", sp.quant_policy.dense_quant);
  pack_one("mlp.shared_expert.down_proj.weight", sp.quant_policy.dense_quant);
  pack_one("mlp.shared_expert_gate.weight", sp.quant_policy.router_gate_quant);

  // Experts: force_all_q8 -> near-lossless Q8_G32 reference; else D1=Option B
  // (first hot+warm 80% Q4_G32, cold 20% Q3_G32).
  for (size_t i = 0; i < expert_ids.size(); ++i) {
    uint32_t e = expert_ids[i];
    QuantType eq = QuantType::Q8_G32;
    if (!force_all_q8) {
      eq = (i < num_hot_gpu_experts) ? sp.quant_policy.hot_expert_quant
         : (i < (expert_ids.size() * 4u) / 5u) ? sp.quant_policy.hot_expert_quant
         : sp.quant_policy.cold_expert_quant;
    }
    pack_one("mlp.experts.gate_up_proj." + std::to_string(e), eq);
    pack_one("mlp.experts.down_proj." + std::to_string(e), eq);
  }

  const uint32_t layer_flags =
      (expert_ids.size() == sp.num_experts) ? kN22FlagComplete : 0u;
  if (!WriteN22File(n22_path, sp.spec_sha256, qts, err, layer_flags)) return false;
  if (!LoadN22File(n22_path, out.n22, err)) return false;

  uint64_t data_base = out.n22.header.data_offset;
  uint64_t total_vram_bytes = out.n22.blob.size() - data_base;
  out.vram_weights = dx.CreateBuffer(total_vram_bytes, D3D12_HEAP_TYPE_DEFAULT,
                                     D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
  if (!out.vram_weights.res) { err = "Failed to allocate VRAM weight buffer"; return false; }
  if (!dx.UploadImmediate(out.vram_weights, out.n22.blob.data() + data_base, total_vram_bytes)) {
    err = "UploadImmediate failed";
    return false;
  }

  out.gpu_views.clear();
  out.cpu_views.clear();
  for (const auto& e : out.n22.entries) {
    uint64_t rel = e.file_offset - data_base;
    GpuMatrixView gv{};
    gv.w_va = out.vram_weights.va + rel;
    gv.s_va = out.vram_weights.va + rel + e.scales_offset;
    gv.rows = e.rows;
    gv.cols = e.cols;
    gv.q = static_cast<QuantType>(e.quant_type);
    out.gpu_views.emplace(e.name, gv);

    CpuMatrixView cv{};
    cv.w = out.n22.WeightsPtr(e);
    cv.s = out.n22.ScalesPtr(e);
    cv.rows = e.rows;
    cv.cols = e.cols;
    cv.q = static_cast<QuantType>(e.quant_type);
    out.cpu_views.emplace(e.name, cv);
  }
  return true;
}

bool LoadPackedLayerFromN22(Dx12Context& dx, const ModelSpec& sp, const std::string& n22_path,
                            const std::vector<uint32_t>& hot_gpu_experts, PackedLayerPackage& out,
                            std::string& err, bool require_complete) {
  out = PackedLayerPackage{};
  // Mapped, not copied. A heap copy of every layer was ~73 GB of dirty memory at Q4 that
  // the OS could not reclaim without paging; a read-only map costs address space only and
  // its clean pages are dropped for free, so only the working set stays resident.
  if (!MapN22File(n22_path, out.n22, err, require_complete)) {
    return false;
  }
  if (!sp.spec_sha256.empty() &&
      std::strncmp(out.n22.header.spec_sha256, sp.spec_sha256.c_str(),
                   std::min<size_t>(64, sp.spec_sha256.size())) != 0) {
    std::fprintf(stderr, "[layer_load] WARN: %s spec_sha256 differs from current ModelSpec\n",
                 n22_path.c_str());
  }

  std::unordered_map<uint32_t, bool> hot_set;
  for (uint32_t id : hot_gpu_experts) hot_set[id] = true;

  auto is_expert_record = [](const std::string& name, uint32_t& expert_id) -> bool {
    const char* pfx1 = "mlp.experts.gate_up_proj.";
    const char* pfx2 = "mlp.experts.down_proj.";
    size_t pos = 0;
    if (name.rfind(pfx1, 0) == 0) pos = std::strlen(pfx1);
    else if (name.rfind(pfx2, 0) == 0) pos = std::strlen(pfx2);
    else return false;
    if (pos >= name.size()) return false;
    char* endp = nullptr;
    unsigned long v = std::strtoul(name.c_str() + pos, &endp, 10);
    if (endp == name.c_str() + pos || *endp != '\0') return false;
    expert_id = static_cast<uint32_t>(v);
    return true;
  };

  std::vector<const N22RecordEntry*> vram_entries;
  uint64_t total_vram_bytes = 0;
  for (const auto& e : out.n22.entries) {
    const std::string name(e.name, strnlen(e.name, sizeof(e.name)));
    // Populate CPU views for all non-I64 tensors (experts live in DDR4 RAM).
    if (static_cast<QuantType>(e.quant_type) != QuantType::I64) {
      CpuMatrixView cv{};
      cv.w = out.n22.WeightsPtr(e);
      cv.s = out.n22.ScalesPtr(e);
      cv.rows = e.rows;
      cv.cols = e.cols;
      cv.q = static_cast<QuantType>(e.quant_type);
      out.cpu_views.emplace(name, cv);
    }

    // PLE weights & I64 constants stay host-side; only dense/router/shared/HC and
    // designated hot experts upload to VRAM.
    if (name.rfind("ple.", 0) == 0) continue;
    uint32_t exp_id = 0;
    if (is_expert_record(name, exp_id) && hot_set.count(exp_id) == 0) continue;

    vram_entries.push_back(&e);
    total_vram_bytes += e.record_bytes;
  }

  if (total_vram_bytes > 0) {
    std::vector<uint8_t> vram_stage(static_cast<size_t>(total_vram_bytes), 0u);
    uint64_t cursor = 0;
    for (const N22RecordEntry* e : vram_entries) {
      std::memcpy(vram_stage.data() + cursor, out.n22.blob.data() + e->file_offset,
                  static_cast<size_t>(e->record_bytes));
      cursor += e->record_bytes;
    }

    out.vram_weights = dx.CreateBuffer(total_vram_bytes, D3D12_HEAP_TYPE_DEFAULT,
                                       D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    if (!out.vram_weights.res) {
      err = "Failed to allocate VRAM weight buffer for " + n22_path;
      return false;
    }
    if (!dx.UploadImmediate(out.vram_weights, vram_stage.data(), total_vram_bytes)) {
      err = "UploadImmediate failed for " + n22_path;
      return false;
    }

    cursor = 0;
    for (const N22RecordEntry* e : vram_entries) {
      const std::string name(e->name, strnlen(e->name, sizeof(e->name)));
      GpuMatrixView gv{};
      gv.w_va = out.vram_weights.va + cursor;
      gv.s_va = out.vram_weights.va + cursor + e->scales_offset;
      gv.rows = e->rows;
      gv.cols = e->cols;
      gv.q = static_cast<QuantType>(e->quant_type);
      out.gpu_views.emplace(name, gv);
      cursor += e->record_bytes;
    }
  }
  return true;
}

bool TaylormadeLayerRunner::Init(Dx12Context* d, CpuAvx2Worker* c, const ModelSpec& s,
                                 LayerType lt, const PackedLayerPackage* p,
                                 const std::vector<uint32_t>& hot_gpu_ids, uint32_t max_seq) {
  dx = d; cpu = c; sp = s; ltype = lt; pkg = p;
  // max_seq sizes the KV/vis buffers and is bounded above by the shader's LDS capacity.
  if (max_seq == 0 || max_seq > kN22QsaMaxSeq) {
    std::fprintf(stderr, "[layer] invalid max_seq %u (must be 1..%u)\n", max_seq,
                 kN22QsaMaxSeq);
    return false;
  }
  if (sp.num_experts == 0 || sp.num_experts > kN22MoeMaxExperts) {
    std::fprintf(stderr, "[layer] invalid num_experts %u (must be 1..%u)\n", sp.num_experts,
                 kN22MoeMaxExperts);
    return false;
  }
  if (lt == LayerType::IndexedAttention) {
    if (sp.head_dim == 0 || sp.head_dim > kN22QsaMaxHeadDim) {
      std::fprintf(stderr, "[layer] invalid head_dim %u (must be 1..%u)\n", sp.head_dim,
                   kN22QsaMaxHeadDim);
      return false;
    }
    if (sp.indexer_head_dim == 0 || sp.indexer_head_dim > kN22QsaMaxIndexerHeadDim) {
      std::fprintf(stderr, "[layer] invalid indexer_head_dim %u (must be 1..%u)\n",
                   sp.indexer_head_dim, kN22QsaMaxIndexerHeadDim);
      return false;
    }
    if (static_cast<uint64_t>(sp.indexer_n_heads) * sp.indexer_head_dim >
        kN22QsaIndexerFloats) {
      std::fprintf(stderr,
                   "[layer] indexer floats %llu exceeds shader LDS capacity (%u)\n",
                   static_cast<unsigned long long>(sp.indexer_n_heads) * sp.indexer_head_dim,
                   kN22QsaIndexerFloats);
      return false;
    }
  }
  for (uint32_t id : hot_gpu_ids) is_gpu_expert[id] = true;

  auto mk = [&](uint64_t elems, uint64_t elem_sz = 4, bool uav = true) {
    return dx->CreateBuffer(elems * elem_sz, D3D12_HEAP_TYPE_DEFAULT,
                            uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                                : D3D12_RESOURCE_FLAG_NONE,
                            D3D12_RESOURCE_STATE_COMMON);
  };
  uint32_t H = sp.hidden_size, hcH = sp.hc_hidden_size();
  b_hyper = mk(hcH); b_normed = mk(hcH); b_low = mk(sp.hc_lowrank); b_up = mk(hcH);
  b_mixed = mk(H); b_inj_raw = mk(sp.hc_count); b_inj_w = mk(sp.hc_count);
  b_sub_out = mk(H);

  if (ltype == LayerType::LinearAttention) {
    uint32_t cdim = sp.linear_conv_dim(), vdim = sp.linear_val_dim();
    conv_state = mk((sp.linear_conv_kernel_dim - 1u) * cdim);
    gdn_s = mk(sp.linear_num_value_heads * sp.linear_key_head_dim * sp.linear_value_head_dim);
    b_qkv = mk(cdim); b_z = mk(vdim); b_b = mk(sp.linear_num_value_heads);
    b_a = mk(sp.linear_num_value_heads);
    b_conv_out = mk(cdim); b_attn_out = mk(vdim);
  } else {
    k_cache = mk(max_seq * sp.attn_kv_dim());
    v_cache = mk(max_seq * sp.attn_kv_dim());
    idx_k_raw = mk(max_seq * sp.indexer_head_dim);
    vis_mask = mk(max_seq);
    max_seq_ = max_seq;
    b_q_gate = mk(sp.num_attention_heads * 2u * sp.head_dim);
    b_k_raw = mk(sp.attn_kv_dim()); b_v_raw = mk(sp.attn_kv_dim());
    b_idx_qk = mk(sp.indexer_qk_out_dim());
    b_qn = mk(sp.attn_q_dim()); b_gate = mk(sp.attn_q_dim());
    b_iqn = mk(sp.indexer_n_heads * sp.indexer_head_dim);
    b_attn_out = mk(sp.attn_q_dim());
  }

  b_rlogits = mk(sp.num_experts);
  b_top_idx = mk(sp.num_experts_per_tok);
  b_top_w = mk(sp.num_experts_per_tok);
  b_sgate_u = mk(1);
  b_sg = mk(sp.shared_expert_intermediate_size);
  b_su = mk(sp.shared_expert_intermediate_size);
  b_s_act = mk(sp.shared_expert_intermediate_size);
  b_sd = mk(H);
  b_moe_out = mk(H);

  b_gpu_exp_gu = mk(2u * sp.moe_intermediate_size);
  b_gpu_exp_act = mk(sp.moe_intermediate_size);
  b_gpu_exp_out = mk(sp.num_experts_per_tok * H);

  b_cpu_rebar_out = dx->CreateBuffer(H * 4ull, static_cast<D3D12_HEAP_TYPE>(5),
                                     D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
  b_rb_small = dx->CreateBuffer((hcH + H + sp.num_experts_per_tok * 2u) * 4ull,
                                D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                                D3D12_RESOURCE_STATE_COPY_DEST);
  // Persistent staging: the routing weights are 40 B per layer, and UploadImmediate
  // would create a committed resource + fire a full submit/wait every single layer.
  b_top_w_stage = dx->CreateBuffer(sp.num_experts_per_tok * 4ull, D3D12_HEAP_TYPE_UPLOAD,
                                   D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
  return b_cpu_rebar_out.res != nullptr && b_rb_small.res != nullptr &&
         b_top_w_stage.res != nullptr;
}

bool TaylormadeLayerRunner::ReadVisMask(std::vector<uint32_t>& out) {
  if (!vis_mask.res || max_seq_ == 0) {
    out.clear();
    return false;
  }
  out.assign(max_seq_, 0u);
  return dx->ReadbackImmediate(vis_mask, out.data(), static_cast<uint64_t>(max_seq_) * 4ull);
}

void TaylormadeLayerRunner::ResetState() {
  // Drain in-flight work before overwriting persistent state (rollback/I7 invariant).
  dx->WaitIdle();
  if (ltype == LayerType::LinearAttention) {
    std::vector<float> zc(conv_state.size / 4, 0.0f), zs(gdn_s.size / 4, 0.0f);
    dx->UploadImmediate(conv_state, zc.data(), zc.size() * 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    dx->UploadImmediate(gdn_s, zs.data(), zs.size() * 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  } else {
    std::vector<float> zk(k_cache.size / 4, 0.0f), zi(idx_k_raw.size / 4, 0.0f);
    dx->UploadImmediate(k_cache, zk.data(), zk.size() * 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    dx->UploadImmediate(v_cache, zk.data(), zk.size() * 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    dx->UploadImmediate(idx_k_raw, zi.data(), zi.size() * 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    // vis_mask is rollback-relevant too (B.6/B.7): it is recomputed by mode1 for
    // [0,seq_len) each token, but clearing it keeps ResetState + re-prefill clean
    // and makes memcmp-style state comparisons deterministic. Was previously left
    // untouched (harmless only because mode1 clears [0,seq_len) before reads).
    if (vis_mask.res && max_seq_ > 0) {
      std::vector<uint32_t> zm(max_seq_, 0u);
      dx->UploadImmediate(vis_mask, zm.data(), zm.size() * 4ull, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
  }
}

// --- KV / GDN rollback ------------------------------------------------------

uint64_t TaylormadeLayerRunner::GdnSnapshotBytes() const {
  if (ltype != LayerType::LinearAttention) return 0;
  return gdn_s.size + conv_state.size;
}

GdnStepState TaylormadeLayerRunner::SnapshotState() const {
  GdnStepState out;
  if (ltype != LayerType::LinearAttention || !gdn_s.res || !conv_state.res) return out;
  dx->WaitIdle();
  const uint64_t gdn_elems = gdn_s.size / 4ull;
  const uint64_t conv_elems = conv_state.size / 4ull;
  out.gdn_s.resize(gdn_elems);
  out.conv_state.resize(conv_elems);
  // ReadbackImmediate transitions UNORDERED_ACCESS -> COPY_SOURCE -> UNORDERED_ACCESS.
  if (!dx->ReadbackImmediate(gdn_s, out.gdn_s.data(), gdn_elems * 4ull,
                             D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
    return GdnStepState{};
  if (!dx->ReadbackImmediate(conv_state, out.conv_state.data(), conv_elems * 4ull,
                             D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
    return GdnStepState{};
  out.valid = true;
  return out;
}

void TaylormadeLayerRunner::RestoreState(const GdnStepState& s) {
  if (ltype != LayerType::LinearAttention) return;            // QSA: nothing to restore
  if (!gdn_s.res || !conv_state.res) return;
  const uint64_t gdn_bytes = gdn_s.size, conv_bytes = conv_state.size;
  // Size must match the layer's persistent buffers exactly (no partial restore).
  if (s.gdn_s.size() * 4ull != gdn_bytes || s.conv_state.size() * 4ull != conv_bytes) return;
  const uint64_t total_bytes = gdn_bytes + conv_bytes;
  if (total_bytes == 0) return;

  GpuBuffer stg = dx->CreateBuffer(total_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                                   D3D12_RESOURCE_STATE_GENERIC_READ);
  if (!stg.res || !stg.mapped) return;
  auto* dst_bytes = static_cast<uint8_t*>(stg.mapped);
  if (gdn_bytes > 0) std::memcpy(dst_bytes, s.gdn_s.data(), static_cast<size_t>(gdn_bytes));
  if (conv_bytes > 0) {
    std::memcpy(dst_bytes + gdn_bytes, s.conv_state.data(), static_cast<size_t>(conv_bytes));
  }

  dx->WaitIdle();  // no in-flight reads/writes before overwriting
  dx->BeginList();
  dx->Transition(gdn_s, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
  dx->Transition(conv_state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
  if (gdn_bytes > 0) dx->list->CopyBufferRegion(gdn_s.res.Get(), 0, stg.res.Get(), 0, gdn_bytes);
  if (conv_bytes > 0) {
    dx->list->CopyBufferRegion(conv_state.res.Get(), 0, stg.res.Get(), gdn_bytes, conv_bytes);
  }
  dx->Transition(gdn_s, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  dx->Transition(conv_state, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  dx->SubmitAndWait();
}

void TaylormadeLayerRunner::SnapshotStateTo(GpuBuffer& dst) {
  if (ltype != LayerType::LinearAttention || !gdn_s.res || !conv_state.res || !dst.res) return;
  const uint64_t gdn_bytes = gdn_s.size, conv_bytes = conv_state.size;
  if (dst.size < gdn_bytes + conv_bytes) return;  // caller must size the slot
  dx->WaitIdle();
  dx->BeginList();
  dx->Transition(gdn_s, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
  dx->Transition(conv_state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
  // `dst` must be in D3D12_RESOURCE_STATE_COPY_DEST (slot owned by caller).
  dx->list->CopyBufferRegion(dst.res.Get(), 0, gdn_s.res.Get(), 0, gdn_bytes);
  dx->list->CopyBufferRegion(dst.res.Get(), gdn_bytes, conv_state.res.Get(), 0, conv_bytes);
  dx->Transition(gdn_s, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  dx->Transition(conv_state, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  dx->SubmitAndWait();
}

void TaylormadeLayerRunner::RestoreStateFrom(const GpuBuffer& src) {
  if (ltype != LayerType::LinearAttention || !gdn_s.res || !conv_state.res || !src.res) return;
  const uint64_t gdn_bytes = gdn_s.size, conv_bytes = conv_state.size;
  if (src.size < gdn_bytes + conv_bytes) return;
  dx->WaitIdle();
  dx->BeginList();
  dx->Transition(src, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
  dx->Transition(gdn_s, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
  dx->Transition(conv_state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
  dx->list->CopyBufferRegion(gdn_s.res.Get(), 0, src.res.Get(), 0, gdn_bytes);
  dx->list->CopyBufferRegion(conv_state.res.Get(), 0, src.res.Get(), gdn_bytes, conv_bytes);
  dx->Transition(gdn_s, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  dx->Transition(conv_state, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  dx->Transition(src, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
  dx->SubmitAndWait();
}

void TaylormadeLayerRunner::RecordSnapshotTo(GpuBuffer& dst) {
  if (ltype != LayerType::LinearAttention || !gdn_s.res || !conv_state.res || !dst.res) return;
  const uint64_t gdn_bytes = gdn_s.size, conv_bytes = conv_state.size;
  if (dst.size < gdn_bytes + conv_bytes) return;
  // Caller's list is open; `dst` is COPY_DEST, buffers are UNORDERED_ACCESS.
  dx->Transition(gdn_s, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
  dx->Transition(conv_state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
  dx->list->CopyBufferRegion(dst.res.Get(), 0, gdn_s.res.Get(), 0, gdn_bytes);
  dx->list->CopyBufferRegion(dst.res.Get(), gdn_bytes, conv_state.res.Get(), 0, conv_bytes);
  dx->Transition(gdn_s, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  dx->Transition(conv_state, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
}

void TaylormadeLayerRunner::RecordRestoreFrom(const GpuBuffer& src) {
  if (ltype != LayerType::LinearAttention || !gdn_s.res || !conv_state.res || !src.res) return;
  const uint64_t gdn_bytes = gdn_s.size, conv_bytes = conv_state.size;
  if (src.size < gdn_bytes + conv_bytes) return;
  dx->Transition(src, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
  dx->Transition(gdn_s, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
  dx->Transition(conv_state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
  dx->list->CopyBufferRegion(gdn_s.res.Get(), 0, src.res.Get(), 0, gdn_bytes);
  dx->list->CopyBufferRegion(conv_state.res.Get(), 0, src.res.Get(), gdn_bytes, conv_bytes);
  dx->Transition(gdn_s, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  dx->Transition(conv_state, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  dx->Transition(src, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
}

void TaylormadeLayerRunner::Truncate(uint32_t new_len) {
  // GDN has no positional cursor and no inverse fold; rewind requires RestoreState.
  if (ltype != LayerType::IndexedAttention || max_seq_ == 0) return;
  uint32_t keep = new_len;
  if (keep > max_seq_) keep = max_seq_;
  if (keep >= max_seq_) return;  // no stale tail
  // QSA slots are written at `pos` and read only for [0, seq_len); shrinking
  // seq_len to `keep` (caller passes pos=keep) already excludes slot `keep`.
  // Clearing the stale tail is optional hygiene; it makes state memcmp-clean.
  const uint64_t kv_stride = sp.attn_kv_dim();       // elems per token in k_cache/v_cache
  const uint64_t idx_stride = sp.indexer_head_dim;   // elems per token in idx_k_raw
  const uint64_t kv_tail = static_cast<uint64_t>(max_seq_ - keep) * kv_stride;
  const uint64_t idx_tail = static_cast<uint64_t>(max_seq_ - keep) * idx_stride;
  const uint64_t mask_tail = static_cast<uint64_t>(max_seq_ - keep);
  const uint64_t kv_off = static_cast<uint64_t>(keep) * kv_stride * 4ull;
  const uint64_t idx_off = static_cast<uint64_t>(keep) * idx_stride * 4ull;
  const uint64_t mask_off = static_cast<uint64_t>(keep) * 4ull;
  if (kv_tail == 0 && idx_tail == 0 && mask_tail == 0) return;

  uint64_t max_bytes = mask_tail * 4ull;
  max_bytes = std::max(max_bytes, kv_tail * 4ull);
  max_bytes = std::max(max_bytes, idx_tail * 4ull);
  GpuBuffer zeros = dx->CreateBuffer(max_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                                     D3D12_RESOURCE_STATE_GENERIC_READ);
  if (!zeros.res || !zeros.mapped) return;
  std::memset(zeros.mapped, 0, static_cast<size_t>(max_bytes));

  dx->WaitIdle();
  dx->BeginList();
  dx->Transition(k_cache, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
  dx->Transition(v_cache, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
  dx->Transition(idx_k_raw, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
  dx->Transition(vis_mask, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
  dx->list->CopyBufferRegion(k_cache.res.Get(), kv_off, zeros.res.Get(), 0, kv_tail * 4ull);
  dx->list->CopyBufferRegion(v_cache.res.Get(), kv_off, zeros.res.Get(), 0, kv_tail * 4ull);
  dx->list->CopyBufferRegion(idx_k_raw.res.Get(), idx_off, zeros.res.Get(), 0, idx_tail * 4ull);
  dx->list->CopyBufferRegion(vis_mask.res.Get(), mask_off, zeros.res.Get(), 0, mask_tail * 4ull);
  dx->Transition(k_cache, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  dx->Transition(v_cache, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  dx->Transition(idx_k_raw, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  dx->Transition(vis_mask, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  dx->SubmitAndWait();
}

void TaylormadeLayerRunner::EmitGemv(const std::string& w_name,
                                    D3D12_GPU_VIRTUAL_ADDRESS x_va,
                                    D3D12_GPU_VIRTUAL_ADDRESS y_va) {
  const auto& mv = MustFind(pkg->gpu_views, w_name, "EmitGemv");
  ID3D12PipelineState* pso = (mv.q == QuantType::F32)    ? dx->pso_gemv_f32.Get()
                           : (mv.q == QuantType::Q8_G32) ? dx->pso_gemv_q8.Get()
                           : (mv.q == QuantType::Q4_G32) ? dx->pso_gemv_q4.Get()
                           : dx->pso_gemv_q3.Get();
  dx->list->SetPipelineState(pso);
  uint32_t c[4] = {mv.rows, mv.cols, mv.cols / 32u, 0u};
  dx->list->SetComputeRoot32BitConstants(0, 4, c, 0);
  dx->list->SetComputeRootShaderResourceView(1, mv.w_va);
  dx->list->SetComputeRootShaderResourceView(2, (mv.q == QuantType::F32) ? mv.w_va : mv.s_va);
  dx->list->SetComputeRootShaderResourceView(3, x_va);
  dx->list->SetComputeRootUnorderedAccessView(9, y_va);
  dx->list->Dispatch((mv.rows + 31u) / 32u, 1, 1);
}

void TaylormadeLayerRunner::EmitHcPre(const std::string& pfx, const GpuBuffer& hyper_buf) {
  uint32_t H = sp.hidden_size, hc = sp.hc_count;
  dx->list->SetPipelineState(dx->pso_norms.Get());
  uint32_t nc[8] = {H, hc, H, 0, 0, 0, 0, 0};
  std::memcpy(&nc[3], &sp.rms_norm_eps, 4);
  dx->list->SetComputeRoot32BitConstants(0, 8, nc, 0);
  dx->list->SetComputeRootShaderResourceView(1, hyper_buf.va);
  dx->list->SetComputeRootShaderResourceView(2,
                                             MustFind(pkg->gpu_views, pfx + ".hc_norm.weight", "HcPre").w_va);
  dx->list->SetComputeRootUnorderedAccessView(9, b_normed.va);
  dx->list->Dispatch(hc, 1, 1);
  dx->UavBarrier(b_normed);

  EmitGemv(pfx + ".input_mix_weight_down.weight", b_normed.va, b_low.va);
  dx->UavBarrier(b_low);
  dx->list->SetPipelineState(dx->pso_hc.Get());
  uint32_t hcs[4] = {sp.hc_lowrank, hc, 2u, 0u};
  dx->list->SetComputeRoot32BitConstants(0, 4, hcs, 0);
  dx->list->SetComputeRootShaderResourceView(1, b_low.va);
  dx->list->SetComputeRootUnorderedAccessView(9, b_low.va);
  dx->list->Dispatch((sp.hc_lowrank + 255u) / 256u, 1, 1);
  dx->UavBarrier(b_low);

  EmitGemv(pfx + ".input_mix_weight_up.weight", b_low.va, b_up.va);
  EmitGemv(pfx + ".block_inject_weight.weight", b_normed.va, b_inj_raw.va);
  dx->UavBarrier(b_up);
  dx->UavBarrier(b_inj_raw);

  dx->list->SetPipelineState(dx->pso_hc.Get());
  uint32_t hcm[4] = {H, hc, 0u, 0u};
  dx->list->SetComputeRoot32BitConstants(0, 4, hcm, 0);
  dx->list->SetComputeRootShaderResourceView(1, b_normed.va);
  dx->list->SetComputeRootShaderResourceView(2, b_up.va);
  dx->list->SetComputeRootShaderResourceView(3, b_inj_raw.va);
  dx->list->SetComputeRootUnorderedAccessView(9, b_mixed.va);
  dx->list->SetComputeRootUnorderedAccessView(10, b_inj_w.va);
  dx->list->Dispatch((H + 255u) / 256u, 1, 1);
  dx->UavBarrier(b_mixed);
}

void TaylormadeLayerRunner::EmitHcCombine(const GpuBuffer& hyper_buf, const GpuBuffer& sub_buf) {
  dx->list->SetPipelineState(dx->pso_hc.Get());
  uint32_t hcc[4] = {sp.hidden_size, sp.hc_count, 1u, 0u};
  dx->list->SetComputeRoot32BitConstants(0, 4, hcc, 0);
  dx->list->SetComputeRootShaderResourceView(1, sub_buf.va);
  dx->list->SetComputeRootShaderResourceView(2, b_inj_w.va);
  dx->list->SetComputeRootUnorderedAccessView(9, hyper_buf.va);
  dx->list->Dispatch((sp.hc_hidden_size() + 255u) / 256u, 1, 1);
  dx->UavBarrier(hyper_buf);
}

void TaylormadeLayerRunner::UploadHyper(const std::vector<float>& hyper_in) {
  dx->UploadImmediate(b_hyper, hyper_in.data(), sp.hc_hidden_size() * 4ull,
                      D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
}

void TaylormadeLayerRunner::SetExpertAvailableMask(const std::vector<uint32_t>& present_ids) {
  std::vector<float> mask(sp.num_experts, 0.0f);
  for (uint32_t e : present_ids) {
    if (e < mask.size()) mask[e] = 1.0f;
  }
  if (!b_expert_mask.res) {
    b_expert_mask = dx->CreateBuffer(sp.num_experts * 4ull, D3D12_HEAP_TYPE_DEFAULT,
                                     D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
  }
  dx->UploadImmediate(b_expert_mask, mask.data(), mask.size() * 4ull,
                      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  mask_on_ = true;
}

void TaylormadeLayerRunner::EmitDenseAndRouter(uint32_t pos) {
  uint32_t H = sp.hidden_size;
  // Opt-in GPU stage timing (TM_PROFILE_STAGES=1). Marks are timestamp queries
  // between dispatches; GraphModel resolves them after the dense submit.
  const bool stage_prof = StageProfileOn();
  if (stage_prof) {
    dx->BeginTsMarks();
  } else {
    dx->ts_on = false;
  }
  auto mark = [&](const char* n) {
    if (stage_prof) dx->MarkTs(n);
  };
  mark("hc_pre+qkv");
  EmitHcPre("attn_hyper_connection", b_hyper);

  if (ltype == LayerType::LinearAttention) {
    EmitGemv("linear_attn.in_proj_qkv.weight", b_mixed.va, b_qkv.va);
    EmitGemv("linear_attn.in_proj_z.weight", b_mixed.va, b_z.va);
    EmitGemv("linear_attn.in_proj_b.weight", b_mixed.va, b_b.va);
    EmitGemv("linear_attn.in_proj_a.weight", b_mixed.va, b_a.va);
    dx->UavBarrier(b_qkv); dx->UavBarrier(b_z); dx->UavBarrier(b_b); dx->UavBarrier(b_a);
    mark("gdn_body");

    // Conv1d
    dx->list->SetPipelineState(dx->pso_gdn.Get());
    uint32_t gc0[8] = {0u, sp.linear_conv_dim(), sp.linear_conv_kernel_dim, sp.linear_num_key_heads,
                       sp.linear_num_value_heads, sp.linear_key_head_dim, sp.linear_value_head_dim, 0u};
    std::memcpy(&gc0[7], &sp.rms_norm_eps, 4);
    dx->list->SetComputeRoot32BitConstants(0, 8, gc0, 0);
    dx->list->SetComputeRootShaderResourceView(1, b_qkv.va);
    dx->list->SetComputeRootShaderResourceView(
        2, MustFind(pkg->gpu_views, "linear_attn.conv1d.weight", "conv1d").w_va);
    dx->list->SetComputeRootUnorderedAccessView(9, conv_state.va);
    dx->list->SetComputeRootUnorderedAccessView(10, b_conv_out.va);
    dx->list->Dispatch((sp.linear_conv_dim() + 127u) / 128u, 1, 1);
    dx->UavBarrier(b_conv_out);

    // GDN state step
    uint32_t gc1[8] = {1u, sp.linear_conv_dim(), sp.linear_conv_kernel_dim, sp.linear_num_key_heads,
                       sp.linear_num_value_heads, sp.linear_key_head_dim, sp.linear_value_head_dim, 0u};
    std::memcpy(&gc1[7], &sp.rms_norm_eps, 4);
    dx->list->SetComputeRoot32BitConstants(0, 8, gc1, 0);
    dx->list->SetComputeRootShaderResourceView(1, b_conv_out.va);
    dx->list->SetComputeRootShaderResourceView(2, b_b.va);
    dx->list->SetComputeRootShaderResourceView(3, b_a.va);
    dx->list->SetComputeRootShaderResourceView(
        4, MustFind(pkg->gpu_views, "linear_attn.A_log", "A_log").w_va);
    dx->list->SetComputeRootShaderResourceView(
        5, MustFind(pkg->gpu_views, "linear_attn.dt_bias", "dt_bias").w_va);
    dx->list->SetComputeRootUnorderedAccessView(9, gdn_s.va);
    dx->list->SetComputeRootUnorderedAccessView(10, b_attn_out.va);
    dx->list->Dispatch(sp.linear_num_value_heads, 1, 1);
    dx->UavBarrier(b_attn_out);

    // RMSNormGated (mode 1, W WITHOUT +1, * sigmoid(Z))
    dx->list->SetPipelineState(dx->pso_norms.Get());
    uint32_t nc[8] = {sp.linear_value_head_dim, sp.linear_num_value_heads, 0u, 0u, 1u, 0u, 0u, 0u};
    std::memcpy(&nc[3], &sp.rms_norm_eps, 4);
    dx->list->SetComputeRoot32BitConstants(0, 8, nc, 0);
    dx->list->SetComputeRootShaderResourceView(1, b_attn_out.va);
    dx->list->SetComputeRootShaderResourceView(
        2, MustFind(pkg->gpu_views, "linear_attn.norm.weight", "gdn_norm").w_va);
    dx->list->SetComputeRootShaderResourceView(3, b_z.va);
    dx->list->SetComputeRootUnorderedAccessView(9, b_attn_out.va);
    dx->list->Dispatch(sp.linear_num_value_heads, 1, 1);
    dx->UavBarrier(b_attn_out);

    mark("o_proj");
    EmitGemv("linear_attn.out_proj.weight", b_attn_out.va, b_sub_out.va);
  } else {
    EmitGemv("self_attn.q_proj.weight", b_mixed.va, b_q_gate.va);
    EmitGemv("self_attn.k_proj.weight", b_mixed.va, b_k_raw.va);
    EmitGemv("self_attn.v_proj.weight", b_mixed.va, b_v_raw.va);
    EmitGemv("self_attn.indexer.index_qk_proj.weight", b_mixed.va, b_idx_qk.va);
    dx->UavBarrier(b_q_gate); dx->UavBarrier(b_k_raw); dx->UavBarrier(b_v_raw); dx->UavBarrier(b_idx_qk);

    // Two separate limits, and only one of them used to be checked. max_seq_ sizes the
    // KV caches, the indexer keys and the visibility mask; kN22QsaMaxSeq sizes the
    // shader's LDS score array. Checking only the LDS cap let a position past the
    // allocation through on any model configured below 4096 -- the shader then wrote
    // outside k_cache/v_cache/vis_mask and produced plausible nonsense.
    if (pos + 1u > max_seq_) {
      std::fprintf(stderr,
                   "FATAL: QSA at position %u exceeds the KV cache capacity (%u). "
                   "Raise --max-seq (the kernel LDS cap is %u).\n",
                   pos, max_seq_, kN22QsaMaxSeq);
      std::fflush(stderr);
      std::exit(3);
    }
    // Mode 2 keeps one score per position in LDS. Exceeding that is not a
    // performance problem, it is a shader writing past its own groupshared
    // array, so it has to fail loudly rather than produce plausible nonsense.
    if (pos + 1u > kN22QsaMaxSeq) {
      std::fprintf(stderr,
                   "FATAL: QSA at position %u exceeds the kernel LDS capacity (%u). "
                   "Raise TM_QSA_MAX_SEQ or tile the attention kernel.\n",
                   pos, kN22QsaMaxSeq);
      std::fflush(stderr);
      std::exit(3);
    }
    dx->list->SetPipelineState(dx->pso_qsa.Get());
    float theta_f = static_cast<float>(sp.rope_theta);
    auto set_qsa = [&](uint32_t mode) {
      uint32_t qc[12] = {mode, pos, sp.num_attention_heads, sp.num_key_value_heads, sp.head_dim,
                         sp.rotary_dim(), 0u, 0u, sp.indexer_n_heads, sp.indexer_head_dim,
                         sp.indexer_budget, sp.indexer_compress_ratio};
      std::memcpy(&qc[6], &theta_f, 4);
      std::memcpy(&qc[7], &sp.rms_norm_eps, 4);
      dx->list->SetComputeRoot32BitConstants(0, 12, qc, 0);
      dx->list->SetComputeRootShaderResourceView(1, b_q_gate.va);
      dx->list->SetComputeRootShaderResourceView(2, b_k_raw.va);
      dx->list->SetComputeRootShaderResourceView(3, b_v_raw.va);
      dx->list->SetComputeRootShaderResourceView(
          4, MustFind(pkg->gpu_views, "self_attn.q_norm.weight", "q_norm").w_va);
      dx->list->SetComputeRootShaderResourceView(
          5, MustFind(pkg->gpu_views, "self_attn.k_norm.weight", "k_norm").w_va);
      dx->list->SetComputeRootShaderResourceView(6, b_idx_qk.va);
      dx->list->SetComputeRootShaderResourceView(
          7, MustFind(pkg->gpu_views, "self_attn.indexer.q_layernorm.weight", "idx_qn").w_va);
      dx->list->SetComputeRootShaderResourceView(
          8, MustFind(pkg->gpu_views, "self_attn.indexer.k_layernorm.weight", "idx_kn").w_va);
      dx->list->SetComputeRootUnorderedAccessView(9, b_qn.va);
      dx->list->SetComputeRootUnorderedAccessView(10, b_gate.va);
      dx->list->SetComputeRootUnorderedAccessView(11, k_cache.va);
      dx->list->SetComputeRootUnorderedAccessView(12, v_cache.va);
      dx->list->SetComputeRootUnorderedAccessView(13, b_iqn.va);
      dx->list->SetComputeRootUnorderedAccessView(14, idx_k_raw.va);
      dx->list->SetComputeRootUnorderedAccessView(15, vis_mask.va);
      dx->list->SetComputeRootUnorderedAccessView(16, b_attn_out.va);
    };
    mark("qsa_prep");
    set_qsa(0u);
    dx->list->Dispatch(sp.num_attention_heads + sp.num_key_value_heads + sp.indexer_n_heads, 1, 1);
    dx->UavBarrier(b_qn); dx->UavBarrier(k_cache); dx->UavBarrier(idx_k_raw);
    mark("indexer");
    set_qsa(1u);
    dx->list->Dispatch(1, 1, 1);
    dx->UavBarrier(vis_mask);
    if (!skip_qsa_gqa_) {
      mark("qsa_attn");
      set_qsa(2u);
      dx->list->Dispatch(sp.num_attention_heads, 1, 1);
      dx->UavBarrier(b_attn_out);
    }

    mark("o_proj");
    EmitGemv("self_attn.o_proj.weight", b_attn_out.va, b_sub_out.va);
  }

  mark("router");
  dx->UavBarrier(b_sub_out);
  EmitHcCombine(b_hyper, b_sub_out);
  EmitHcPre("mlp_hyper_connection", b_hyper);

  EmitGemv("mlp.gate.weight", b_mixed.va, b_rlogits.va);
  dx->UavBarrier(b_rlogits);
  mark("moe_router");
  dx->list->SetPipelineState(dx->pso_moe.Get());
  uint32_t rc[8] = {0u, sp.num_experts, sp.num_experts_per_tok, sp.norm_topk_prob ? 1u : 0u,
                    H, 0u, 0u, mask_on_ ? 1u : 0u};
  dx->list->SetComputeRoot32BitConstants(0, 8, rc, 0);
  dx->list->SetComputeRootShaderResourceView(1, b_rlogits.va);
  if (mask_on_) dx->list->SetComputeRootShaderResourceView(2, b_expert_mask.va);
  dx->list->SetComputeRootUnorderedAccessView(9, b_top_idx.va);
  dx->list->SetComputeRootUnorderedAccessView(10, b_top_w.va);
  dx->list->Dispatch(1, 1, 1);
  dx->UavBarrier(b_top_idx); dx->UavBarrier(b_top_w);
  mark("moe_copy");

  dx->Transition(b_mixed, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
  dx->Transition(b_top_idx, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
  dx->Transition(b_top_w, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
  dx->list->CopyBufferRegion(b_rb_small.res.Get(), 0, b_mixed.res.Get(), 0, H * 4ull);
  dx->list->CopyBufferRegion(b_rb_small.res.Get(), H * 4ull, b_top_idx.res.Get(), 0,
                             sp.num_experts_per_tok * 4ull);
  dx->list->CopyBufferRegion(b_rb_small.res.Get(), (H + sp.num_experts_per_tok) * 4ull,
                             b_top_w.res.Get(), 0, sp.num_experts_per_tok * 4ull);
  dx->Transition(b_mixed, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  dx->Transition(b_top_idx, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  dx->Transition(b_top_w, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  mark("end");
}

RoutingInfo TaylormadeLayerRunner::ReadRouting() {
  uint32_t H = sp.hidden_size;
  RoutingInfo r;
  r.mixed.resize(H);
  r.top_idx.resize(sp.num_experts_per_tok);
  r.top_w.resize(sp.num_experts_per_tok);

  void* rbp = nullptr;
  D3D12_RANGE rr{0, static_cast<SIZE_T>((H + sp.num_experts_per_tok * 2u) * 4ull)};
  b_rb_small.res->Map(0, &rr, &rbp);
  std::memcpy(r.mixed.data(), rbp, H * 4ull);
  std::memcpy(r.top_idx.data(), static_cast<const uint8_t*>(rbp) + H * 4ull,
              sp.num_experts_per_tok * 4ull);
  std::memcpy(r.top_w.data(), static_cast<const uint8_t*>(rbp) + (H + sp.num_experts_per_tok) * 4ull,
              sp.num_experts_per_tok * 4ull);
  D3D12_RANGE none{0, 0};
  b_rb_small.res->Unmap(0, &none);
  return r;
}

void TaylormadeLayerRunner::BeginExpertPass(const RoutingInfo& r) {
  uint32_t H = sp.hidden_size;
  std::vector<uint32_t> gpu_exps;
  std::vector<float> gpu_w;
  std::vector<CpuExpertJob> cpu_jobs;
  float kept_mass = 0.0f;

  for (uint32_t k = 0; k < sp.num_experts_per_tok; ++k) {
    uint32_t e = r.top_idx[k];
    const std::string gu_name = "mlp.experts.gate_up_proj." + std::to_string(e);
    const bool present = pkg->gpu_views.count(gu_name) != 0 || pkg->cpu_views.count(gu_name) != 0;
    if (!present) {
      if (allow_expert_subset_) continue;
      MustFind(pkg->cpu_views, gu_name, "EmitExpertPass");  // throws: fixture is short an expert
    }
    kept_mass += r.top_w[k];
    if (is_gpu_expert.count(e)) {
      gpu_exps.push_back(e);
      gpu_w.push_back(r.top_w[k]);
    } else {
      const auto& gu = MustFind(pkg->cpu_views, gu_name, "EmitExpertPass");
      const auto& dn = MustFind(pkg->cpu_views, "mlp.experts.down_proj." + std::to_string(e),
                                "EmitExpertPass");
      cpu_jobs.push_back({gu.w, gu.s, gu.q, dn.w, dn.s, dn.q, r.top_w[k]});
    }
  }

  // Renormalize surviving top-k weights so a sliced fixture keeps unit mass.
  if (allow_expert_subset_ && kept_mass > 1e-6f && kept_mass < 0.99999f) {
    float inv = 1.0f / kept_mass;
    for (auto& w : gpu_w) w *= inv;
    for (auto& j : cpu_jobs) j.routing_weight *= inv;
  }

  last_gpu_k_ = static_cast<uint32_t>(gpu_exps.size());
  last_has_cpu_ = !cpu_jobs.empty();
  last_gpu_exps_ = gpu_exps;
  experts_requested += sp.num_experts_per_tok;
  experts_kept += static_cast<uint64_t>(gpu_exps.size() + cpu_jobs.size());

  if (!cpu_jobs.empty()) {
    // Keep ownership in members: the worker threads read these until WaitExperts().
    last_mixed_ = r.mixed;
    last_cpu_jobs_ = std::move(cpu_jobs);
    cpu->StartBatch(last_mixed_.data(), H, sp.moe_intermediate_size, last_cpu_jobs_.data(),
                    static_cast<uint32_t>(last_cpu_jobs_.size()),
                    static_cast<float*>(b_cpu_rebar_out.mapped));
  }
  if (!gpu_w.empty() && b_top_w_stage.mapped) {
    // Stage the reordered weights; the copy is recorded into the expert command list
    // instead of costing its own submit (see EmitExpertPass).
    std::memcpy(b_top_w_stage.mapped, gpu_w.data(), gpu_w.size() * 4ull);
    pending_w_copy_bytes_ = static_cast<uint32_t>(gpu_w.size() * 4ull);
  }
}

void TaylormadeLayerRunner::EmitExpertPass() {
  uint32_t H = sp.hidden_size;
  if (pending_w_copy_bytes_ > 0) {
    dx->Transition(b_top_w, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
    dx->list->CopyBufferRegion(b_top_w.res.Get(), 0, b_top_w_stage.res.Get(), 0,
                               pending_w_copy_bytes_);
    dx->Transition(b_top_w, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    pending_w_copy_bytes_ = 0;
  }
  EmitGemv("mlp.shared_expert.gate_proj.weight", b_mixed.va, b_sg.va);
  EmitGemv("mlp.shared_expert.up_proj.weight", b_mixed.va, b_su.va);
  EmitGemv("mlp.shared_expert_gate.weight", b_mixed.va, b_sgate_u.va);
  dx->UavBarrier(b_sg); dx->UavBarrier(b_su);
  dx->list->SetPipelineState(dx->pso_swiglu.Get());
  uint32_t sc[2] = {sp.shared_expert_intermediate_size, 1u};
  dx->list->SetComputeRoot32BitConstants(0, 2, sc, 0);
  dx->list->SetComputeRootShaderResourceView(1, b_sg.va);
  dx->list->SetComputeRootShaderResourceView(2, b_su.va);
  dx->list->SetComputeRootUnorderedAccessView(9, b_s_act.va);
  dx->list->Dispatch((sp.shared_expert_intermediate_size + 255u) / 256u, 1, 1);
  dx->UavBarrier(b_s_act);
  EmitGemv("mlp.shared_expert.down_proj.weight", b_s_act.va, b_sd.va);

  for (size_t k = 0; k < last_gpu_exps_.size(); ++k) {
    std::string es = std::to_string(last_gpu_exps_[k]);
    EmitGemv("mlp.experts.gate_up_proj." + es, b_mixed.va, b_gpu_exp_gu.va);
    dx->UavBarrier(b_gpu_exp_gu);
    dx->list->SetPipelineState(dx->pso_swiglu.Get());
    uint32_t ec[2] = {sp.moe_intermediate_size, 0u};
    dx->list->SetComputeRoot32BitConstants(0, 2, ec, 0);
    dx->list->SetComputeRootShaderResourceView(1, b_gpu_exp_gu.va);
    dx->list->SetComputeRootUnorderedAccessView(9, b_gpu_exp_act.va);
    dx->list->Dispatch((sp.moe_intermediate_size + 255u) / 256u, 1, 1);
    dx->UavBarrier(b_gpu_exp_act);
    EmitGemv("mlp.experts.down_proj." + es, b_gpu_exp_act.va,
             b_gpu_exp_out.va + k * H * 4ull);
  }
}

void TaylormadeLayerRunner::WaitExperts() {
  if (last_has_cpu_) cpu->WaitBatch();
}

void TaylormadeLayerRunner::EmitResidualCombine(bool with_readback) {
  uint32_t H = sp.hidden_size, hcH = sp.hc_hidden_size();
  dx->list->SetPipelineState(dx->pso_moe.Get());
  uint32_t mc[8] = {1u, sp.num_experts, sp.num_experts_per_tok, 1u, H, last_gpu_k_,
                    last_has_cpu_ ? 1u : 0u, 0u};
  dx->list->SetComputeRoot32BitConstants(0, 8, mc, 0);
  dx->list->SetComputeRootShaderResourceView(1, b_sd.va);
  dx->list->SetComputeRootShaderResourceView(2, b_sgate_u.va);
  dx->list->SetComputeRootShaderResourceView(3, b_gpu_exp_out.va);
  dx->list->SetComputeRootShaderResourceView(4, b_cpu_rebar_out.va);
  dx->list->SetComputeRootShaderResourceView(5, b_top_w.va);
  dx->list->SetComputeRootUnorderedAccessView(10, b_moe_out.va);
  dx->list->Dispatch((H + 255u) / 256u, 1, 1);
  dx->UavBarrier(b_moe_out);
  EmitHcCombine(b_hyper, b_moe_out);

  if (with_readback) {
    dx->Transition(b_hyper, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    dx->list->CopyBufferRegion(b_rb_small.res.Get(), 0, b_hyper.res.Get(), 0, hcH * 4ull);
    dx->Transition(b_hyper, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  }
}

std::vector<float> TaylormadeLayerRunner::ReadHyper() {
  uint32_t hcH = sp.hc_hidden_size();
  std::vector<float> hyper_out(hcH);
  void* rbp = nullptr;
  D3D12_RANGE rr{0, static_cast<SIZE_T>(hcH * 4ull)};
  b_rb_small.res->Map(0, &rr, &rbp);
  std::memcpy(hyper_out.data(), rbp, hcH * 4ull);
  D3D12_RANGE none{0, 0};
  b_rb_small.res->Unmap(0, &none);
  return hyper_out;
}

std::vector<float> TaylormadeLayerRunner::StepSplitPlane(const std::vector<float>& hyper_in,
                                                         uint32_t pos) {
  UploadHyper(hyper_in);

  dx->BeginList();
  EmitDenseAndRouter(pos);
  dx->SubmitAndWait();
  RoutingInfo r = ReadRouting();

  BeginExpertPass(r);
  dx->BeginList();
  EmitExpertPass();
  dx->SubmitAndWait();
  WaitExperts();

  dx->BeginList();
  EmitResidualCombine(true);
  dx->SubmitAndWait();
  return ReadHyper();
}

}  // namespace tmade
