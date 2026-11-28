#pragma once
// Taylormade shared layer runtime (SPEC-002 §4 backend seam).
//
// Lifted verbatim from the M2 verifier so the M2 equivalence suites and the M3
// depth orchestrator drive the exact same kernels, packing and residency code.
// Math is unchanged; the only additions are the composable phase API used by the
// M3.1 pipeline (dense+router / expert pass / residual combine) and an opt-in
// expert-subset mode for fixtures that carry only a slice of the expert table.

#include "core/cpu_avx2_worker.h"
#include "core/dx12_context.h"
#include "core/model_spec.h"
#include "pack/n22_pack.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace tmade {

struct TensorData {
  std::string name;
  uint32_t rows = 0;
  uint32_t cols = 0;
  std::vector<float> f32;
};

struct LayerWeightsRaw {
  std::unordered_map<std::string, TensorData> tensors;
  const TensorData& Get(const std::string& suffix) const;
  bool Has(const std::string& suffix) const { return tensors.find(suffix) != tensors.end(); }
};

// Reads the "TMFX" BF16 fixture exported by scripts/fetch_m2_qwen38_slice.py.
bool LoadTmfxFixture(const std::string& path, uint32_t layer_idx, LayerWeightsRaw& out,
                     std::string& err);

struct GpuMatrixView {
  D3D12_GPU_VIRTUAL_ADDRESS w_va = 0;
  D3D12_GPU_VIRTUAL_ADDRESS s_va = 0;
  uint32_t rows = 0;
  uint32_t cols = 0;
  QuantType q = QuantType::Q8_G32;
};

struct CpuMatrixView {
  const uint8_t* w = nullptr;
  const uint16_t* s = nullptr;
  uint32_t rows = 0;
  uint32_t cols = 0;
  QuantType q = QuantType::Q4_G32;
};

struct PackedLayerPackage {
  N22LoadedFile n22;
  GpuBuffer vram_weights;
  std::unordered_map<std::string, GpuMatrixView> gpu_views;
  std::unordered_map<std::string, CpuMatrixView> cpu_views;
  LayerWeightsRaw dequant_raw;
};

// Packs one layer into a .n22 file, uploads it, and builds GPU/CPU views.
bool BuildAndUploadLayer(Dx12Context& dx, const ModelSpec& sp, LayerType ltype,
                         const LayerWeightsRaw& raw, const std::vector<uint32_t>& expert_ids,
                         uint32_t num_hot_gpu_experts, const std::string& n22_path,
                         PackedLayerPackage& out, double& max_pack_rms_err, std::string& err,
                         bool force_all_q8 = false);

// Loads an already-packed per-layer .n22 store: keeps all experts in DDR4
// (`cpu_views`) and uploads ONLY non-PLE, non-expert tensors + `hot_gpu_experts`
// into `out.vram_weights` (`gpu_views`).
bool LoadPackedLayerFromN22(Dx12Context& dx, const ModelSpec& sp, const std::string& n22_path,
                            const std::vector<uint32_t>& hot_gpu_experts, PackedLayerPackage& out,
                            std::string& err, bool require_complete = true);

struct RoutingInfo {
  std::vector<float> mixed;      // b_mixed readback (layer input to the expert path)
  std::vector<uint32_t> top_idx; // router top-k
  std::vector<float> top_w;      // router weights (renormalized after subset filtering)
};

// KV / GDN rollback (Part B of reports/MTP_ROLLBACK_AND_SEMANTICS_2026-11-27.md).
//
// One per-layer 1-step snapshot of the *non-rewindable* persistent state. QSA
// (`IndexedAttention`) layers carry no recurrent state: their k_cache / v_cache /
// idx_k_raw / vis_mask are append-only per slot and roll back by `Truncate`, so
// `valid` stays false for them. Gated DeltaNet (`LinearAttention`) layers carry
// the recurrent `gdn_s` plus the conv1d history `conv_state`, which are folded
// forward in place and cannot be recovered by rewinding a position counter; they
// must be snapshotted and restored byte-for-byte. All dims come from ModelSpec
// (Invariant I1); nothing here is a hardcoded model dimension.
struct GdnStepState {
  std::vector<float> gdn_s;      // [nv*dk*dv]            LinearAttention only; empty for QSA
  std::vector<float> conv_state; // [(K-1)*cdim]          LinearAttention only; empty for QSA
  bool valid = false;            // false for QSA / empty slots
};

class TaylormadeLayerRunner {
 public:
  ModelSpec sp;
  LayerType ltype{};
  Dx12Context* dx = nullptr;
  CpuAvx2Worker* cpu = nullptr;
  const PackedLayerPackage* pkg = nullptr;
  std::unordered_map<uint32_t, bool> is_gpu_expert;

  // Persistent layer state
  GpuBuffer conv_state, gdn_s, k_cache, v_cache, idx_k_raw, vis_mask;

  // Visibility mask readback, for tests that need to observe sparse attention.
  uint32_t MaxSeq() const { return max_seq_; }
  bool ReadVisMask(std::vector<uint32_t>& out);
  uint32_t max_seq_ = 0;
  // Scratch activations
  GpuBuffer b_hyper, b_normed, b_low, b_up, b_mixed, b_inj_raw, b_inj_w;
  GpuBuffer b_qkv, b_z, b_b, b_a, b_conv_out, b_attn_out, b_sub_out;
  GpuBuffer b_q_gate, b_k_raw, b_v_raw, b_idx_qk, b_qn, b_gate, b_iqn;
  GpuBuffer b_rlogits, b_top_idx, b_top_w, b_sgate_u, b_sg, b_su, b_s_act, b_sd, b_moe_out;
  GpuBuffer b_gpu_exp_gu, b_gpu_exp_act, b_gpu_exp_out;
  GpuBuffer b_cpu_rebar_out;  // D3D12_HEAP_TYPE_GPU_UPLOAD: CPU AVX2 writes 10 KiB straight to VRAM
  GpuBuffer b_rb_small;       // Readback for router top_idx/top_w + mixed + final hyper
  GpuBuffer b_top_w_stage;    // Persistent UPLOAD-heap staging for the per-layer routing weights

  bool Init(Dx12Context* d, CpuAvx2Worker* c, const ModelSpec& s, LayerType lt,
            const PackedLayerPackage* p, const std::vector<uint32_t>& hot_gpu_ids,
            uint32_t max_seq);
  void ResetState();

  // --- KV / GDN rollback (additive; no new shaders; invariant I1 preserved) ---
  //
  // Synchronization invariants (caller must satisfy; documented, not enforced):
  //   * token boundary: exactly N tokens processed, no partial-token state;
  //   * all `SubmitAndWait()` drained (no open command list on `dx`);
  //   * `CpuAvx2Worker::WaitBatch()` done (AVX2 expert worker idle;
  //     `_mm_sfence` flushed, `b_cpu_rebar_out` writes complete);
  //   * `Dx12Context::WaitIdle()` before any copy (snapshot or restore).
  //
  // GPU resource state at a clean boundary is `D3D12_RESOURCE_STATE_UNORDERED_ACCESS`
  // for conv_state / gdn_s / k_cache / v_cache / idx_k_raw / vis_mask; the copy
  // helpers transition to COPY_SOURCE / COPY_DEST and restore UNORDERED_ACCESS.
  //
  // Per-layer 1-step snapshot. QSA -> empty (valid=false); GDN -> gdn_s+conv_state.
  // GDN `SnapshotState` reads back `dx->ReadbackImmediate`; restore `dx->UploadImmediate`.
  [[nodiscard]] GdnStepState SnapshotState() const;
  void RestoreState(const GdnStepState& s);          // GDN restore; QSA no-op
  // GPU-resident zero-host variant (no PCIe/UMA round trip, no new shaders):
  // `dst`/`src` sized >= GdnSnapshotBytes(); `dst`/`src` in D3D12_RESOURCE_STATE_COPY_DEST.
  // Layout: [gdn_s bytes][conv_state bytes]. Two GPU->GPU `CopyBufferRegion`s (+barriers).
  // QSA no-op. Caller must drain + `WaitIdle` first (same invariants above).
  void SnapshotStateTo(GpuBuffer& dst);
  void RestoreStateFrom(const GpuBuffer& src);
  // Batched variants: record the copies into the caller's open command list.
  // Caller submits. Same buffer-state preconditions as above.
  void RecordSnapshotTo(GpuBuffer& dst);
  void RecordRestoreFrom(const GpuBuffer& src);
  // Bytes needed for a packed GPU-resident GDN snapshot slot (0 for QSA).
  [[nodiscard]] uint64_t GdnSnapshotBytes() const;
  // QSA truncation. No KV/indexer byte restore is required: slots are written at
  // `pos` and read only for `[0, seq_len)`, so shrinking seq_len to `new_len`
  // (caller then passes `pos = new_len`) excludes the stale tail; stale slots are
  // overwritten next token. Clears the stale tail `[new_len, max_seq)` of
  // k_cache / v_cache / idx_k_raw / vis_mask so state is clean; recomputed anyway.
  // No-op for GDN (`gdn_s`+`conv_state` cannot be rewound by a counter; restore
  // them via RestoreState / RestoreStateFrom). Caller drained + `WaitIdle`.
  void Truncate(uint32_t new_len);

  // Fixtures that pack a subset of the 512-expert table cannot satisfy arbitrary
  // router picks. When enabled, absent experts are dropped and the surviving
  // top-k weights are renormalized to sum 1. Off by default (M2 behaviour).
  void SetExpertSubsetMode(bool on) { allow_expert_subset_ = on; }

  // Router availability mask (0/1 per expert). Fixtures carrying only a slice of the
  // expert table use this so all top-k slots land on experts that actually exist.
  // Calls UploadImmediate internally: invoke it outside an open command list.
  void SetExpertAvailableMask(const std::vector<uint32_t>& present_ids);

  // Diagnostics: skip the QSA GQA attention dispatch to attribute its cost.
  void SetSkipQsaAttention(bool on) { skip_qsa_gqa_ = on; }

  // Fixture honesty: how many routed experts actually existed in this layer package.
  uint64_t experts_requested = 0;
  uint64_t experts_kept = 0;

  void EmitGemv(const std::string& w_name, D3D12_GPU_VIRTUAL_ADDRESS x_va,
                D3D12_GPU_VIRTUAL_ADDRESS y_va);
  void EmitHcPre(const std::string& pfx, const GpuBuffer& hyper_buf);
  void EmitHcCombine(const GpuBuffer& hyper_buf, const GpuBuffer& sub_buf);

  // --- Composable phase API (M3.1) ---------------------------------------- //
  void UploadHyper(const std::vector<float>& hyper_in);
  void EmitDenseAndRouter(uint32_t pos);   // attn HC + GDN/QSA + MLP HC + router + router copy
  RoutingInfo ReadRouting();               // map b_rb_small after the dense list completed
  void BeginExpertPass(const RoutingInfo& r);  // CPU batch + weight upload: call BEFORE BeginList
  void EmitExpertPass();                   // shared expert + GPU hot experts into the open list
  void WaitExperts();                      // join the CPU AVX2 batch
  void EmitResidualCombine(bool with_readback);  // combine + residual (+ hyper copy for readback)
  std::vector<float> ReadHyper();          // map the hyper copy written by EmitResidualCombine

  // --- Legacy single-call step (M2 equivalence suites) --------------------- //
  std::vector<float> StepSplitPlane(const std::vector<float>& hyper_in, uint32_t pos);

 private:
  bool allow_expert_subset_ = false;
  bool skip_qsa_gqa_ = false;
  GpuBuffer b_expert_mask;
  bool mask_on_ = false;
  uint32_t last_gpu_k_ = 0;
  bool last_has_cpu_ = false;
  std::vector<uint32_t> last_gpu_exps_;
  // The AVX2 workers read these asynchronously, so they must outlive BeginExpertPass.
  std::vector<CpuExpertJob> last_cpu_jobs_;
  std::vector<float> last_mixed_;
  uint32_t pending_w_copy_bytes_ = 0;
};

}  // namespace tmade
