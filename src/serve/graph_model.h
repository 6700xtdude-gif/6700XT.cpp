#pragma once
// Taylormade synthetic graph model - the full engine graph behind the IModel seam.
//
// tokenize (caller) -> embed -> [GDN layer, QSA layer] -> final norm -> lm_head -> logits
//
// Built from specs/synthetic_tiny.model_spec.json with deterministic weights at
// seed 6700, so it exercises real kernels without any downloaded model. Used by both
// n22_graph_canary and n22_serve --graph.

#include "core/cpu_avx2_worker.h"
#include "core/dx12_context.h"
#include "core/layer_runtime.h"
#include "core/model_spec.h"
#include "core/ple.h"
#include "core/ple_layer.h"
#include "pack/n22_pack.h"
#include "pack/ple_store.h"
#include "serve/model.h"

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace tmade {

// Alias for the loaded .n22 container (header + TOC + blob); used for the
// MTP globals package. Mirrors N22LoadedFile.
using N22Package = N22LoadedFile;

class GraphModel : public IModel {
 public:
  struct Config {
    std::string spec_path = "specs/synthetic_tiny.model_spec.json";
    std::string workdir = "test_data/verify/graph";
    std::string name = "taylormade-synthetic-graph";
    uint64_t seed = 6700;

    // Real-store mode (when store_dir is non-empty).
    std::string store_dir;
    std::string stripe_dir;
    std::string ple_path;
    uint32_t max_layers = 0;  // 0 = all sp_.num_hidden_layers
    uint32_t hot_experts_per_layer = 3;
    // Optional ranked hot-set file from n22_routing_hist
    // ("layer,count,id,id,..." per line). When set, the first
    // hot_experts_per_layer present ids on each layer's list are uploaded to VRAM
    // instead of the lowest-numbered experts.
    std::string hot_set_file;
    uint32_t max_seq = 512;
    bool require_complete = true;

    // --- MTP draft head (additive; off by default) ---
    bool enable_mtp = false;
    std::string mtp_store_dir;    // defaults to store_dir if empty
    uint32_t mtp_hot_experts = 3;
  };

  ~GraphModel() override;

  bool Init(const Config& cfg, std::string& err);

  std::string Name() const override { return name_; }
  uint32_t VocabSize() const override { return sp_.vocab_size; }
  uint32_t EosId() const override { return sp_.eos_token_id; }

  // Evaluates `ids` and returns logits for the next token. Strict prefix extensions
  // continue incrementally from cached KV/GDN/PLE state; equal, shorter, or divergent
  // prefixes reset state first so results remain bit-identical to a fresh full prefill
  // (deterministic, invariant I7).
  std::vector<float> Logits(const std::vector<uint32_t>& ids) override;

  // Multi-token wavefront verify. Runs T consecutive tokens (T = 2 or 3) with
  // token k lagging k layers; returns logits after each token. With
  // checkpoint=true it also captures one boundary checkpoint per token except
  // the last (state exactly after that token), so any rejected draft rolls back
  // without reprocessing. Requires cached_ids_ == ids (call Logits(ids) first).
  bool LogitsBurst(const std::vector<uint32_t>& ids, const std::vector<uint32_t>& toks,
                   std::vector<std::vector<float>>& logits, bool checkpoint = false);
  bool LogitsPair(const std::vector<uint32_t>& ids, uint32_t t1, uint32_t t2,
                  std::vector<float>& logits1, std::vector<float>& logits2,
                  bool checkpoint = false);

  // Batched prefill: processes any new tokens from `ids` in chunks of up to
  // kPrefillChunk via LogitsBurst (no checkpoints), and returns the logits for
  // the next token. Falls back to Logits() for a divergent prefix.
  std::vector<float> PrefillBatched(const std::vector<uint32_t>& ids,
                                    uint32_t chunk = kPrefillChunk,
                                    const std::function<void(uint32_t, uint32_t)>& progress = {});
  static constexpr uint32_t kPrefillChunk = 4;

  struct BurstCheckpoint {
    bool valid = false;
    uint32_t n_tokens = 0;                // token count at this boundary
    std::vector<uint32_t> cached_ids;     // ids up to and including the boundary token
    std::vector<float> h;                 // boundary token pre-mixer hstate
    std::vector<float> ple_conv;          // PLE conv state at the boundary
    std::vector<uint32_t> ple_ctx;        // PLE n-gram context at the boundary
    std::vector<GpuBuffer> gdn_slots;     // one per GDN layer, COPY_DEST
  };
  void RollbackBurst(uint32_t boundary);
  void RollbackPair() { RollbackBurst(0); }

  const ModelSpec& spec() const { return sp_; }

  // Dedicated/shared WDDM usage in MiB (residency checks).
  void QueryVram(double& dedicated_mib, double& shared_mib) const {
    dx_.QueryVram(dedicated_mib, shared_mib);
  }

  // Prefill/forward phase profile (instrumentation only; accumulates across calls).
  struct PrefillProfile {
    double dense_ms = 0.0;    // upload + dense projections + router dispatch
    double copy_ms = 0.0;     // hyper copy between layer runners
    double expert_ms = 0.0;   // router readback + expert pass + wait
    double combine_ms = 0.0;  // residual combine (+ readback)
    double ple_ms = 0.0;      // PLE gather + conv (+ readback)
    uint32_t tokens = 0;
  };
  const PrefillProfile& prefill_profile() const { return prefill_profile_; }
  // Per-stage GPU milliseconds inside the dense pass, only filled when
  // TM_PROFILE_STAGES is set (timestamp queries between dispatches).
  const std::map<std::string, double>& stage_ms() const { return stage_ms_; }
  void ResetPrefillProfile() {
    prefill_profile_ = PrefillProfile{};
    stage_ms_.clear();
  }

  // --- MTP draft head (Qwen4Exp 1-layer MTP; §A.1-A.3 MTP_ROLLBACK_AND_SEMANTICS) ---
  bool HasMtp() const { return has_mtp_; }
  // Timing breakdown of draft passes (instrumentation only).
  struct MtpProfile {
    double prime_ms = 0.0;   // prefix priming wall time
    double fusion_ms = 0.0;  // embedding/hidden projections + per-branch sum
    double layer_ms = 0.0;   // mtp.layers.0 dense/router/experts/combine
    double mixer_ms = 0.0;   // final mixer
    double logits_ms = 0.0;  // shared lm_head GEMV + readback
    uint32_t drafts = 0;
    uint32_t steps = 0;
  };
  const MtpProfile& mtp_profile() const { return mtp_profile_; }
  void ResetMtpProfile() { mtp_profile_ = MtpProfile{}; }
  // Pre-mixer hyper-connection residual [hc_hidden_size()] from the last Logits call.
  const std::vector<float>& LastHstate() const { return last_hstate_; }
  // MTP draft logits [vocab_size] for `next_token_id` at `pos`, given main-model
  // pre-mixer hstate [hc_hidden_size()]. Empty when !HasMtp().
  std::vector<float> DraftLogits(const std::vector<float>& last_hstate, uint32_t next_token_id,
                                 uint32_t pos, std::vector<float>* out_hstate = nullptr);
  // Prime mtp.layers.0 over prefix positions [1, pos) so the draft attends to the
  // real prompt history (Part A.3; sglang fuses input token j with hidden j-1).
  // Uses the per-token main hstates captured by Logits(). Idempotent; called
  // automatically by DraftLogits/DraftToken. False if history is too short.
  bool PrimeMtp(uint32_t pos);
  uint32_t MtpPrefilledPositions() const { return mtp_filled_; }
  // Argmax over DraftLogits. 0 when !HasMtp() or logits empty.
  uint32_t DraftToken(const std::vector<float>& last_hstate, uint32_t next_token_id, uint32_t pos,
                      std::vector<float>* out_hstate = nullptr);
  // Reset persistent state (KV/GDN/PLE) for main + MTP runners.
  void ResetState();

  // --- Speculative KV / GDN rollback (Part B, additive; invariant I7 preserved) ---
  //
  // 1-step checkpoint captured at a clean token boundary N: exactly N tokens
  // processed; all SubmitAndWait drained; CpuAvx2Worker idle (WaitBatch done);
  // dx_.WaitIdle() before readback; no partial-token state. Nothing inside a
  // ForwardHidden call; `temperature=0` sampling recommended (sampler is not
  // model state and is NOT snapshotted here; see blueprint B.1.2).
  //
  // QSA k_cache / v_cache / idx_k_raw / vis_mask are NOT snapshotted: QSA slots
  // are append-only per `pos` and read only for [0, seq_len), so Truncate(N)
  // restores them; vis_mask is recomputed in mode1. Only GDN gdn_s + conv_state
  // (folded forward, not rewindable) plus PLE conv_state_ + host caches are kept.
  struct SpeculativeCheckpoint {
    uint32_t pos = 0;                         // token count N at snapshot
    std::vector<uint32_t> cached_ids;         // cached_ids_ snapshot (len N)
    std::vector<uint32_t> cached_ple_ctx;     // len ple context_len; has_ple_ only
    std::vector<float> ple_conv_state;        // PleLayer::conv_state_; has_ple_ only
    std::vector<GdnStepState> layers;         // host-staging; size runners_.size(); GDN filled
    // GPU-resident 1-slot variant (SnapshotSpeculativeStateInto): per-GDN-layer
    // packed [gdn_s|conv_state] buffer via CopyBufferRegion; layers left empty.
    bool gpu_resident = false;
    std::vector<GpuBuffer> gpu_layers;        // size = #GDN layers; D3D12_RESOURCE_STATE_COPY_DEST
  };

  // Capture full mutable state at boundary pos=N (host staging). Bit-identical restore.
  [[nodiscard]] SpeculativeCheckpoint SnapshotSpeculativeState();
  // Restore to snapshot: Truncate(N) QSA; restore GDN gdn_s+conv_state; restore
  // PLE conv_state_ + cached_ple_ctx_; cached_ids_=snap (size N). No ResetState.
  // Next Logits recomputes vis_mask; result bit-identical (see n22_rollback_test).
  void RollbackSpeculativeState(const SpeculativeCheckpoint& ckpt);
  // QSA-only truncation; does NOT restore GDN/PLE (pair with snapshot for reject).
  // cached_ids_.resize(min(pos, size)); next pos=pos; no-op if pos>=size.
  void Truncate(uint32_t pos);

  // GPU-resident 1-slot variant (no host bytes for GDN; zero new shaders):
  // pre-allocated slot; per-GDN CopyBufferRegion into slot.gpu_layers. host PLE +
  // cached ids as above. `slot` GPU buffers are created once and reused.
  void SnapshotSpeculativeStateInto(SpeculativeCheckpoint& slot);
  // Convenience over the pre-allocated 1-slot member `checkpoint_slot_`.
  [[nodiscard]] SpeculativeCheckpoint& CheckpointSlot() { return checkpoint_slot_; }
  void SnapshotSpeculativeStateIntoSlot() { SnapshotSpeculativeStateInto(checkpoint_slot_); }
  void RollbackSpeculativeStateSlot() { RollbackSpeculativeState(checkpoint_slot_); }

  // --- Routing instrumentation (additive; no effect on computation) ---
  // Called after each main-layer router readback with the layer index, the
  // absolute token position, and the router top-k ids/weights. MTP draft passes
  // are not reported. Use for residency histograms (n22_routing_hist).
  using RoutingObserver = std::function<void(uint32_t layer, uint32_t pos,
                                             const std::vector<uint32_t>& top_idx,
                                             const std::vector<float>& top_w)>;
  void SetRoutingObserver(RoutingObserver obs) { routing_obs_ = std::move(obs); }
  // Same, for the MTP draft layer (one layer). Layer index passed as
  // spec().num_hidden_layers so it never collides with a main layer.
  void SetMtpRoutingObserver(RoutingObserver obs) { mtp_routing_obs_ = std::move(obs); }

  // cached_ids_ (token ids currently held in KV/GDN/PLE state); len == pos.
  const std::vector<uint32_t>& cached_ids() const { return cached_ids_; }
  uint32_t cached_ple_ctx_len() const { return static_cast<uint32_t>(cached_ple_ctx_.size()); }

  // memcmp-grade readback of ALL persistent mutable per-token state (invariant
  // proof; temperature=0 deterministic). Caller drained + WaitIdle. Order:
  //   per layer in order: GDN -> [gdn_s|conv_state]; QSA -> [k_cache|v_cache|
  //   idx_k_raw|vis_mask]; then PLE conv_state_ + cached_ple_ctx_ + cached_ids_.
  // scratch / weights / experts_* / b_* excluded. Byte-exact vs fresh-prefix.
  bool ReadbackAll(std::vector<uint8_t>& out);

 private:
  bool InitFromStore(const Config& cfg, std::string& err);
  std::vector<float> ForwardHidden(const std::vector<uint32_t>& ids);
  // Mixer + shared lm_head for one pre-mixer hstate [hcH] -> logits [vocab].
  void LogitsFromHstate(const std::vector<float>& hstate, std::vector<float>& out);
  std::vector<float> EmbedRow(uint32_t id) const;

  Config cfg_;
  std::string name_;
  Dx12Context dx_;
  CpuAvx2Worker cpu_{};
  ModelSpec sp_;
  bool ready_ = false;

  PackedLayerPackage pkg_globals_;
  std::vector<std::unique_ptr<PackedLayerPackage>> pkgs_;
  std::vector<std::unique_ptr<TaylormadeLayerRunner>> runners_;

  bool has_ple_ = false;
  uint32_t ple_layer_idx_ = 0xFFFFFFFFu;
  PleIndexer ple_indexer_;
  PleLayer ple_layer_;
  PleStoreReader ple_reader_;

  std::vector<float> embed_;
  std::vector<uint32_t> cached_ids_;
  std::vector<uint32_t> cached_ple_ctx_;
  // Global hyper-connection mixer: combines the four residual branches into one
  // before lm_head (Qwen4Exp has no separate final RMSNorm after the mixer).
  std::vector<float> mixer_hc_norm_;  // [hcH]
  std::vector<float> mixer_down_;     // [hc_lowrank, hcH]
  std::vector<float> mixer_up_;       // [hcH, hc_lowrank]
  GpuBuffer b_final_;
  GpuBuffer b_logits_;

  // Pre-mixer hyper-connection residual captured by the last Logits() call. [hcH]
  std::vector<float> last_hstate_;
  // Logits for the token after the last committed position. Lets a repeated
  // request (client retry) return the cached next-token distribution instead of
  // resetting and re-prefilling the whole prompt.
  std::vector<float> last_logits_;
  // Per-position pre-mixer hstates captured during prefill [pos][hcH]; needed by
  // PrimeMtp to run the MTP layer over the prefix. Cleared by ResetState.
  std::vector<std::vector<float>> mtp_hstate_hist_;
  // Next MTP position to prime. Position 0 is never primed (no h_{-1} input).
  uint32_t mtp_filled_ = 1;

  // Optional routing observer (instrumentation only).
  RoutingObserver routing_obs_;
  RoutingObserver mtp_routing_obs_;
  MtpProfile mtp_profile_;

  // --- MTP draft head (additive; invariant I1 preserved; no hardcoded dims) ---
  bool has_mtp_ = false;
  std::unique_ptr<TaylormadeLayerRunner> mtp_runner_;
  std::unique_ptr<PackedLayerPackage> pkg_mtp_l0_;  // backs mtp_runner_->pkg
  std::vector<float> mtp_pre_fc_norm_embedding_;    // [H]
  std::vector<float> mtp_pre_fc_norm_hidden_;       // [hcH]
  std::vector<float> mtp_fc_embedding_;             // [H * H] dequantized F32
  std::vector<float> mtp_fc_hidden_;                // [H * H] dequantized F32
  std::vector<float> mtp_mixer_hc_norm_;            // [hcH]
  std::vector<float> mtp_mixer_down_;               // [hc_lowrank * hcH]
  std::vector<float> mtp_mixer_up_;                 // [hcH * hc_lowrank]
  N22Package pkg_mtp_globals_;

  // 1-slot pre-allocated speculative checkpoint (GPU-resident GDN via
  // CopyBufferRegion + host PLE + cached ids). Allocated once in Init.
  SpeculativeCheckpoint checkpoint_slot_;

  // Lazily ensure per-GDN slot buffers exist + are sized; (re)create COPY_DEST.
  void EnsureCheckpointSlot();
  void EnsureCheckpointSlot(SpeculativeCheckpoint& slot);
  void EnsureBurstSlots(size_t boundaries);
  std::vector<BurstCheckpoint> burst_ckpts_;
  PrefillProfile prefill_profile_;
  std::map<std::string, double> stage_ms_;

  // One MTP layer step: fusion (e', h' per branch) -> mtp.layers.0 -> pre-mixer
  // hstate out [hcH]. `out_hstate` null when only the KV needs priming.
  bool MtpStep(const std::vector<float>& last_hstate, uint32_t next_token_id, uint32_t pos,
               std::vector<float>* out_hstate);
};

}  // namespace tmade
