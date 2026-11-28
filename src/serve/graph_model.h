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

#include <memory>
#include <string>
#include <vector>

namespace tmade {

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
    uint32_t max_seq = 512;
    bool require_complete = true;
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

  const ModelSpec& spec() const { return sp_; }

 private:
  bool InitFromStore(const Config& cfg, std::string& err);
  std::vector<float> ForwardHidden(const std::vector<uint32_t>& ids);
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
};

}  // namespace tmade
