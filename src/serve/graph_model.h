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
#include "pack/n22_pack.h"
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
  };

  ~GraphModel() override;

  bool Init(const Config& cfg, std::string& err);

  std::string Name() const override { return name_; }
  uint32_t VocabSize() const override { return sp_.vocab_size; }
  uint32_t EosId() const override { return 0xFFFFFFFFu; }  // synthetic model has no EOS

  // Runs the full prefix and returns logits for the next token. State is reset first,
  // so calls are pure functions of `ids` (deterministic, invariant I7).
  std::vector<float> Logits(const std::vector<uint32_t>& ids) override;

  const ModelSpec& spec() const { return sp_; }

 private:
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

  std::vector<float> embed_;
  std::vector<float> final_norm_;
  // Global hyper-connection mixer: combines the four residual branches into one
  // before the final norm. Without it the last layer's branch 0 is used directly,
  // which is not the model.
  std::vector<float> mixer_hc_norm_;  // [hcH]
  std::vector<float> mixer_down_;     // [hc_lowrank, hcH]
  std::vector<float> mixer_up_;       // [hcH, hc_lowrank]
  GpuBuffer b_final_;
  GpuBuffer b_logits_;
};

}  // namespace tmade
