// Taylormade — PLE (per-layer n-gram embedding) index computation.
//
// The n-gram table is 51.2 B parameters of row-addressed embeddings, sharded
// across 128 files by row. Its cost at inference is 16 row lookups per token,
// which is why it belongs on the slowest storage tier and why the addressing has
// to be exactly right: a wrong index silently retrieves a plausible-looking
// embedding and the model degrades without failing.
//
// Semantics follow the reference implementation verbatim
// (transformers/models/qwen4_exp/modeling_qwen4_exp.py, Qwen4ExpTextNGramEmbedding).
// Arithmetic details that matter:
//   * products and XORs are 64-bit and wrap; torch int64 wraps the same way
//   * `torch.remainder` is floor-mod, so a negative int64 yields a non-negative
//     index. C's `%` truncates toward zero and would be wrong.
//   * all hash constants come from the checkpoint, not from a seed at runtime

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace tmade {

struct PleConfig {
  uint32_t ngram_size = 0;
  uint32_t heads_per_ngram = 0;
  uint32_t ple_embed_dim = 0;
  uint32_t eos_token_id = 0;
  uint64_t rows_per_shard = 0;
  uint32_t num_shards = 0;
  std::vector<uint64_t> head_vocab_sizes;    // one per n-gram head
  std::vector<uint64_t> head_offsets;        // running sum of the above
  std::vector<uint64_t> layer_multipliers;   // one per n-gram order

  uint32_t context_len() const { return ngram_size ? ngram_size - 1 : 0; }
  uint32_t head_count() const { return static_cast<uint32_t>(head_vocab_sizes.size()); }
  uint32_t head_dim() const {
    const uint32_t h = head_count();
    return h ? ple_embed_dim / h : 0;
  }
  uint64_t row_count() const { return rows_per_shard * num_shards; }
};

class PleIndexer {
 public:
  // Validates internal consistency: head count, multiplier count, that the
  // vocab sizes sum to at most the table, and that each offset is the running
  // sum of the sizes before it.
  bool Init(const PleConfig& cfg, std::string& err);

  const PleConfig& Config() const { return cfg_; }

  // out[t * head_count() + h] for t in [0, n).
  // `context` supplies the previous context_len() tokens (seeded with EOS at the
  // start of a conversation); it is not modified.
  void ComputeIndices(const uint32_t* tokens, size_t n, const uint32_t* context,
                      uint64_t* out) const;

  // Rolling context used between decode steps.
  void AdvanceContext(std::vector<uint32_t>& context, const uint32_t* tokens, size_t n) const;

  // Row -> (shard, offset within that shard). Rows are contiguous and evenly
  // split, so this is a divide, not a lookup table.
  void RowToShard(uint64_t row, uint32_t& shard, uint64_t& offset) const;

 private:
  PleConfig cfg_;
};

}  // namespace tmade
