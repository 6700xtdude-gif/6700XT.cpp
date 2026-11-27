#include "core/ple.h"

#include <cstdio>
#include <cstring>

namespace tmade {
namespace {

// torch int64 arithmetic wraps on overflow; do the same explicitly rather than
// relying on signed overflow being defined.
inline int64_t Wrap(int64_t v) { return v; }

inline int64_t MulWrapped(uint32_t token, uint64_t multiplier) {
  const uint64_t product = static_cast<uint64_t>(token) * multiplier;  // mod 2^64
  return static_cast<int64_t>(product);
}

// torch.remainder(a, b) for b > 0 is floor-mod: the result is non-negative.
inline int64_t FloorMod(int64_t a, uint64_t b) {
  const int64_t bb = static_cast<int64_t>(b);
  int64_t r = a % bb;
  if (r < 0) r += bb;
  return r;
}

}  // namespace

bool PleIndexer::Init(const PleConfig& cfg, std::string& err) {
  cfg_ = cfg;
  if (cfg_.ngram_size < 2) { err = "ngram_size must be >= 2"; return false; }
  if (cfg_.heads_per_ngram == 0) { err = "heads_per_ngram must be > 0"; return false; }
  const uint32_t expect_heads = (cfg_.ngram_size - 1) * cfg_.heads_per_ngram;
  if (cfg_.head_vocab_sizes.size() != expect_heads) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "expected %u head vocab sizes, got %zu", expect_heads,
                  cfg_.head_vocab_sizes.size());
    err = buf;
    return false;
  }
  if (cfg_.head_offsets.size() != expect_heads) {
    err = "head_offsets size does not match head count";
    return false;
  }
  if (cfg_.layer_multipliers.size() != cfg_.ngram_size) {
    err = "layer_multipliers size must equal ngram_size";
    return false;
  }
  if (cfg_.num_shards == 0 || cfg_.rows_per_shard == 0) {
    err = "table geometry (num_shards / rows_per_shard) not set";
    return false;
  }
  if (cfg_.ple_embed_dim % expect_heads != 0) {
    err = "ple_embed_dim is not divisible by the head count";
    return false;
  }
  // Offsets must be the running sum of the vocab sizes.
  uint64_t running = 0;
  for (uint32_t h = 0; h < expect_heads; ++h) {
    if (cfg_.head_offsets[h] != running) {
      char buf[160];
      std::snprintf(buf, sizeof(buf), "head %u offset %llu != running sum %llu", h,
                    static_cast<unsigned long long>(cfg_.head_offsets[h]),
                    static_cast<unsigned long long>(running));
      err = buf;
      return false;
    }
    if (cfg_.head_vocab_sizes[h] == 0) { err = "zero-size head vocab"; return false; }
    running += cfg_.head_vocab_sizes[h];
  }
  if (running > cfg_.row_count()) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "vocab total %llu exceeds table rows %llu",
                  static_cast<unsigned long long>(running),
                  static_cast<unsigned long long>(cfg_.row_count()));
    err = buf;
    return false;
  }
  return true;
}

void PleIndexer::ComputeIndices(const uint32_t* tokens, size_t n, const uint32_t* context,
                                uint64_t* out) const {
  const uint32_t ctx = cfg_.context_len();
  const uint32_t eos = cfg_.eos_token_id;
  const uint32_t heads = cfg_.head_count();

  // history = context + tokens
  const size_t hn = static_cast<size_t>(ctx) + n;
  std::vector<uint32_t> history(hn);
  for (uint32_t i = 0; i < ctx; ++i) history[i] = context ? context[i] : eos;
  for (size_t i = 0; i < n; ++i) history[ctx + i] = tokens[i];

  // shifted[s] mirrors _shift_right_ignore_eos: the token s positions back, but
  // never across an EOS boundary and never before the start of the sequence.
  std::vector<std::vector<uint32_t>> shifted(cfg_.ngram_size);
  for (uint32_t s = 0; s < cfg_.ngram_size; ++s) {
    shifted[s].assign(hn, eos);
    int64_t prev_eos = -1;
    for (size_t t = 0; t < hn; ++t) {
      const int64_t segment_start = prev_eos + 1;
      const int64_t position_in_segment = static_cast<int64_t>(t) - segment_start;
      const int64_t source_pos = static_cast<int64_t>(t) - static_cast<int64_t>(s);
      const bool valid = (position_in_segment >= static_cast<int64_t>(s)) && (source_pos >= 0);
      shifted[s][t] = valid ? history[static_cast<size_t>(source_pos)] : eos;
      if (history[t] == eos) prev_eos = static_cast<int64_t>(t);
    }
  }

  for (size_t i = 0; i < n; ++i) {
    const size_t t = ctx + i;
    uint64_t* row = out + i * heads;
    for (uint32_t ngram = 2; ngram <= cfg_.ngram_size; ++ngram) {
      const uint32_t start = (ngram - 2) * cfg_.heads_per_ngram;
      const uint32_t end = start + cfg_.heads_per_ngram;
      int64_t mixed = MulWrapped(shifted[0][t], cfg_.layer_multipliers[0]);
      for (uint32_t pos = 1; pos < ngram; ++pos) {
        const int64_t term = MulWrapped(shifted[pos][t], cfg_.layer_multipliers[pos]);
        mixed = static_cast<int64_t>(static_cast<uint64_t>(mixed) ^ static_cast<uint64_t>(term));
      }
      (void)Wrap;
      for (uint32_t h = start; h < end; ++h) {
        const int64_t idx = FloorMod(mixed, cfg_.head_vocab_sizes[h]);
        row[h] = static_cast<uint64_t>(idx) + cfg_.head_offsets[h];
      }
    }
  }
}

void PleIndexer::AdvanceContext(std::vector<uint32_t>& context, const uint32_t* tokens,
                                size_t n) const {
  const size_t ctx = cfg_.context_len();
  if (context.size() != ctx) context.assign(ctx, cfg_.eos_token_id);
  if (n >= ctx) {
    for (size_t i = 0; i < ctx; ++i) context[i] = tokens[n - ctx + i];
    return;
  }
  for (size_t i = 0; i + n < ctx; ++i) context[i] = context[i + n];
  for (size_t i = 0; i < n; ++i) context[ctx - n + i] = tokens[i];
}

void PleIndexer::RowToShard(uint64_t row, uint32_t& shard, uint64_t& offset) const {
  shard = static_cast<uint32_t>(row / cfg_.rows_per_shard);
  offset = row % cfg_.rows_per_shard;
}

}  // namespace tmade
