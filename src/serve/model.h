#pragma once
// Taylormade model seam. The server speaks to this interface, so wiring the real
// .n22 graph later is a drop-in replacement (SPEC-002 §4 backend seam).

#include <cstdint>
#include <string>
#include <vector>

namespace tmade {

class IModel {
 public:
  virtual ~IModel() = default;
  virtual std::string Name() const = 0;
  virtual uint32_t VocabSize() const = 0;
  virtual uint32_t EosId() const = 0;
  // Logits over the vocabulary for the next token given the full token history.
  virtual std::vector<float> Logits(const std::vector<uint32_t>& ids) = 0;
};

// Plumbing-only model: emits a fixed token cycle so the tokenizer, sampler, chat
// template and SSE path can be exercised deterministically without weights.
class StubModel : public IModel {
 public:
  StubModel(std::vector<uint32_t> pattern, uint32_t vocab, uint32_t eos, std::string name)
      : pattern_(std::move(pattern)), vocab_(vocab), eos_(eos), name_(std::move(name)) {}

  std::string Name() const override { return name_; }
  uint32_t VocabSize() const override { return vocab_; }
  uint32_t EosId() const override { return eos_; }

  std::vector<float> Logits(const std::vector<uint32_t>& ids) override {
    std::vector<float> out(vocab_, 0.0f);
    if (pattern_.empty()) return out;
    uint32_t pick = pattern_[ids.size() % pattern_.size()];
    if (pick < vocab_) out[pick] = 8.0f;  // dominant logit; temp 0 is an argmax
    return out;
  }

 private:
  std::vector<uint32_t> pattern_;
  uint32_t vocab_ = 0;
  uint32_t eos_ = 0;
  std::string name_;
};

}  // namespace tmade
