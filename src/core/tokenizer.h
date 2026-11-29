#pragma once
// Taylormade tokenizer - Qwen3.8-Flash-Next byte-level BPE.
//
// Loads the flat files produced by scripts/build_tokenizer_txt.py (no JSON parser in
// the engine). Pre-tokenisation reproduces the Qwen Split regex for ASCII input:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N}
//   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// Non-ASCII letters/marks are not yet classified (they fall to the punctuation rule),
// so non-ASCII text is a known gap recorded in the report.

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace tmade {

class Tokenizer {
 public:
  bool Load(const std::string& dir, std::string& err);

  std::vector<uint32_t> Encode(const std::string& text) const;
  std::string Decode(const std::vector<uint32_t>& ids) const;

  // Split only, exposed for tests.
  std::vector<std::string> SplitPieces(const std::string& text) const;

  uint32_t vocab_size() const { return static_cast<uint32_t>(vocab_.size()); }
  uint32_t merges_size() const { return static_cast<uint32_t>(merges_.size()); }

  uint32_t id_for(const std::string& token) const;
  // Special tokens live in specials.txt, not vocab.txt, so id_for() misses them.
  uint32_t special_id(const std::string& token) const;

 private:
  std::vector<uint32_t> EncodePiece(const std::string& piece) const;

  std::unordered_map<std::string, uint32_t> vocab_;             // token -> id
  std::unordered_map<std::string, uint32_t> merges_;            // "a b" -> rank
  std::unordered_map<std::string, uint32_t> specials_;          // "<|im_start|>" -> id
  std::vector<std::string> id_to_token_;                        // id -> token
  std::string byte_to_char_[256];                               // GPT-2 byte -> UTF-8
  std::unordered_map<std::string, uint8_t> char_to_byte_;       // UTF-8 char -> byte
};

}  // namespace tmade
