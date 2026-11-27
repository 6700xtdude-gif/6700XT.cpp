#include "core/tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>

namespace tmade {
namespace {

inline bool IsAsciiLetter(unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
inline bool IsAsciiDigit(unsigned char c) { return c >= '0' && c <= '9'; }
inline bool IsSpace(unsigned char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}
inline char Lower(char c) { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c; }

bool StartsWithCi(const std::string& s, size_t pos, const char* lit) {
  size_t n = std::strlen(lit);
  if (pos + n > s.size()) return false;
  for (size_t i = 0; i < n; ++i) {
    if (Lower(s[pos + i]) != Lower(lit[i])) return false;
  }
  return true;
}

void AppendUtf8(std::string& out, uint32_t cp) {
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

}  // namespace

bool Tokenizer::Load(const std::string& dir, std::string& err) {
  // GPT-2 byte -> unicode mapping.
  std::vector<int> bs;
  for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
  for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
  for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
  std::vector<int> cs = bs;
  int32_t extra = 0;
  for (int b = 0; b < 256; ++b) {
    if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
      bs.push_back(b);
      cs.push_back(256 + extra);
      ++extra;
    }
  }
  for (size_t i = 0; i < bs.size(); ++i) {
    std::string ch;
    AppendUtf8(ch, static_cast<uint32_t>(cs[i]));
    byte_to_char_[bs[i]] = ch;
    char_to_byte_[ch] = static_cast<uint8_t>(bs[i]);
  }

  auto read_lines = [&](const char* name, std::vector<std::string>& out) {
    std::ifstream f(dir + "/" + name, std::ios::binary);
    if (!f) {
      err = std::string("cannot open ") + name + " in " + dir;
      return false;
    }
    std::string line;
    while (std::getline(f, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (!line.empty()) out.push_back(line);
    }
    return true;
  };

  std::vector<std::string> lines;
  if (!read_lines("vocab.txt", lines)) return false;
  for (const auto& ln : lines) {
    size_t tab = ln.rfind('\t');
    if (tab == std::string::npos) continue;
    uint32_t id = static_cast<uint32_t>(std::stoul(ln.substr(tab + 1)));
    vocab_.emplace(ln.substr(0, tab), id);
    if (id_to_token_.size() <= id) id_to_token_.resize(id + 1);
    id_to_token_[id] = ln.substr(0, tab);
  }

  lines.clear();
  if (!read_lines("merges.txt", lines)) return false;
  for (const auto& ln : lines) {
    size_t tab = ln.rfind('\t');
    if (tab == std::string::npos) continue;
    merges_.emplace(ln.substr(0, tab), static_cast<uint32_t>(std::stoul(ln.substr(tab + 1))));
  }

  lines.clear();
  if (!read_lines("specials.txt", lines)) return false;
  for (const auto& ln : lines) {
    size_t tab = ln.rfind('\t');
    if (tab == std::string::npos) continue;
    specials_.emplace(ln.substr(0, tab), static_cast<uint32_t>(std::stoul(ln.substr(tab + 1))));
  }

  if (vocab_.empty() || merges_.empty()) {
    err = "tokenizer tables empty";
    return false;
  }
  return true;
}

std::vector<std::string> Tokenizer::SplitPieces(const std::string& s) const {
  std::vector<std::string> out;
  size_t i = 0;
  const size_t n = s.size();
  while (i < n) {
    unsigned char c = static_cast<unsigned char>(s[i]);

    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (c == '\'') {
      static const char* kForms[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
      size_t best = 0;
      for (const char* f : kForms) {
        size_t len = std::strlen(f);
        if (StartsWithCi(s, i, f)) best = std::max(best, len);
      }
      if (best > 0) {
        out.push_back(s.substr(i, best));
        i += best;
        continue;
      }
    }

    // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    {
      size_t start = i;
      size_t j = i;
      if (c != '\r' && c != '\n' && !IsAsciiLetter(c) && !IsAsciiDigit(c) && i + 1 < n &&
          IsAsciiLetter(static_cast<unsigned char>(s[i + 1]))) {
        j = i + 1;
      }
      if (IsAsciiLetter(static_cast<unsigned char>(s[j]))) {
        while (j < n && IsAsciiLetter(static_cast<unsigned char>(s[j]))) ++j;
        out.push_back(s.substr(start, j - start));
        i = j;
        continue;
      }
    }

    // 3. \p{N}
    if (IsAsciiDigit(c)) {
      out.push_back(s.substr(i, 1));
      ++i;
      continue;
    }

    // 4. ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    {
      size_t start = i;
      size_t j = i;
      if (c == ' ') j = i + 1;
      size_t run = j;
      while (run < n) {
        unsigned char d = static_cast<unsigned char>(s[run]);
        if (IsSpace(d) || IsAsciiLetter(d) || IsAsciiDigit(d)) break;
        ++run;
      }
      if (run > j) {
        while (run < n && (s[run] == '\r' || s[run] == '\n')) ++run;
        out.push_back(s.substr(start, run - start));
        i = run;
        continue;
      }
    }

    // 5. \s*[\r\n]+  -- greedy \s* leaves at least one newline, so the match runs
    // through the last newline in the whitespace run.
    {
      size_t j = i;
      size_t last_nl = std::string::npos;
      while (j < n) {
        unsigned char d = static_cast<unsigned char>(s[j]);
        if (!IsSpace(d)) break;
        if (d == '\r' || d == '\n') last_nl = j;
        ++j;
      }
      if (last_nl != std::string::npos) {
        out.push_back(s.substr(i, last_nl - i + 1));
        i = last_nl + 1;
        continue;
      }
    }

    // 6/7. \s+(?!\S)  then  \s+
    if (IsSpace(c)) {
      size_t j = i;
      while (j < n && IsSpace(static_cast<unsigned char>(s[j]))) ++j;
      // \s+(?!\S) backtracks: the run may only end where the next char is not \S
      // (whitespace or end of input), so a run followed by text yields all but its
      // last whitespace character.
      if (j < n && (j - i) >= 2) {
        out.push_back(s.substr(i, (j - i) - 1));
        i = j - 1;
        continue;
      }
      out.push_back(s.substr(i, j - i));
      i = j;
      continue;
    }

    // Fallback: unknown byte (non-ASCII) - emit as its own piece.
    out.push_back(s.substr(i, 1));
    ++i;
  }
  return out;
}

std::vector<uint32_t> Tokenizer::EncodePiece(const std::string& piece) const {
  std::vector<std::string> syms;
  syms.reserve(piece.size());
  for (unsigned char b : piece) syms.push_back(byte_to_char_[b]);

  while (syms.size() > 1) {
    uint32_t best_rank = UINT32_MAX;
    size_t best_at = SIZE_MAX;
    for (size_t i = 0; i + 1 < syms.size(); ++i) {
      auto it = merges_.find(syms[i] + " " + syms[i + 1]);
      if (it != merges_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_at = i;
      }
    }
    if (best_at == SIZE_MAX) break;
    syms[best_at] += syms[best_at + 1];
    syms.erase(syms.begin() + best_at + 1);
  }

  std::vector<uint32_t> ids;
  ids.reserve(syms.size());
  for (const auto& s : syms) {
    auto it = vocab_.find(s);
    if (it != vocab_.end()) ids.push_back(it->second);
  }
  return ids;
}

std::vector<uint32_t> Tokenizer::Encode(const std::string& text) const {
  std::vector<uint32_t> ids;
  // Special tokens are matched first, like the HF AddedVocabulary.
  size_t i = 0;
  std::string plain;
  auto flush_plain = [&]() {
    if (plain.empty()) return;
    for (const auto& piece : SplitPieces(plain)) {
      auto got = EncodePiece(piece);
      ids.insert(ids.end(), got.begin(), got.end());
    }
    plain.clear();
  };
  while (i < text.size()) {
    bool matched = false;
    if (text[i] == '<') {
      for (const auto& [content, id] : specials_) {
        if (text.compare(i, content.size(), content) == 0) {
          flush_plain();
          ids.push_back(id);
          i += content.size();
          matched = true;
          break;
        }
      }
    }
    if (!matched) plain.push_back(text[i++]);
  }
  flush_plain();
  return ids;
}

std::string Tokenizer::Decode(const std::vector<uint32_t>& ids) const {
  std::string out;
  for (uint32_t id : ids) {
    if (id >= id_to_token_.size()) continue;
    const std::string& tok = id_to_token_[id];
    // Walk the token as UTF-8 chars, mapping each back to its byte.
    size_t i = 0;
    while (i < tok.size()) {
      size_t len = 1;
      unsigned char c = static_cast<unsigned char>(tok[i]);
      if ((c & 0xE0) == 0xC0) len = 2;
      else if ((c & 0xF0) == 0xE0) len = 3;
      else if ((c & 0xF8) == 0xF0) len = 4;
      std::string ch = tok.substr(i, len);
      auto it = char_to_byte_.find(ch);
      if (it != char_to_byte_.end()) out.push_back(static_cast<char>(it->second));
      else out += ch;
      i += len;
    }
  }
  return out;
}

uint32_t Tokenizer::id_for(const std::string& token) const {
  auto it = vocab_.find(token);
  return it == vocab_.end() ? UINT32_MAX : it->second;
}

}  // namespace tmade
