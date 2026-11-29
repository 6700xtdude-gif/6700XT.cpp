#include "core/tokenizer.h"

#include "core/unicode_class.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>

namespace tmade {
namespace {

inline bool IsAsciiLetter(unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
inline bool IsAsciiDigit(unsigned char c) { return c >= '0' && c <= '9'; }
inline char Lower(char c) { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c; }

bool InRanges(const Range* r, size_t n, uint32_t cp) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    size_t mid = lo + (hi - lo) / 2;
    if (cp < r[mid].lo) hi = mid;
    else if (cp > r[mid].hi) lo = mid + 1;
    else return true;
  }
  return false;
}

bool IsLetterCp(uint32_t cp) {
  return cp < 0x80 ? IsAsciiLetter(static_cast<unsigned char>(cp))
                   : InRanges(kLetterRanges, kLetterRanges_count, cp);
}
bool IsMarkCp(uint32_t cp) {
  return cp >= 0x80 && InRanges(kMarkRanges, kMarkRanges_count, cp);
}
bool IsNumberCp(uint32_t cp) {
  return cp < 0x80 ? IsAsciiDigit(static_cast<unsigned char>(cp))
                   : InRanges(kNumberRanges, kNumberRanges_count, cp);
}
bool IsSpaceCp(uint32_t cp) { return InRanges(kSpaceRanges, kSpaceRanges_count, cp); }

size_t DecodeUtf8(const std::string& s, size_t i, uint32_t& cp) {
  unsigned char c = static_cast<unsigned char>(s[i]);
  if (c < 0x80) { cp = c; return 1; }
  if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
    cp = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
    return 2;
  }
  if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
    cp = ((c & 0x0Fu) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
         (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
    return 3;
  }
  if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
    cp = ((c & 0x07u) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
         ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
         (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
    return 4;
  }
  cp = c;  // invalid byte: treat as a single codepoint
  return 1;
}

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

// Qwen's tokenizer normalizes to NFC before splitting. Windows ships an exact
// implementation, so we do not carry decomposition/composition tables.
std::string NfcNormalize(const std::string& in) {
  if (in.empty()) return in;
  int wlen = MultiByteToWideChar(CP_UTF8, 0, in.data(), static_cast<int>(in.size()), nullptr, 0);
  if (wlen <= 0) return in;
  std::wstring w(static_cast<size_t>(wlen), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, in.data(), static_cast<int>(in.size()), w.data(), wlen);

  int need = NormalizeString(NormalizationC, w.data(), wlen, nullptr, 0);
  if (need <= 0) return in;
  std::wstring norm(static_cast<size_t>(need), L'\0');
  int got = NormalizeString(NormalizationC, w.data(), wlen, norm.data(), need);
  if (got <= 0) return in;
  norm.resize(static_cast<size_t>(got));

  int blen = WideCharToMultiByte(CP_UTF8, 0, norm.data(), static_cast<int>(norm.size()), nullptr, 0,
                                 nullptr, nullptr);
  if (blen <= 0) return in;
  std::string out(static_cast<size_t>(blen), '\0');
  WideCharToMultiByte(CP_UTF8, 0, norm.data(), static_cast<int>(norm.size()), out.data(), blen,
                      nullptr, nullptr);
  return out;
}

struct Cp {
  uint32_t cp;
  size_t off;
  size_t len;
};

}  // namespace

bool Tokenizer::Load(const std::string& dir, std::string& err) {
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
    const uint32_t id = static_cast<uint32_t>(std::stoul(ln.substr(tab + 1)));
    specials_.emplace(ln.substr(0, tab), id);
    if (id_to_token_.size() <= id) id_to_token_.resize(id + 1);  // render specials in Decode()
    id_to_token_[id] = ln.substr(0, tab);
  }

  if (vocab_.empty() || merges_.empty()) {
    err = "tokenizer tables empty";
    return false;
  }
  return true;
}

std::vector<std::string> Tokenizer::SplitPieces(const std::string& s) const {
  // Decode to codepoints once; all regex classes are then Unicode-correct.
  std::vector<Cp> cps;
  for (size_t i = 0; i < s.size();) {
    uint32_t cp = 0;
    size_t len = DecodeUtf8(s, i, cp);
    cps.push_back({cp, i, len});
    i += len;
  }
  const size_t n = cps.size();
  auto piece = [&](size_t a, size_t b) {
    size_t start = cps[a].off;
    size_t end = (b < n) ? cps[b].off : s.size();
    return s.substr(start, end - start);
  };

  std::vector<std::string> out;
  size_t i = 0;
  while (i < n) {
    const uint32_t c = cps[i].cp;

    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (c == '\'') {
      static const char* kForms[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
      size_t best = 0;
      for (const char* f : kForms) {
        size_t len = std::strlen(f);
        if (StartsWithCi(s, cps[i].off, f)) best = std::max(best, len);
      }
      if (best > 0) {
        out.push_back(s.substr(cps[i].off, best));
        // advance past the consumed codepoints (all ASCII)
        size_t target = cps[i].off + best;
        while (i < n && cps[i].off < target) ++i;
        continue;
      }
    }

    // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    {
      size_t j = i;
      const bool prefixable = (c != '\r' && c != '\n' && !IsLetterCp(c) && !IsNumberCp(c));
      if (prefixable && i + 1 < n && IsLetterCp(cps[i + 1].cp)) j = i + 1;
      if (IsLetterCp(cps[j].cp)) {
        size_t k = j;
        while (k < n && (IsLetterCp(cps[k].cp) || IsMarkCp(cps[k].cp))) ++k;
        out.push_back(piece(i, k));
        i = k;
        continue;
      }
    }

    // 3. \p{N}
    if (IsNumberCp(c)) {
      out.push_back(piece(i, i + 1));
      ++i;
      continue;
    }

    // 4. ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    {
      size_t j = i;
      if (c == ' ') j = i + 1;
      size_t run = j;
      while (run < n) {
        uint32_t d = cps[run].cp;
        if (IsSpaceCp(d) || IsLetterCp(d) || IsMarkCp(d) || IsNumberCp(d)) break;
        ++run;
      }
      if (run > j) {
        while (run < n && (cps[run].cp == '\r' || cps[run].cp == '\n')) ++run;
        out.push_back(piece(i, run));
        i = run;
        continue;
      }
    }

    // 5. \s*[\r\n]+
    {
      size_t j = i;
      size_t last_nl = SIZE_MAX;
      while (j < n && IsSpaceCp(cps[j].cp)) {
        if (cps[j].cp == '\r' || cps[j].cp == '\n') last_nl = j;
        ++j;
      }
      if (last_nl != SIZE_MAX) {
        out.push_back(piece(i, last_nl + 1));
        i = last_nl + 1;
        continue;
      }
    }

    // 6/7. \s+(?!\S) then \s+ (backtracking: all but the last whitespace char)
    if (IsSpaceCp(c)) {
      size_t j = i;
      while (j < n && IsSpaceCp(cps[j].cp)) ++j;
      if (j < n && (j - i) >= 2) {
        out.push_back(piece(i, j - 1));
        i = j - 1;
        continue;
      }
      out.push_back(piece(i, j));
      i = j;
      continue;
    }

    // No rule matched: emit this codepoint alone.
    out.push_back(piece(i, i + 1));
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

std::vector<uint32_t> Tokenizer::Encode(const std::string& raw_text) const {
  const std::string text = NfcNormalize(raw_text);
  std::vector<uint32_t> ids;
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

uint32_t Tokenizer::special_id(const std::string& token) const {
  auto it = specials_.find(token);
  return it == specials_.end() ? UINT32_MAX : it->second;
}

}  // namespace tmade
