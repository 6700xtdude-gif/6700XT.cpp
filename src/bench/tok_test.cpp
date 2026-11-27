// Taylormade - tokenizer oracle test.
//
// Reads specs/tokenizer_vectors.txt (text<TAB>comma-separated ids) produced from the
// HF reference implementation, encodes each line, and requires an exact id match plus
// a decode round-trip. Exit 0 only when every vector matches.

#include "core/tokenizer.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  using namespace tmade;

  Tokenizer tok;
  std::string err;
  if (!tok.Load("tokenizer", err)) {
    fprintf(stderr, "tokenizer load failed: %s\n", err.c_str());
    return 1;
  }
  printf("[tok] vocab=%u merges=%u specials ok\n", tok.vocab_size(), tok.merges_size());

  const char* path = argc > 1 ? argv[1] : "specs/tokenizer_vectors.txt";
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    fprintf(stderr, "cannot open %s\n", path);
    return 1;
  }

  std::string line;
  int total = 0, pass = 0;
  while (std::getline(f, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    size_t tab = line.rfind('\t');
    if (tab == std::string::npos) continue;
    std::string text = line.substr(0, tab);
    std::string ids_csv = line.substr(tab + 1);

    std::vector<uint32_t> expected;
    size_t pos = 0;
    while (pos < ids_csv.size()) {
      size_t comma = ids_csv.find(',', pos);
      std::string num = ids_csv.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
      expected.push_back(static_cast<uint32_t>(std::stoul(num)));
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }

    auto got = tok.Encode(text);
    std::string round = tok.Decode(got);
    bool ids_ok = (got == expected);
    // NFC is applied before encoding, so a decomposed (NFD) input decodes back to its
    // composed form. Accept that, but require the decode to be stable under re-encoding.
    bool round_exact = (round == text);
    bool round_ok = round_exact || (tok.Encode(round) == got);
    ++total;
    if (ids_ok && round_ok) ++pass;
    printf("  %-58s %s%s%s\n", ("\"" + text + "\"").c_str(), ids_ok ? "ids-ok" : "IDS-MISMATCH",
           round_ok ? " round-ok" : " ROUND-MISMATCH",
           (round_ok && !round_exact) ? " (nfc-normalised)" : "");
    if (!ids_ok) {
      printf("      pieces  :");
      for (const auto& pc : tok.SplitPieces(text)) printf(" [%s]", pc.c_str());
      printf("\n");
      printf("      expected:");
      for (uint32_t v : expected) printf(" %u", v);
      printf("\n      got     :");
      for (uint32_t v : got) printf(" %u", v);
      printf("\n");
    }
  }

  printf("[tok] %d/%d vectors exact\n", pass, total);
  return (pass == total && total > 0) ? 0 : 2;
}
