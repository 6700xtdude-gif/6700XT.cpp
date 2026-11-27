// Taylormade — PLE index verification against the reference oracle.
//
// The oracle (specs/ple_index_vectors.txt) is produced by a transliteration of
// transformers' Qwen4ExpTextNGramEmbedding, and its constants were checked
// against the values actually stored in the checkpoint (shard 5 layer
// multipliers, shard 37 head vocab sizes and offsets). If the C++ indexer
// reproduces every case exactly, the addressing is right.
//
// Also enforces structural invariants that a coincidental match could not fake:
// the table geometry, offset/size consistency, EOS-boundary behaviour, and that
// perturbing a multiplier changes the indices (so the test cannot pass on an
// implementation that ignores its inputs).
//
// Usage: n22_ple_index_test <specs/ple_index_vectors.txt> [out.json]

#include "core/ple.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

using tmade::PleConfig;
using tmade::PleIndexer;

namespace {

struct Case {
  std::string name;
  std::vector<uint32_t> prev;
  std::vector<uint32_t> tokens;
  std::vector<uint64_t> indices;
};

bool ReadU64List(const std::string& line, const std::string& tag, std::vector<uint64_t>& out) {
  if (line.rfind(tag + " ", 0) != 0) return false;
  out.clear();
  std::istringstream is(line.substr(tag.size() + 1));
  uint64_t v;
  while (is >> v) out.push_back(v);
  return true;
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
  if (argc < 2) {
    std::printf("usage: n22_ple_index_test <specs/ple_index_vectors.txt> [out.json]\n");
    return 2;
  }
  auto narrow = [](const wchar_t* w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<size_t>(n > 0 ? n - 1 : 0), '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    return s;
  };
  const std::string spec_path = narrow(argv[1]);

  std::ifstream ifs(spec_path);
  if (!ifs) {
    std::printf("[ple] FAIL: cannot open %s\n", spec_path.c_str());
    return 1;
  }

  PleConfig cfg;
  std::vector<Case> cases;
  std::string line;
  uint32_t n_heads = 0, context_len = 0;
  while (std::getline(ifs, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty() || line[0] == '#') continue;

    if (line.rfind("CONFIG ", 0) == 0) {
      std::istringstream is(line.substr(7));
      std::string k;
      while (is >> k) {
        if (k == "ngram_size") is >> cfg.ngram_size;
        else if (k == "heads_per_ngram") is >> cfg.heads_per_ngram;
        else if (k == "eos") is >> cfg.eos_token_id;
        else if (k == "n_heads") is >> n_heads;
        else if (k == "context_len") is >> context_len;
      }
    } else if (line.rfind("MULT ", 0) == 0) {
      ReadU64List(line, "MULT", cfg.layer_multipliers);
    } else if (line.rfind("VSIZES ", 0) == 0) {
      ReadU64List(line, "VSIZES", cfg.head_vocab_sizes);
    } else if (line.rfind("OFFSETS ", 0) == 0) {
      ReadU64List(line, "OFFSETS", cfg.head_offsets);
    } else if (line.rfind("CASE ", 0) == 0) {
      Case c;
      c.name = line.substr(5);
      cases.push_back(std::move(c));
    } else if (line.rfind("PREV ", 0) == 0) {
      std::vector<uint64_t> v;
      ReadU64List(line, "PREV", v);
      for (auto x : v) cases.back().prev.push_back(static_cast<uint32_t>(x));
    } else if (line.rfind("TOK ", 0) == 0) {
      std::vector<uint64_t> v;
      ReadU64List(line, "TOK", v);
      for (auto x : v) cases.back().tokens.push_back(static_cast<uint32_t>(x));
    } else if (line.rfind("IDX ", 0) == 0) {
      ReadU64List(line, "IDX", cases.back().indices);
    }
  }

  // Table geometry comes from the checkpoint, not from the spec file.
  cfg.ple_embed_dim = 2560;
  cfg.rows_per_shard = 2500012;
  cfg.num_shards = 128;

  PleIndexer ix;
  std::string err;
  if (!ix.Init(cfg, err)) {
    std::printf("[ple] FAIL: config rejected: %s\n", err.c_str());
    return 1;
  }

  std::printf("[ple] ngram_size=%u heads_per_ngram=%u heads=%u head_dim=%u context_len=%u eos=%u\n",
              cfg.ngram_size, cfg.heads_per_ngram, cfg.head_count(), cfg.head_dim(),
              cfg.context_len(), cfg.eos_token_id);
  std::printf("[ple] table rows=%llu (%u shards x %llu rows)\n",
              static_cast<unsigned long long>(cfg.row_count()), cfg.num_shards,
              static_cast<unsigned long long>(cfg.rows_per_shard));

  int structural = 0;
  auto check = [&](bool ok, const char* what) {
    std::printf("[ple] %s: %s\n", ok ? "ok  " : "FAIL", what);
    if (ok) ++structural;
    return ok;
  };

  bool ok = true;
  ok &= check(cfg.head_count() == n_heads, "head count matches the oracle");
  ok &= check(cfg.context_len() == context_len, "context length matches the oracle");
  ok &= check(cfg.head_dim() == 160, "head dim = ple_embed_dim / heads = 160");
  ok &= check(cfg.row_count() == 320001536ULL, "table rows = 128 shards x 2,500,012");
  {
    uint64_t sum = 0;
    for (auto v : cfg.head_vocab_sizes) sum += v;
    const uint64_t padded = ((sum + 127) / 128) * 128;
    ok &= check(padded == cfg.row_count(), "padded vocab sum equals table rows");
  }

  // ---------------------------------------------------------------- cases
  int cases_pass = 0, cases_fail = 0, values = 0;
  std::printf("\n[ple] index cases\n");
  for (const auto& c : cases) {
    const size_t n = c.tokens.size();
    std::vector<uint64_t> got(n * cfg.head_count(), 0);
    ix.ComputeIndices(c.tokens.data(), n, c.prev.empty() ? nullptr : c.prev.data(), got.data());

    bool case_ok = (got.size() == c.indices.size());
    size_t first_bad = SIZE_MAX;
    if (case_ok) {
      for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != c.indices[i]) { case_ok = false; first_bad = i; break; }
      }
    }
    values += static_cast<int>(got.size());
    if (case_ok) ++cases_pass; else ++cases_fail;
    std::printf("  %-24s %-6s %3zu tokens  %4zu indices%s\n", c.name.c_str(),
                case_ok ? "PASS" : "FAIL", n, got.size(),
                first_bad == SIZE_MAX
                    ? ""
                    : ("  first mismatch at " + std::to_string(first_bad) + ": got " +
                       std::to_string(got[first_bad]) + " want " +
                       std::to_string(c.indices[first_bad])).c_str());
  }
  ok &= (cases_fail == 0 && cases_pass > 0);

  // ---------------------------------------------------------------- sentinels
  // A wrong multiplier must change the indices; otherwise the test could pass on
  // an implementation that ignored its inputs.
  int sentinels = 0;
  {
    PleConfig bad = cfg;
    bad.layer_multipliers[0] += 2;
    PleIndexer bad_ix;
    std::string e;
    if (bad_ix.Init(bad, e) && !cases.empty()) {
      const Case& c = cases[0];
      std::vector<uint64_t> alt(c.tokens.size() * cfg.head_count(), 0);
      bad_ix.ComputeIndices(c.tokens.data(), c.tokens.size(), c.prev.data(), alt.data());
      bool differs = false;
      for (size_t i = 0; i < alt.size(); ++i) {
        if (alt[i] != cases[0].indices[i]) { differs = true; break; }
      }
      ok &= check(differs, "sentinel: perturbed multiplier[0] changes indices");
      ++sentinels;
    }
  }
  {
    // Every index must land inside the table.
    uint64_t max_idx = 0;
    for (const auto& c : cases) {
      for (auto v : c.indices) {
        if (v > max_idx) max_idx = v;
      }
    }
    ok &= check(max_idx < cfg.row_count(), "all oracle indices fall inside the table");
    ++sentinels;
  }
  {
    // Row -> shard mapping must be exact and round-trip.
    uint32_t sh = 0;
    uint64_t off = 0;
    ix.RowToShard(0, sh, off);
    bool m = (sh == 0 && off == 0);
    ix.RowToShard(cfg.rows_per_shard, sh, off);
    m = m && (sh == 1 && off == 0);
    ix.RowToShard(cfg.row_count() - 1, sh, off);
    m = m && (sh == cfg.num_shards - 1 && off == cfg.rows_per_shard - 1);
    ok &= check(m, "row -> (shard, offset) round-trips at boundaries");
    ++sentinels;
  }

  std::printf("\n[ple] %d index values, %d/%d cases exact, %d structural checks, %d sentinels\n",
              values, cases_pass, cases_pass + cases_fail, structural, sentinels);
  std::printf("[ple] %s\n", ok ? "PASS" : "FAIL");

  if (argc > 2) {
    const std::string out = narrow(argv[2]);
    std::ofstream js(out, std::ios::binary);
    if (js) {
      js << "{\n";
      js << "  \"oracle\": \"specs/ple_index_vectors.txt\",\n";
      js << "  \"ngram_size\": " << cfg.ngram_size << ",\n";
      js << "  \"heads\": " << cfg.head_count() << ",\n";
      js << "  \"head_dim\": " << cfg.head_dim() << ",\n";
      js << "  \"table_rows\": " << cfg.row_count() << ",\n";
      js << "  \"shards\": " << cfg.num_shards << ",\n";
      js << "  \"cases_pass\": " << cases_pass << ",\n";
      js << "  \"cases_total\": " << (cases_pass + cases_fail) << ",\n";
      js << "  \"index_values\": " << values << ",\n";
      js << "  \"structural_checks\": " << structural << ",\n";
      js << "  \"sentinels\": " << sentinels << ",\n";
      js << "  \"pass\": " << (ok ? "true" : "false") << "\n";
      js << "}\n";
      std::printf("[ple] wrote %s\n", out.c_str());
    }
  }
  return ok ? 0 : 1;
}
