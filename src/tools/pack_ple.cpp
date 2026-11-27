// Taylormade — build the PLE n-gram row store from the real checkpoint.
//
// The table is 128 stacked tensors, `ple_embedding.ngram_embedding.shard_0..127.weight`,
// each [2500012, 160] BF16, spread across file shards 5..37 in ascending tensor order.
// Row order in the store is tensor order, so the concat is linear — but the tensor
// index is NOT the file shard index (shard_0 lives in file 5), which is why ordering
// is resolved from the cached map and then re-checked against each file on open.
//
// Two properties this tool is built around:
//   * It streams. Each tensor is appended in row chunks (65536 rows = 20 MB), so peak
//     memory is one chunk, not the 800 MB tensor or the 102 GB table.
//   * It verifies before it deletes. --delete-shards removes a source only after the
//     store has been reopened and sampled rows compared byte-for-byte against it.
//
// Usage:
//   n22_pack_ple <map.json> <shards_dir> <out.pler>
//                 [--tensors 0-127] [--sample N] [--expect-rows N] [--json report.json]
//                 [--delete-shards] [--dry-run]

#include "io/safetensors.h"
#include "pack/ple_store.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace fs = std::filesystem;
using namespace tmade;

namespace {

constexpr uint64_t kChunkRows = 65536;

struct PleTensor {
  uint32_t index = 0;
  uint32_t file_shard = 0;
  uint64_t rows = 0;
  uint32_t dim = 0;
  std::string dtype;
  std::string shard_file;  // authoritative name from the map: model-00005-of-00131...
  std::string name;
};

std::string Narrow(const wchar_t* w) {
  int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
  std::string s(static_cast<size_t>(n > 0 ? n - 1 : 0), '\0');
  if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
  return s;
}

std::string ShardFileName(uint32_t index, uint32_t total) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "model-%05u-of-%05u.safetensors", index, total);
  return buf;
}

// Reads the tensor -> shard/shape map without a JSON dependency. The map is a flat
// object of "name": {"shard": ..., "dtype": ..., "shape": [r, c], ...}, so a forward
// scan from each ngram key finds its own value fields.
bool ScanPleMap(const std::string& map_path, std::vector<PleTensor>& out, uint32_t& total_shards,
                std::string& err) {
  std::ifstream ifs(map_path, std::ios::binary);
  if (!ifs) {
    err = "cannot open " + map_path;
    return false;
  }
  const std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  if (text.empty()) {
    err = "empty map file";
    return false;
  }

  const std::string needle = "ngram_embedding.shard_";
  size_t pos = 0;
  while ((pos = text.find(needle, pos)) != std::string::npos) {
    size_t p = pos + needle.size();
    const size_t d0 = p;
    while (p < text.size() && std::isdigit(static_cast<unsigned char>(text[p]))) ++p;
    if (p == d0 || text.compare(p, 8, ".weight\"") != 0) {
      pos = p;
      continue;
    }
    PleTensor t;
    t.index = static_cast<uint32_t>(std::stoul(text.substr(d0, p - d0)));

    // Value fields follow the key. Bound the search so a malformed map cannot make
    // us attribute the next tensor's shape to this one.
    const size_t limit = std::min(text.size(), p + 1024);
    const size_t sp = text.find("\"shape\": [", p);
    const size_t sh = text.find("\"shard\": \"model-", p);
    const size_t dt = text.find("\"dtype\": \"", p);
    if (sp == std::string::npos || sh == std::string::npos || dt == std::string::npos ||
        sp > limit || sh > limit || dt > limit) {
      err = "malformed map entry near tensor index " + std::to_string(t.index);
      return false;
    }

    size_t q = sp + 10;
    uint64_t nums[2] = {0, 0};
    for (int k = 0; k < 2; ++k) {
      while (q < text.size() && !std::isdigit(static_cast<unsigned char>(text[q]))) ++q;
      size_t z0 = q;
      while (q < text.size() && std::isdigit(static_cast<unsigned char>(text[q]))) ++q;
      if (z0 == q) {
        err = "malformed shape near tensor index " + std::to_string(t.index);
        return false;
      }
      nums[k] = std::stoull(text.substr(z0, q - z0));
    }
    t.rows = nums[0];
    t.dim = static_cast<uint32_t>(nums[1]);

    size_t z = sh + 16;
    size_t z0 = z;
    while (z < text.size() && std::isdigit(static_cast<unsigned char>(text[z]))) ++z;
    if (z0 == z) {
      err = "malformed shard field near tensor index " + std::to_string(t.index);
      return false;
    }
    t.file_shard = static_cast<uint32_t>(std::stoul(text.substr(z0, z - z0)));
    total_shards = std::max(total_shards, t.file_shard);

    // Take the whole filename from the map rather than rebuilding it. The shard count
    // (131) is not the same as the highest shard this table touches (37), and deriving
    // one from the other silently looks for model-00005-of-00037.safetensors.
    const size_t f0 = sh + 10;  // past `"shard": "`
    const size_t f1 = text.find('"', f0);
    if (f1 == std::string::npos || f1 <= f0 || f1 - f0 > 96) {
      err = "malformed shard filename near tensor index " + std::to_string(t.index);
      return false;
    }
    t.shard_file = text.substr(f0, f1 - f0);

    const size_t dt0 = dt + 10;  // past `"dtype": "`
    const size_t dt1 = text.find('"', dt0);
    t.dtype = text.substr(dt0, dt1 - dt0);

    // The key runs between its own quotes. Parsing it as a quoted string avoids
    // off-by-one arithmetic against the `.weight` suffix.
    const size_t key_open = text.rfind('"', pos);
    const size_t key_close = text.find('"', key_open + 1);
    if (key_open == std::string::npos || key_close == std::string::npos || key_close <= key_open) {
      err = "malformed tensor name near index " + std::to_string(t.index);
      return false;
    }
    t.name = text.substr(key_open + 1, key_close - key_open - 1);
    if (t.name.size() < 8 || t.name.compare(t.name.size() - 7, 7, ".weight") != 0) {
      err = "tensor name does not end in .weight: " + t.name;
      return false;
    }

    out.push_back(t);
    pos = p + 8;
  }

  if (out.empty()) {
    err = "no ngram_embedding tensors found in the map";
    return false;
  }
  std::sort(out.begin(), out.end(),
            [](const PleTensor& a, const PleTensor& b) { return a.index < b.index; });
  return true;
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 4) {
    std::printf(
        "usage: n22_pack_ple <map.json> <shards_dir> <out.pler>\n"
        "                    [--tensors 0-127] [--sample N] [--expect-rows N] [--json report.json]\n"
        "                    [--delete-shards] [--dry-run]\n");
    return 2;
  }
  const std::string map_path = Narrow(argv[1]);
  const std::string shards_dir = Narrow(argv[2]);
  const std::string out_path = Narrow(argv[3]);

  uint32_t first = 0, last = UINT32_MAX;
  bool range_set = false, delete_shards = false, dry_run = false;
  uint32_t sample = 8;
  uint64_t expect_rows = 0;
  std::string json_path;
  for (int i = 4; i < argc; ++i) {
    const std::string a = Narrow(argv[i]);
    if (a == "--tensors" && i + 1 < argc) {
      const std::string r = Narrow(argv[++i]);
      const auto dash = r.find('-');
      if (dash == std::string::npos) {
        std::printf("[ple] FAIL: --tensors wants A-B\n");
        return 2;
      }
      first = static_cast<uint32_t>(std::stoul(r.substr(0, dash)));
      last = static_cast<uint32_t>(std::stoul(r.substr(dash + 1)));
      range_set = true;
    } else if (a == "--sample" && i + 1 < argc) {
      sample = static_cast<uint32_t>(std::stoul(Narrow(argv[++i])));
    } else if (a == "--json" && i + 1 < argc) {
      json_path = Narrow(argv[++i]);
    } else if (a == "--expect-rows" && i + 1 < argc) {
      expect_rows = std::stoull(Narrow(argv[++i]));
    } else if (a == "--delete-shards") {
      delete_shards = true;
    } else if (a == "--dry-run") {
      dry_run = true;
    } else {
      std::printf("[ple] FAIL: unknown argument %s\n", a.c_str());
      return 2;
    }
  }

  // ---------------------------------------------------------------- discovery
  std::vector<PleTensor> all;
  uint32_t total_shards = 0;
  std::string err;
  if (!ScanPleMap(map_path, all, total_shards, err)) {
    std::printf("[ple] FAIL: %s\n", err.c_str());
    return 1;
  }

  // Contiguity is a hard requirement: store row R is addressed as if the table were
  // one array, so a gap or a reorder produces plausible embeddings from wrong rows.
  for (size_t i = 0; i < all.size(); ++i) {
    if (all[i].index != i) {
      std::printf("[ple] FAIL: tensor indices are not contiguous 0..%zu (found %u at position %zu)\n",
                  all.size() - 1, all[i].index, i);
      return 1;
    }
  }
  {
    const uint32_t base_dim = all[0].dim;
    for (const auto& t : all) {
      if (t.dim != base_dim) {
        std::printf("[ple] FAIL: tensor %u is %u wide, tensor 0 is %u\n", t.index, t.dim, base_dim);
        return 1;
      }
      if (t.dtype != "BF16" && t.dtype != "F32") {
        std::printf("[ple] FAIL: tensor %u dtype %s unsupported (BF16 or F32 only)\n", t.index,
                    t.dtype.c_str());
        return 1;
      }
    }
  }

  if (!range_set) last = static_cast<uint32_t>(all.size() - 1);
  if (first != 0) {
    // A store starting at tensor 5 has no valid row 0. Slices are prefixes only.
    std::printf("[ple] FAIL: --tensors must start at 0 (a store is row-addressed from row 0)\n");
    return 1;
  }
  if (last >= all.size() || last < first) {
    std::printf("[ple] FAIL: --tensors %u-%u outside 0..%zu\n", first, last, all.size() - 1);
    return 1;
  }

  std::vector<PleTensor> slice(all.begin(), all.begin() + last + 1);
  uint64_t total_rows = 0;
  for (const auto& t : slice) total_rows += t.rows;
  const uint32_t dim = slice[0].dim;

  // An independently computed row count (from the model map) is the only check that
  // catches a table that is missing a tensor yet still contiguous: the store would
  // address rows 0..N-1 correctly and every one of them would be the wrong embedding.
  if (expect_rows != 0 && total_rows != expect_rows) {
    std::printf("[ple] FAIL: this selection holds %llu rows, expected %llu\n",
                static_cast<unsigned long long>(total_rows),
                static_cast<unsigned long long>(expect_rows));
    return 1;
  }

  // Which file shards this slice needs, ascending by shard number, with the exact
  // filename each one has on disk.
  std::vector<std::pair<uint32_t, std::string>> shards;
  for (const auto& t : slice) {
    bool seen = false;
    for (const auto& s : shards)
      if (s.first == t.file_shard) seen = true;
    if (!seen) shards.emplace_back(t.file_shard, t.shard_file);
  }
  std::sort(shards.begin(), shards.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });

  std::printf("[ple] %zu of %zu tensors, %llu rows x %u dims (%.2f GB payload)\n", slice.size(),
              all.size(), static_cast<unsigned long long>(total_rows), dim,
              static_cast<double>(total_rows * dim * 2) / 1e9);
  std::printf("[ple] needs %zu file shard(s):", shards.size());
  for (const auto& s : shards) std::printf(" %05u", s.first);
  std::printf("\n");

  std::vector<uint32_t> missing;
  for (const auto& s : shards) {
    if (!fs::exists(fs::path(shards_dir) / s.second)) missing.push_back(s.first);
  }
  if (!missing.empty()) {
    std::printf("[ple] FAIL: %zu shard(s) absent from %s:", missing.size(), shards_dir.c_str());
    for (uint32_t m : missing) std::printf(" %05u", m);
    std::printf("\n[ple] fetch them first; a prefix slice cannot skip a file shard\n");
    return 1;
  }
  if (dry_run) {
    std::printf("[ple] dry run: everything present, nothing written\n");
    std::printf("[ple] PASS\n");
    return 0;
  }

  const uint32_t store_dtype = (slice[0].dtype == "BF16") ? kPleDtypeBf16 : 1u;
  if (store_dtype != kPleDtypeBf16) {
    std::printf("[ple] FAIL: F32 sources are not supported by the store yet\n");
    return 1;
  }

  // ---------------------------------------------------------------- build
  PleStoreWriter writer;
  if (!writer.Open(out_path, dim, store_dtype, err)) {
    std::printf("[ple] FAIL: %s\n", err.c_str());
    return 1;
  }

  std::vector<uint8_t> chunk;
  std::vector<float> f32tmp;
  uint64_t appended = 0;
  int failures = 0;
  // Global row order is tensor order. Appending shard by shard is only correct if
  // indices ascend with the shards, so enforce that instead of assuming it: the first
  // tensor appended must be 0, then 1, and so on. A break means the store would be
  // internally consistent and wrong.
  uint32_t next_index = 0;

  for (const auto& [shard, shard_file] : shards) {
    const fs::path p = fs::path(shards_dir) / shard_file;
    SafetensorsFile st;
    if (!st.Open(p.string(), err)) {
      std::printf("[ple] FAIL shard %05u: %s\n", shard, err.c_str());
      ++failures;
      continue;
    }
    std::printf("[ple] shard %05u: %.2f GB\n", shard,
                static_cast<double>(st.FileSize()) / 1e9);
    for (const auto& t : slice) {
      if (t.file_shard != shard) continue;
      if (t.index != next_index) {
        std::printf("[ple] FAIL: tensor %u cannot follow tensor %u - indices do not ascend "
                    "with file shards\n", t.index, next_index == 0 ? 0 : next_index - 1);
        ++failures;
        continue;
      }
      const StTensor* src = st.Find(t.name);
      if (!src) {
        std::printf("[ple] FAIL: %s missing from shard %05u\n", t.name.c_str(), shard);
        ++failures;
        continue;
      }
      // The map said this tensor lives here; the file must agree on shape, or the
      // cached map and the bytes on disk have drifted apart.
      if (src->shape.size() != 2 || src->shape[0] != t.rows || src->shape[1] != t.dim) {
        std::printf("[ple] FAIL: %s shape disagrees with the map\n", t.name.c_str());
        ++failures;
        continue;
      }
      const uint64_t row_bytes = static_cast<uint64_t>(t.dim) * 2ull;
      bool tensor_ok = true;
      for (uint64_t r = 0; r < t.rows; r += kChunkRows) {
        const uint64_t n = std::min<uint64_t>(kChunkRows, t.rows - r);
        if (!st.ReadRawRange(*src, r * row_bytes, n * row_bytes, chunk, err)) {
          std::printf("[ple] FAIL reading %s at row %llu: %s\n", t.name.c_str(),
                      static_cast<unsigned long long>(r), err.c_str());
          tensor_ok = false;
          break;
        }
        if (!writer.AppendRows(chunk.data(), n, err)) {
          std::printf("[ple] FAIL appending: %s\n", err.c_str());
          tensor_ok = false;
          break;
        }
      }
      if (!tensor_ok) {
        ++failures;
        continue;
      }
      appended += t.rows;
      next_index = t.index + 1;
      std::printf("[ple]   tensor %3u: %llu rows (file %05u)\n", t.index,
                  static_cast<unsigned long long>(t.rows), shard);
    }
  }
  (void)f32tmp;

  if (!writer.Close(err)) {
    std::printf("[ple] FAIL: %s\n", err.c_str());
    return 1;
  }
  if (appended != total_rows) {
    std::printf("[ple] FAIL: appended %llu of %llu rows\n", static_cast<unsigned long long>(appended),
                static_cast<unsigned long long>(total_rows));
    return 1;
  }
  if (failures) {
    std::printf("[ple] FAIL: %d tensor(s) failed; store is incomplete, sources kept\n", failures);
    return 1;
  }

  // ---------------------------------------------------------------- verify
  PleStoreReader reader;
  if (!reader.Open(out_path, err)) {
    std::printf("[ple] FAIL: verify open: %s\n", err.c_str());
    return 1;
  }

  std::vector<uint64_t> row_base(slice.size(), 0);
  for (size_t i = 1; i < slice.size(); ++i) row_base[i] = row_base[i - 1] + slice[i - 1].rows;

  // Sample rows: both ends of every tensor (which is where a misordered concat shows
  // up), plus evenly spaced interior rows across the whole store.
  std::vector<uint64_t> probes;
  for (size_t i = 0; i < slice.size(); ++i) {
    if (slice[i].rows == 0) continue;
    probes.push_back(row_base[i]);
    probes.push_back(row_base[i] + slice[i].rows - 1);
  }
  if (sample > 0 && total_rows > 0) {
    for (uint32_t k = 0; k < sample; ++k) {
      probes.push_back((total_rows / (sample + 1)) * (k + 1));
    }
  }
  std::sort(probes.begin(), probes.end());
  probes.erase(std::unique(probes.begin(), probes.end()), probes.end());

  std::map<uint32_t, SafetensorsFile> open_shards;
  for (const auto& s : shards) {
    SafetensorsFile f;
    if (!f.Open((fs::path(shards_dir) / s.second).string(), err)) {
      std::printf("[ple] FAIL: reopen shard %05u: %s\n", s.first, err.c_str());
      return 1;
    }
    open_shards.emplace(s.first, std::move(f));
  }

  const uint64_t row_bytes = reader.RowBytes();
  std::vector<uint8_t> got, want;
  int compared = 0, mismatched = 0;
  for (uint64_t row : probes) {
    if (row >= total_rows) continue;
    size_t ti = 0;
    while (ti + 1 < slice.size() && row >= row_base[ti + 1]) ++ti;
    const uint64_t local = row - row_base[ti];
    const StTensor* src = open_shards[slice[ti].file_shard].Find(slice[ti].name);
    if (!src) {
      std::printf("[ple] FAIL: %s vanished\n", slice[ti].name.c_str());
      return 1;
    }
    if (!open_shards[slice[ti].file_shard].ReadRawRange(*src, local * row_bytes, row_bytes, want,
                                                        err)) {
      std::printf("[ple] FAIL: source read: %s\n", err.c_str());
      return 1;
    }
    got.resize(static_cast<size_t>(row_bytes));
    if (!reader.ReadRow(row, got.data(), err)) {
      std::printf("[ple] FAIL: store read: %s\n", err.c_str());
      return 1;
    }
    ++compared;
    if (std::memcmp(got.data(), want.data(), static_cast<size_t>(row_bytes)) != 0) {
      ++mismatched;
      if (mismatched <= 4) {
        std::printf("[ple]   mismatch at row %llu (tensor %u, local %llu)\n",
                    static_cast<unsigned long long>(row), slice[ti].index,
                    static_cast<unsigned long long>(local));
      }
    }
  }

  // Reading past the end must fail loudly, not clamp to the last row.
  std::string past_err;
  bool past_rejected = !reader.ReadRow(total_rows, got.data(), past_err);

  const uint64_t file_bytes = static_cast<uint64_t>(fs::file_size(out_path));
  const uint64_t expect_bytes = reader.Header().data_offset + total_rows * row_bytes;
  const bool ok = (reader.Header().rows == total_rows) && (mismatched == 0) &&
                  (compared == static_cast<int>(probes.size())) && past_rejected &&
                  (file_bytes == expect_bytes);

  std::printf("\n[ple] store rows %llu x %u dims, %.2f GB on disk\n",
              static_cast<unsigned long long>(reader.Header().rows), reader.Header().dim,
              static_cast<double>(file_bytes) / 1e9);
  std::printf("[ple] sampled %d rows, %d mismatched\n", compared, mismatched);
  std::printf("[ple] read past end: %s\n", past_rejected ? "rejected" : "CLAMPED (bad)");
  std::printf("[ple] %s\n", ok ? "PASS" : "FAIL");

  if (ok && delete_shards) {
    for (const auto& s : shards) {
      std::error_code ec;
      const fs::path p = fs::path(shards_dir) / s.second;
      fs::remove(p, ec);
      std::printf("[ple] %s %05u\n", ec ? "could not delete" : "deleted", s.first);
    }
  }

  if (!json_path.empty()) {
    std::ofstream js(json_path, std::ios::binary);
    if (js) {
      js << "{\n";
      js << "  \"tensors\": " << slice.size() << ",\n";
      js << "  \"tensor_range\": [" << first << ", " << last << "],\n";
      js << "  \"rows\": " << total_rows << ",\n";
      js << "  \"dim\": " << dim << ",\n";
      js << "  \"file_shards\": [";
      for (size_t i = 0; i < shards.size(); ++i) js << (i ? "," : "") << shards[i].first;
      js << "],\n  \"file_bytes\": " << file_bytes << ",\n";
      js << "  \"rows_sampled\": " << compared << ",\n";
      js << "  \"rows_mismatched\": " << mismatched << ",\n";
      js << "  \"past_end_rejected\": " << (past_rejected ? "true" : "false") << ",\n";
      js << "  \"sources_deleted\": " << (ok && delete_shards ? "true" : "false") << ",\n";
      js << "  \"pass\": " << (ok ? "true" : "false") << "\n";
      js << "}\n";
      std::printf("[ple] wrote %s\n", json_path.c_str());
    }
  }
  return ok ? 0 : 1;
}
