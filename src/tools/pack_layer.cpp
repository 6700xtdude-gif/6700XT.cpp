// Taylormade — assemble one complete layer store from the shards that hold it.
//
// A layer's tensors are spread across several of the 131 shards: layer 0 needs
// shards 1, 2 and 3. Packing one shard at a time produced structurally valid but
// half-empty stores, which is why this driver exists.
//
// Usage:
//   n22_pack_layer <model_spec.json> <layer_index> <shards_dir> <headers_dir>
//                  <out.n22> [--complete] [--experts A-B] [--delete-shards]
//                  [--allow-missing] [--json report.json] [--map map.json]
//
// Shard discovery reads the cached header JSONs and looks for the layer prefix as
// a quoted key, so no full JSON parse and no index file are needed.

#include "core/model_spec.h"
#include "io/safetensors.h"
#include "pack/n22_pack.h"
#include "pack/n22_stream.h"
#include "pack/shard_pack.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace fs = std::filesystem;
using namespace tmade;

namespace {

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

}  // namespace

int wmain(int argc, wchar_t** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 6) {
    std::printf(
        "usage: n22_pack_layer <model_spec.json> <layer_index> <shards_dir> <headers_dir>\n"
        "                      <out.n22> [--complete] [--experts A-B] [--expert-quant hot|cold]\n"
        "                      [--cold-after N] [--toc-slots N] [--delete-shards]\n"
        "                      [--allow-missing] [--json report.json] [--map map.json]\n");
    return 2;
  }
  const std::string spec_path = Narrow(argv[1]);
  const uint32_t layer = static_cast<uint32_t>(std::stoul(Narrow(argv[2])));
  const std::string shards_dir = Narrow(argv[3]);
  const std::string headers_dir = Narrow(argv[4]);
  const std::string out_path = Narrow(argv[5]);

  ShardPackOptions opts;
  std::string custom_prefix;
  bool mark_complete = false, delete_shards = false, allow_missing = false;
  uint64_t toc_slots = 4096ull;
  std::string json_path, map_path;
  for (int i = 6; i < argc; ++i) {
    const std::string a = Narrow(argv[i]);
    if (a == "--complete") {
      mark_complete = true;
    } else if (a == "--delete-shards") {
      delete_shards = true;
    } else if (a == "--allow-missing") {
      allow_missing = true;
    } else if (a == "--prefix" && i + 1 < argc) {
      custom_prefix = Narrow(argv[++i]);
    } else if (a == "--experts" && i + 1 < argc) {
      const std::string r = Narrow(argv[++i]);
      const auto dash = r.find('-');
      if (dash == std::string::npos) { std::printf("[layer] FAIL: --experts wants A-B\n"); return 2; }
      opts.expert_begin = static_cast<uint32_t>(std::stoul(r.substr(0, dash)));
      opts.expert_end = static_cast<uint32_t>(std::stoul(r.substr(dash + 1)));
    } else if (a == "--expert-quant" && i + 1 < argc) {
      const std::string v = Narrow(argv[++i]);
      if (v == "hot") opts.expert_choice = ExpertQuantChoice::Hot;
      else if (v == "cold") opts.expert_choice = ExpertQuantChoice::Cold;
      else { std::printf("[layer] FAIL: --expert-quant wants hot|cold\n"); return 2; }
    } else if (a == "--cold-after" && i + 1 < argc) {
      opts.cold_expert_from = static_cast<uint32_t>(std::stoul(Narrow(argv[++i])));
    } else if (a == "--toc-slots" && i + 1 < argc) {
      toc_slots = std::stoull(Narrow(argv[++i]));
    } else if (a == "--json" && i + 1 < argc) {
      json_path = Narrow(argv[++i]);
    } else if (a == "--map" && i + 1 < argc) {
      map_path = Narrow(argv[++i]);
    } else {
      std::printf("[layer] FAIL: unknown argument %s\n", a.c_str());
      return 2;
    }
  }

  opts.layer_prefix = !custom_prefix.empty()
                          ? custom_prefix
                          : ("model.language_model.layers." + std::to_string(layer) + ".");

  ModelSpec spec;
  std::string err;
  if (!LoadModelSpec(spec_path, spec, err)) {
    std::printf("[layer] FAIL: %s\n", err.c_str());
    return 1;
  }

  // ---------------------------------------------------------------- discovery
  // Header files are named shard_NNNNN.json; a shard holds this layer if the
  // layer prefix appears as a quoted tensor key.
  std::vector<std::pair<uint32_t, fs::path>> header_files;
  uint32_t total_shards = 0;
  for (const auto& ent : fs::directory_iterator(headers_dir)) {
    const std::string name = ent.path().filename().string();
    if (name.rfind("shard_", 0) != 0 || ent.path().extension() != ".json") continue;
    const std::string digits = name.substr(6, name.size() - 6 - 5);
    const uint32_t idx = static_cast<uint32_t>(std::stoul(digits));
    header_files.emplace_back(idx, ent.path());
    total_shards = std::max(total_shards, idx);
  }
  if (header_files.empty()) {
    std::printf("[layer] FAIL: no shard_*.json headers in %s\n", headers_dir.c_str());
    return 1;
  }
  std::sort(header_files.begin(), header_files.end());

  const std::string needle = "\"" + opts.layer_prefix;
  std::vector<uint32_t> needed;
  for (const auto& [idx, path] : header_files) {
    std::ifstream ifs(path, std::ios::binary);
    std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    size_t pos = 0;
    bool has_layer_tensor = false;
    while ((pos = text.find(needle, pos)) != std::string::npos) {
      const size_t endq = text.find('"', pos + 1);
      if (endq == std::string::npos) break;
      const std::string key = text.substr(pos + 1, endq - pos - 1);
      // Exclude the 102 GB PLE n-gram table (packed into its own .pler row store).
      if (key.find("ngram_embedding") == std::string::npos) {
        has_layer_tensor = true;
        break;
      }
      pos = endq + 1;
    }
    if (has_layer_tensor) needed.push_back(idx);
  }

  std::printf("[layer] layer %u (%s) spans %zu of %u shards\n", layer, opts.layer_prefix.c_str(),
              needed.size(), total_shards);

  // ---------------------------------------------------------------- certification
  // The header scan can only see shards whose header file is present, so a missing
  // header makes a shard invisible: `missing` stays empty and --complete would mark a
  // partial store as whole. With --map the expected shard set and the true shard count
  // come from the authoritative tensor map, and the two must agree exactly.
  if (!map_path.empty()) {
    std::ifstream mf(map_path, std::ios::binary);
    if (!mf) {
      std::printf("[layer] FAIL: cannot open map %s\n", map_path.c_str());
      return 1;
    }
    const std::string text((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
    std::vector<uint32_t> expected;
    uint32_t map_total = 0;
    size_t pos = 0;
    while ((pos = text.find(needle, pos)) != std::string::npos) {
      const size_t endq = text.find('"', pos + 1);
      if (endq == std::string::npos) break;
      const std::string key = text.substr(pos + 1, endq - pos - 1);
      pos = endq + 1;
      if (key.find("ngram_embedding") != std::string::npos) continue;
      const size_t sh = text.find("\"shard\": \"model-", endq);
      if (sh == std::string::npos) break;
      size_t z = sh + 16;
      const size_t z0 = z;
      while (z < text.size() && std::isdigit(static_cast<unsigned char>(text[z]))) ++z;
      if (z0 == z) break;
      expected.push_back(static_cast<uint32_t>(std::stoul(text.substr(z0, z - z0))));
      // `-of-NNNNN` gives the true shard count, which the header scan cannot know.
      if (text.compare(z, 4, "-of-") == 0) {
        size_t t = z + 4;
        const size_t t0 = t;
        while (t < text.size() && std::isdigit(static_cast<unsigned char>(text[t]))) ++t;
        if (t0 != t) {
          map_total = static_cast<uint32_t>(std::stoul(text.substr(t0, t - t0)));
        }
      }
    }
    std::sort(expected.begin(), expected.end());
    expected.erase(std::unique(expected.begin(), expected.end()), expected.end());
    if (expected != needed) {
      std::printf("[layer] FAIL: header cache and map disagree on this layer's shards\n");
      std::printf("[layer]   headers:");
      for (uint32_t n : needed) std::printf(" %05u", n);
      std::printf("\n[layer]   map    :");
      for (uint32_t n : expected) std::printf(" %05u", n);
      std::printf("\n[layer]   a missing header makes a shard invisible; fix the header cache "
                  "rather than certifying this store\n");
      return 1;
    }
    if (map_total != 0) total_shards = map_total;
  } else if (mark_complete) {
    std::printf("[layer] FAIL: --complete requires --map, so completeness is certified against "
                "the tensor map rather than against whichever headers happen to be cached\n");
    return 1;
  }

  std::vector<uint32_t> present, missing;
  for (uint32_t idx : needed) {
    const fs::path p = fs::path(shards_dir) / ShardFileName(idx, total_shards);
    (fs::exists(p) ? present : missing).push_back(idx);
  }
  if (!missing.empty()) {
    std::printf("[layer] missing %zu shard(s):", missing.size());
    for (uint32_t m : missing) std::printf(" %05u", m);
    std::printf("\n");
    if (!allow_missing) {
      std::printf("[layer] FAIL: fetch the missing shards, or pass --allow-missing for a "
                  "deliberately partial store\n");
      return 1;
    }
    mark_complete = false;  // cannot claim completeness with shards absent
  }
  if (present.empty()) {
    std::printf("[layer] FAIL: no shards present for this layer\n");
    return 1;
  }

  // ---------------------------------------------------------------- pack
  // Open with flags = 0; kN22FlagComplete is granted only at Close() if every
  // shard succeeded with zero missing dependencies.
  N22StreamWriter writer;
  if (!writer.Open(out_path, spec.spec_sha256, toc_slots, err, 0u)) {
    std::printf("[layer] FAIL: %s\n", err.c_str());
    return 1;
  }

  struct Contribution {
    uint32_t shard = 0;
    size_t records = 0;
    uint64_t source_bytes = 0;
    uint64_t packed_bytes = 0;
  };
  std::vector<Contribution> contrib;
  uint64_t total_source = 0, total_packed = 0;
  int failures = 0;

  for (uint32_t idx : present) {
    const fs::path p = fs::path(shards_dir) / ShardFileName(idx, total_shards);
    SafetensorsFile st;
    if (!st.Open(p.string(), err)) {
      std::printf("[layer] FAIL shard %05u: %s\n", idx, err.c_str());
      ++failures;
      continue;
    }
    ShardPackResult res;
    if (!PackShard(st, spec, opts, res, err)) {
      std::printf("[layer] FAIL shard %05u: %s\n", idx, err.c_str());
      ++failures;
      continue;
    }
    bool append_ok = true;
    for (const auto& t : res.tensors) {
      if (!writer.Append(t, err)) { append_ok = false; break; }
    }
    if (!append_ok) {
      std::printf("[layer] FAIL append shard %05u: %s\n", idx, err.c_str());
      ++failures;
      continue;
    }
    contrib.push_back({idx, res.tensors.size(), res.source_bytes, res.packed_bytes});
    total_source += res.source_bytes;
    total_packed += res.packed_bytes;
    std::printf("[layer] shard %05u: %zu records, %.1f MB -> %.1f MB%s\n", idx,
                res.tensors.size(), res.source_bytes / 1e6, res.packed_bytes / 1e6,
                delete_shards ? " (deleting source)" : "");

    if (delete_shards) {
      std::error_code ec;
      fs::remove(p, ec);
      if (ec) std::printf("[layer]   WARN: could not delete %s\n", p.string().c_str());
    }
  }

  if (failures > 0) {
    writer.Abort();
    std::error_code ec;
    fs::remove(out_path, ec);
    std::printf("[layer] FAIL: %d shard failure(s); aborted and removed incomplete output\n",
                failures);
    return 1;
  }

  const bool final_complete = mark_complete && missing.empty() &&
                              opts.expert_begin == 0 && opts.expert_end == 0;
  writer.SetFlags(final_complete ? kN22FlagComplete : 0u);
  if (!writer.Close(err)) {
    std::printf("[layer] FAIL: %s\n", err.c_str());
    return 1;
  }

  // ---------------------------------------------------------------- verify
  N22FileReader reader;
  bool verify_ok = reader.Open(out_path, err, final_complete);
  if (!verify_ok) {
    std::printf("[layer] FAIL: verify open: %s\n", err.c_str());
    return 1;
  }

  int hash_ok = 0, hash_bad = 0;
  for (const auto& e : reader.Entries()) {
    std::string herr;
    if (reader.VerifyHash(e, herr)) ++hash_ok; else ++hash_bad;
  }
  const bool complete_flag = (reader.Header().reserved0 & kN22FlagComplete) != 0;
  const size_t records = reader.Entries().size();
  const bool ok = (failures == 0) && (hash_bad == 0) && (records > 0) &&
                  (missing.empty() || !complete_flag);

  std::printf("\n[layer] records %zu, source %.1f MB -> packed %.1f MB, file %.1f MB\n", records,
              total_source / 1e6, total_packed / 1e6,
              static_cast<double>(reader.FileSize()) / 1e6);
  std::printf("[layer] hashes: %d verified, %d bad\n", hash_ok, hash_bad);
  std::printf("[layer] marked: %s\n",
              complete_flag ? "COMPLETE" : (missing.empty() ? "PARTIAL (not marked)"
                                                            : "PARTIAL (shards missing)"));
  std::printf("[layer] %s\n", ok ? "PASS" : "FAIL");

  if (!json_path.empty()) {
    std::ofstream js(json_path, std::ios::binary);
    if (js) {
      js << "{\n";
      js << "  \"layer\": " << layer << ",\n";
      js << "  \"layer_prefix\": \"" << opts.layer_prefix << "\",\n";
      js << "  \"shards_needed\": [";
      for (size_t i = 0; i < needed.size(); ++i) js << (i ? "," : "") << needed[i];
      js << "],\n  \"shards_packed\": [";
      for (size_t i = 0; i < contrib.size(); ++i) js << (i ? "," : "") << contrib[i].shard;
      js << "],\n  \"records\": " << records << ",\n";
      js << "  \"source_bytes\": " << total_source << ",\n";
      js << "  \"packed_bytes\": " << total_packed << ",\n";
      js << "  \"file_bytes\": " << reader.FileSize() << ",\n";
      js << "  \"hashes_verified\": " << hash_ok << ",\n";
      js << "  \"hashes_bad\": " << hash_bad << ",\n";
      js << "  \"expert_quant\": \""
         << (opts.expert_choice == ExpertQuantChoice::Cold ? "cold"
             : (opts.cold_expert_from < 0xFFFFFFFFu ? "mixed" : "hot"))
         << "\",\n";
      js << "  \"cold_after\": " << opts.cold_expert_from << ",\n";
      js << "  \"marked_complete\": " << (complete_flag ? "true" : "false") << ",\n";
      js << "  \"pass\": " << (ok ? "true" : "false") << "\n";
      js << "}\n";
      std::printf("[layer] wrote %s\n", json_path.c_str());
    }
  }
  return ok ? 0 : 1;
}
