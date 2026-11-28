// Taylormade — pack non-layer global tensors (hyper_connection_mixer, embed_tokens, lm_head)
// into a single globals.n22 store.
//
// Usage:
//   n22_pack_globals <model_spec.json> <shards_dir> <map.json> <out_globals.n22>
//                    [--allow-missing] [--complete] [--json report.json]

#include "core/model_spec.h"
#include "io/safetensors.h"
#include "pack/n22_pack.h"
#include "pack/n22_stream.h"

#include <algorithm>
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

std::string Narrow(const wchar_t* w) {
  int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
  std::string s(static_cast<size_t>(n > 0 ? n - 1 : 0), '\0');
  if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
  return s;
}

struct GlobalTarget {
  const char* src_name;
  const char* dst_name;
  QuantType quant;
  std::string shard_file;
};

bool ResolveShardsFromMap(const std::string& map_path, std::vector<GlobalTarget>& targets,
                          std::string& err) {
  std::ifstream ifs(map_path, std::ios::binary);
  if (!ifs) {
    err = "cannot open " + map_path;
    return false;
  }
  const std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  if (text.empty()) {
    err = "empty map file: " + map_path;
    return false;
  }

  for (auto& t : targets) {
    const std::string needle = std::string("\"") + t.src_name + "\"";
    const size_t pos = text.find(needle);
    if (pos == std::string::npos) {
      err = std::string("missing global tensor in map.json: ") + t.src_name;
      return false;
    }
    const size_t limit = std::min(text.size(), pos + 512);
    const size_t sh = text.find("\"shard\": \"", pos);
    if (sh == std::string::npos || sh > limit) {
      err = std::string("missing shard field for ") + t.src_name;
      return false;
    }
    const size_t f0 = sh + 10;
    const size_t f1 = text.find('"', f0);
    if (f1 == std::string::npos || f1 <= f0 || f1 - f0 > 128) {
      err = std::string("malformed shard filename for ") + t.src_name;
      return false;
    }
    t.shard_file = text.substr(f0, f1 - f0);
  }
  return true;
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 5) {
    std::printf(
        "usage: n22_pack_globals <model_spec.json> <shards_dir> <map.json> <out_globals.n22>\n"
        "                        [--allow-missing] [--complete] [--json report.json]\n");
    return 2;
  }
  const std::string spec_path = Narrow(argv[1]);
  const std::string shards_dir = Narrow(argv[2]);
  const std::string map_path = Narrow(argv[3]);
  const std::string out_path = Narrow(argv[4]);

  bool allow_missing = false;
  bool mark_complete = false;
  bool is_mtp = false;
  std::string json_path;
  for (int i = 5; i < argc; ++i) {
    const std::string a = Narrow(argv[i]);
    if (a == "--allow-missing") allow_missing = true;
    else if (a == "--complete") mark_complete = true;
    else if (a == "--mtp") is_mtp = true;
    else if (a == "--json" && i + 1 < argc) json_path = Narrow(argv[++i]);
    else {
      std::printf("[globals] FAIL: unknown argument %s\n", a.c_str());
      return 2;
    }
  }

  ModelSpec spec;
  std::string err;
  if (!LoadModelSpec(spec_path, spec, err)) {
    std::printf("[globals] FAIL: %s\n", err.c_str());
    return 1;
  }

  // Note: Qwen4Exp has no model.language_model.norm.weight; hyper_connection_mixer
  // performs the final grouped RMSNorm and 4-branch contraction before lm_head.
  std::vector<GlobalTarget> targets;
  if (is_mtp) {
    targets = {
        {"mtp.pre_fc_norm_embedding.weight",
         "pre_fc_norm_embedding.weight", QuantType::F32, ""},
        {"mtp.pre_fc_norm_hidden.weight",
         "pre_fc_norm_hidden.weight", QuantType::F32, ""},
        {"mtp.fc_embedding.weight",
         "fc_embedding.weight", spec.quant_policy.dense_quant, ""},
        {"mtp.fc_hidden.weight",
         "fc_hidden.weight", spec.quant_policy.dense_quant, ""},
        {"mtp.hyper_connection_mixer.hc_norm.weight",
         "hyper_connection_mixer.hc_norm.weight", QuantType::F32, ""},
        {"mtp.hyper_connection_mixer.input_mix_weight_down.weight",
         "hyper_connection_mixer.input_mix_weight_down.weight", QuantType::F32, ""},
        {"mtp.hyper_connection_mixer.input_mix_weight_up.weight",
         "hyper_connection_mixer.input_mix_weight_up.weight", QuantType::F32, ""},
    };
  } else {
    targets = {
        {"model.language_model.hyper_connection_mixer.hc_norm.weight",
         "hyper_connection_mixer.hc_norm.weight", QuantType::F32, ""},
        {"model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
         "hyper_connection_mixer.input_mix_weight_down.weight", QuantType::F32, ""},
        {"model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
         "hyper_connection_mixer.input_mix_weight_up.weight", QuantType::F32, ""},
        {"model.language_model.embed_tokens.weight",
         "embed_tokens.weight", spec.quant_policy.dense_quant, ""},
        {"lm_head.weight",
         "lm_head.weight", spec.quant_policy.dense_quant, ""},
    };
  }

  if (!ResolveShardsFromMap(map_path, targets, err)) {
    std::printf("[globals] FAIL: %s\n", err.c_str());
    return 1;
  }

  std::vector<GlobalTarget> present;
  std::vector<std::string> missing_shards;
  for (const auto& t : targets) {
    const fs::path p = fs::path(shards_dir) / t.shard_file;
    if (fs::exists(p)) {
      present.push_back(t);
    } else {
      if (std::find(missing_shards.begin(), missing_shards.end(), t.shard_file) ==
          missing_shards.end()) {
        missing_shards.push_back(t.shard_file);
      }
    }
  }

  if (!missing_shards.empty()) {
    std::printf("[globals] missing %zu shard(s):", missing_shards.size());
    for (const auto& s : missing_shards) std::printf(" %s", s.c_str());
    std::printf("\n");
    if (!allow_missing) {
      std::printf("[globals] FAIL: fetch missing shards or pass --allow-missing\n");
      return 1;
    }
    mark_complete = false;
  }
  if (present.empty()) {
    std::printf("[globals] FAIL: no global shards present\n");
    return 1;
  }

  N22StreamWriter writer;
  if (!writer.Open(out_path, spec.spec_sha256, 64ull, err, 0u)) {
    std::printf("[globals] FAIL: %s\n", err.c_str());
    return 1;
  }

  std::map<std::string, SafetensorsFile> open_shards;
  uint64_t total_src = 0, total_packed = 0;
  int failures = 0;
  std::vector<std::string> packed_names;

  for (const auto& t : present) {
    auto it = open_shards.find(t.shard_file);
    if (it == open_shards.end()) {
      SafetensorsFile st;
      if (!st.Open((fs::path(shards_dir) / t.shard_file).string(), err)) {
        std::printf("[globals] FAIL opening %s: %s\n", t.shard_file.c_str(), err.c_str());
        ++failures;
        continue;
      }
      it = open_shards.emplace(t.shard_file, std::move(st)).first;
    }
    const StTensor* st_t = it->second.Find(t.src_name);
    if (!st_t) {
      std::printf("[globals] FAIL: %s not in %s\n", t.src_name, t.shard_file.c_str());
      ++failures;
      continue;
    }
    std::vector<float> data;
    if (!it->second.ReadTensorF32(*st_t, data, err)) {
      std::printf("[globals] FAIL reading %s: %s\n", t.src_name, err.c_str());
      ++failures;
      continue;
    }
    uint32_t rows = 0, cols = 0;
    st_t->RowsCols(rows, cols);
    QuantizedTensor qt = QuantizeMatrix(t.dst_name, data.data(), rows, cols, t.quant);
    if (!writer.Append(qt, err)) {
      std::printf("[globals] FAIL appending %s: %s\n", t.dst_name, err.c_str());
      ++failures;
      continue;
    }
    total_src += st_t->nbytes;
    total_packed += qt.total_record_bytes;
    packed_names.push_back(t.dst_name);
    std::printf("[globals] packed %-48s [%u x %u] %s (%.2f MB -> %.2f MB)\n",
                t.dst_name, rows, cols, QuantTypeName(t.quant),
                st_t->nbytes / 1e6, qt.total_record_bytes / 1e6);
  }

  if (failures > 0 || packed_names.empty()) {
    writer.Abort();
    std::error_code ec;
    fs::remove(out_path, ec);
    std::printf("[globals] FAIL: %d failure(s); aborted\n", failures);
    return 1;
  }

  const bool final_complete = mark_complete && missing_shards.empty();
  writer.SetFlags(final_complete ? kN22FlagComplete : 0u);
  if (!writer.Close(err)) {
    std::printf("[globals] FAIL: %s\n", err.c_str());
    return 1;
  }

  N22FileReader reader;
  if (!reader.Open(out_path, err, final_complete)) {
    std::printf("[globals] FAIL verify open: %s\n", err.c_str());
    return 1;
  }
  int hash_ok = 0, hash_bad = 0;
  for (const auto& e : reader.Entries()) {
    std::string herr;
    if (reader.VerifyHash(e, herr)) ++hash_ok;
    else ++hash_bad;
  }
  const bool complete_flag = reader.IsComplete();
  const bool ok = (hash_bad == 0) && (reader.Entries().size() == packed_names.size()) &&
                  (missing_shards.empty() || !complete_flag);
  std::printf("[globals] records %zu, hashes %d ok / %d bad, marked: %s -> %s\n",
              reader.Entries().size(), hash_ok, hash_bad,
              complete_flag ? "COMPLETE" : "PARTIAL", ok ? "PASS" : "FAIL");

  if (!json_path.empty()) {
    std::ofstream js(json_path, std::ios::binary);
    if (js) {
      js << "{\n";
      js << "  \"records\": " << reader.Entries().size() << ",\n";
      js << "  \"source_bytes\": " << total_src << ",\n";
      js << "  \"packed_bytes\": " << total_packed << ",\n";
      js << "  \"file_bytes\": " << reader.FileSize() << ",\n";
      js << "  \"hashes_verified\": " << hash_ok << ",\n";
      js << "  \"hashes_bad\": " << hash_bad << ",\n";
      js << "  \"marked_complete\": " << (complete_flag ? "true" : "false") << ",\n";
      js << "  \"missing_shards\": " << missing_shards.size() << ",\n";
      js << "  \"pass\": " << (ok ? "true" : "false") << "\n";
      js << "}\n";
    }
  }
  return ok ? 0 : 1;
}
