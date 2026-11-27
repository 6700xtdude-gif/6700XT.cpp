// Taylormade — pack a real safetensors shard into .n22 and validate the result.
//
// Usage:
//   n22_pack_real <shard.safetensors> <model_spec.json> <layer_prefix> <out.n22>
//                 [--experts A-B] [--expert-quant hot|cold] [--json report.json]
//
// The validation is the point of this tool: it does not just write a file, it
// reloads it, checks every structural invariant of the container, compares the
// dequantised records against the source weights, and proves the output is
// deterministic by writing it twice.

#include "core/model_spec.h"
#include "io/safetensors.h"
#include "pack/n22_pack.h"
#include "pack/pack_roles.h"
#include "pack/shard_pack.h"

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

uint64_t FnvFile(const std::string& path, std::string& err) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) { err = "cannot open " + path; return 0; }
  uint64_t h = 14695981039346656037ull;
  std::vector<char> buf(1u << 20);
  while (ifs) {
    ifs.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    const std::streamsize got = ifs.gcount();
    for (std::streamsize i = 0; i < got; ++i) {
      h ^= static_cast<uint8_t>(buf[static_cast<size_t>(i)]);
      h *= 1099511628211ull;
    }
  }
  return h;
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
  if (argc < 5) {
    std::printf(
        "usage: n22_pack_real <shard.safetensors> <model_spec.json> <layer_prefix> <out.n22>\n"
        "                     [--experts A-B] [--expert-quant hot|cold] [--json report.json]\n");
    return 2;
  }
  const std::string shard_path = Narrow(argv[1]);
  const std::string spec_path = Narrow(argv[2]);
  const std::string prefix = Narrow(argv[3]);
  const std::string out_path = Narrow(argv[4]);

  ShardPackOptions opts;
  opts.layer_prefix = prefix;
  std::string json_path;
  for (int i = 5; i < argc; ++i) {
    const std::string a = Narrow(argv[i]);
    if (a == "--experts" && i + 1 < argc) {
      const std::string r = Narrow(argv[++i]);
      const auto dash = r.find('-');
      if (dash == std::string::npos) {
        std::printf("[pack] FAIL: --experts wants A-B\n");
        return 2;
      }
      opts.expert_begin = static_cast<uint32_t>(std::stoul(r.substr(0, dash)));
      opts.expert_end = static_cast<uint32_t>(std::stoul(r.substr(dash + 1)));
    } else if (a == "--expert-quant" && i + 1 < argc) {
      const std::string v = Narrow(argv[++i]);
      if (v == "hot") opts.expert_choice = ExpertQuantChoice::Hot;
      else if (v == "cold") opts.expert_choice = ExpertQuantChoice::Cold;
      else { std::printf("[pack] FAIL: --expert-quant wants hot|cold\n"); return 2; }
    } else if (a == "--json" && i + 1 < argc) {
      json_path = Narrow(argv[++i]);
    } else {
      std::printf("[pack] FAIL: unknown argument %s\n", a.c_str());
      return 2;
    }
  }

  int structural_pass = 0, structural_total = 0;
  auto check = [&](bool c, const char* what) {
    ++structural_total;
    if (c) ++structural_pass;
    std::printf("[pack] %s: %s\n", c ? "ok  " : "FAIL", what);
    return c;
  };
  bool ok = true;

  // ---------------------------------------------------------------- inputs
  ModelSpec spec;
  std::string err;
  if (!LoadModelSpec(spec_path, spec, err)) {
    std::printf("[pack] FAIL: %s\n", err.c_str());
    return 1;
  }
  SafetensorsFile st;
  if (!st.Open(shard_path, err)) { std::printf("[pack] FAIL: %s\n", err.c_str()); return 1; }

  std::printf("[pack] shard  : %s (%llu bytes, %zu tensors)\n",
              fs::path(shard_path).filename().string().c_str(),
              static_cast<unsigned long long>(st.FileSize()), st.Tensors().size());
  std::printf("[pack] spec   : %s\n", spec.model_name.c_str());
  std::printf("[pack] policy : dense=%s hot=%s cold=%s router=%s norm=%s (experts -> %s)\n",
              QuantTypeName(spec.quant_policy.dense_quant),
              QuantTypeName(spec.quant_policy.hot_expert_quant),
              QuantTypeName(spec.quant_policy.cold_expert_quant),
              QuantTypeName(spec.quant_policy.router_gate_quant),
              QuantTypeName(spec.quant_policy.norm_quant),
              opts.expert_choice == ExpertQuantChoice::Hot ? "hot" : "cold");

  // ---------------------------------------------------------------- pack
  ShardPackResult res;
  if (!PackShard(st, spec, opts, res, err)) {
    std::printf("[pack] FAIL: %s\n", err.c_str());
    return 1;
  }

  std::printf("\n[pack] %-38s %-10s %-9s %9s %9s %10s %9s\n", "tensor", "role", "quant",
              "src MB", "packed MB", "rel_L2", "cos");
  int f32_fallbacks = 0;
  for (const auto& s : res.stats) {
    if (s.f32_fallback) ++f32_fallbacks;
    std::printf("       %-38s %-10s %-9s%1s%9.3f %9.3f %10.2e %9.6f\n", s.name.c_str(),
                TensorRoleName(s.role), QuantTypeName(s.quant), s.f32_fallback ? "*" : "",
                s.source_bytes / 1e6, s.packed_bytes / 1e6, s.rel_l2, s.cosine);
  }
  if (f32_fallbacks) {
    std::printf("[pack] * %d tensor(s) kept F32 (width not divisible by 32)\n", f32_fallbacks);
  }
  std::printf("[pack] %zu records: source %.3f MB -> packed %.3f MB\n", res.stats.size(),
              res.source_bytes / 1e6, res.packed_bytes / 1e6);

  // ---------------------------------------------------------------- write
  if (!WriteN22File(out_path, spec.spec_sha256, res.tensors, err)) {
    std::printf("[pack] FAIL: %s\n", err.c_str());
    return 1;
  }

  // ---------------------------------------------------------------- reload
  N22LoadedFile back;
  if (!LoadN22File(out_path, back, err)) {
    std::printf("[pack] FAIL: reload: %s\n", err.c_str());
    return 1;
  }
  ok &= check(back.header.magic == kN22Magic, "reloaded magic");
  ok &= check(back.header.num_records == res.tensors.size(), "record count round-trips");

  bool aligned = true, contiguous = true, findable = true;
  uint64_t cursor = back.header.data_offset;
  for (const auto& e : back.entries) {
    if (e.file_offset % kN22PageSize != 0) aligned = false;
    if (e.record_bytes % kN22PageSize != 0) aligned = false;
    if (e.file_offset != cursor) contiguous = false;
    cursor += e.record_bytes;
    if (!back.Find(e.name)) findable = false;
  }
  ok &= check(aligned, "every record is 4 KB aligned");
  ok &= check(contiguous, "records are contiguous from data_offset");
  ok &= check(cursor <= fs::file_size(out_path), "file covers the last record");
  ok &= check(findable, "every record is findable by name");

  // ---------------------------------------------------------------- accuracy
  int f32_exact = 0, f32_total = 0, quant_ok = 0, quant_total = 0;
  double worst_rel = 0.0, worst_cos = 1.0;
  std::string worst_name;
  for (const auto& s : res.stats) {
    if (s.quant == QuantType::F32) {
      ++f32_total;
      if (s.rel_l2 < 1e-12) ++f32_exact;
    } else {
      ++quant_total;
      if (s.rel_l2 < 0.10 && s.cosine > 0.99) ++quant_ok;
      if (s.rel_l2 > worst_rel) { worst_rel = s.rel_l2; worst_name = s.name; }
      if (s.cosine < worst_cos) worst_cos = s.cosine;
    }
  }
  ok &= check(f32_total == 0 || f32_exact == f32_total, "F32 records are bit-exact");
  ok &= check(quant_total == 0 || quant_ok == quant_total,
              "quantised records within rel_L2 < 0.10 and cos > 0.99");

  // ---------------------------------------------------------------- determinism
  const std::string out2 = out_path + ".again";
  if (!WriteN22File(out2, spec.spec_sha256, res.tensors, err)) {
    std::printf("[pack] FAIL: %s\n", err.c_str());
    return 1;
  }
  std::string e1, e2;
  const uint64_t h1 = FnvFile(out_path, e1);
  const uint64_t h2 = FnvFile(out2, e2);
  ok &= check(h1 == h2 && h1 != 0, "two writes are byte-identical (deterministic)");
  fs::remove(out2);

  std::printf("\n[pack] %d/%d structural checks\n", structural_pass, structural_total);
  std::printf("[pack] file %llu bytes, fnv1a %016llx\n",
              static_cast<unsigned long long>(fs::file_size(out_path)),
              static_cast<unsigned long long>(h1));
  if (quant_total) {
    std::printf("[pack] worst quantised rel_L2 %.3e (%s), worst cos %.6f\n", worst_rel,
                worst_name.c_str(), worst_cos);
  }
  std::printf("[pack] %s\n", ok ? "PASS" : "FAIL");

  if (!json_path.empty()) {
    std::ofstream js(json_path, std::ios::binary);
    if (js) {
      js << "{\n";
      js << "  \"shard\": \"" << fs::path(shard_path).filename().string() << "\",\n";
      js << "  \"model\": \"" << spec.model_name << "\",\n";
      js << "  \"layer_prefix\": \"" << prefix << "\",\n";
      js << "  \"expert_quant\": \"" << (opts.expert_choice == ExpertQuantChoice::Hot ? "hot" : "cold")
         << "\",\n";
      js << "  \"records\": " << res.stats.size() << ",\n";
      js << "  \"f32_fallbacks\": " << f32_fallbacks << ",\n";
      js << "  \"source_bytes\": " << res.source_bytes << ",\n";
      js << "  \"packed_bytes\": " << res.packed_bytes << ",\n";
      js << "  \"output_bytes\": " << fs::file_size(out_path) << ",\n";
      js << "  \"output_fnv1a64\": \"" << std::hex << h1 << std::dec << "\",\n";
      js << "  \"structural_pass\": " << structural_pass << ",\n";
      js << "  \"structural_total\": " << structural_total << ",\n";
      js << "  \"worst_quant_rel_l2\": " << std::scientific << worst_rel << ",\n";
      js << "  \"worst_quant_cosine\": " << worst_cos << ",\n";
      js << "  \"pass\": " << (ok ? "true" : "false") << ",\n";
      js << "  \"tensors\": [\n";
      for (size_t i = 0; i < res.stats.size(); ++i) {
        const auto& s = res.stats[i];
        js << "    {\"name\":\"" << s.name << "\",\"role\":\"" << TensorRoleName(s.role)
           << "\",\"quant\":\"" << QuantTypeName(s.quant) << "\",\"rows\":" << s.rows
           << ",\"cols\":" << s.cols << ",\"source_bytes\":" << s.source_bytes
           << ",\"packed_bytes\":" << s.packed_bytes << ",\"rel_l2\":" << s.rel_l2
           << ",\"cosine\":" << s.cosine << "}" << (i + 1 < res.stats.size() ? ",\n" : "\n");
      }
      js << "  ]\n}\n";
      std::printf("[pack] wrote %s\n", json_path.c_str());
    }
  }
  return ok ? 0 : 1;
}
