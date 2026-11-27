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
#include "pack/n22_stream.h"
#include "pack/pack_roles.h"
#include "pack/shard_pack.h"

#include <cmath>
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

uint64_t FnvFile(const std::string& path, std::string& err) {  std::ifstream ifs(path, std::ios::binary);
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

namespace {

// Deterministic xorshift so the probe is reproducible.
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
  double Uniform() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return static_cast<double>(s >> 11) / static_cast<double>(1ull << 53);
  }
  // Box-Muller
  double Gauss() {
    const double u1 = Uniform() + 1e-12;
    const double u2 = Uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  }
};

struct ProbeStat {
  double weight_rel_l2 = 0.0;   // dequantised weights vs source
  double out_rel_gauss = 0.0;   // ||Wx - Wq x|| / ||Wx||, Gaussian x
  double out_rel_heavy = 0.0;   // same, heavy-tailed x
  double out_cos_gauss = 1.0;
};

// A linear map's relative output error is invariant to input scale, so only the
// shape of x matters. Gaussian and heavy-tailed inputs bracket the realistic
// range without needing the true activation distribution.
ProbeStat ProbeMatrix(const std::vector<float>& src, uint32_t rows, uint32_t cols, QuantType q,
                      uint64_t seed, int trials, const ScaleSearchOptions& opt) {
  const QuantizedTensor qt = QuantizeMatrixEx("probe", src.data(), rows, cols, q, opt);
  const std::vector<float> dq = DequantizeMatrix(qt);

  ProbeStat st;
  {
    double d2 = 0, n2 = 0;
    for (size_t i = 0; i < src.size() && i < dq.size(); ++i) {
      d2 += (dq[i] - src[i]) * (dq[i] - src[i]);
      n2 += static_cast<double>(src[i]) * src[i];
    }
    st.weight_rel_l2 = std::sqrt(d2) / (std::sqrt(n2) + 1e-30);
  }

  Rng rng(seed);
  std::vector<float> x(cols, 0.0f);
  double acc_g = 0.0, acc_h = 0.0, acc_cos = 0.0;
  for (int t = 0; t < trials; ++t) {
    for (int mode = 0; mode < 2; ++mode) {
      // Heavy-tailed draws are chosen pseudo-randomly per element rather than at a
      // fixed index, so outliers are not always the same offset inside a
      // quantisation group (which would make the test look like it varied).
      Rng pick(seed * 6364136223846793005ull + static_cast<uint64_t>(t) * 131u +
               static_cast<uint64_t>(mode));
      for (uint32_t i = 0; i < cols; ++i) {
        double v = rng.Gauss();
        if (mode == 1 && pick.Uniform() < (1.0 / 64.0)) v *= 8.0;
        x[i] = static_cast<float>(v);
      }
      double d2 = 0, n2 = 0, dot = 0, a2 = 0, b2 = 0;
      for (uint32_t r = 0; r < rows; ++r) {
        const float* wa = src.data() + static_cast<size_t>(r) * cols;
        const float* wb = dq.data() + static_cast<size_t>(r) * cols;
        double ya = 0.0, yb = 0.0;
        for (uint32_t c = 0; c < cols; ++c) {
          ya += static_cast<double>(wa[c]) * x[c];
          yb += static_cast<double>(wb[c]) * x[c];
        }
        d2 += (yb - ya) * (yb - ya);
        n2 += ya * ya;
        dot += ya * yb;
        a2 += ya * ya;
        b2 += yb * yb;
      }
      const double rel = std::sqrt(d2) / (std::sqrt(n2) + 1e-30);
      if (mode == 0) {
        acc_g += rel;
        // A zero reconstruction is not "perfectly similar": report 0, not 1.
        acc_cos += (a2 > 0 && b2 > 0) ? (dot / (std::sqrt(a2) * std::sqrt(b2))) : 0.0;
      } else {
        acc_h += rel;
      }
    }
  }
  st.out_rel_gauss = acc_g / trials;
  st.out_rel_heavy = acc_h / trials;
  st.out_cos_gauss = acc_cos / trials;
  return st;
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
  bool stream_mode = false;
  bool mark_complete = false;
  uint64_t toc_slots = kN22DefaultTocReserve;
  int probe_count = 0;
  bool has_probe_quant = false;
  QuantType probe_quant = QuantType::Q4_G32;
  for (int i = 5; i < argc; ++i) {
    const std::string a = Narrow(argv[i]);
    if (a == "--complete") {
      mark_complete = true;
    } else if (a == "--stream") {
      stream_mode = true;
    } else if (a == "--toc-slots" && i + 1 < argc) {
      toc_slots = std::stoull(Narrow(argv[++i]));
    } else if (a == "--probe" && i + 1 < argc) {
      probe_count = std::stoi(Narrow(argv[++i]));
    } else if (a == "--probe-quant" && i + 1 < argc) {
      const std::string v = Narrow(argv[++i]);
      if (v == "F32") probe_quant = QuantType::F32;
      else if (v == "Q8_G32") probe_quant = QuantType::Q8_G32;
      else if (v == "Q4_G32") probe_quant = QuantType::Q4_G32;
      else if (v == "Q3_G32") probe_quant = QuantType::Q3_G32;
      else { std::printf("[pack] FAIL: --probe-quant wants F32|Q8_G32|Q4_G32|Q3_G32\n"); return 2; }
      has_probe_quant = true;
    } else if (a == "--experts" && i + 1 < argc) {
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
  if (stream_mode) {
    N22StreamWriter w;
    if (!w.Open(out_path, spec.spec_sha256, toc_slots, err,
                mark_complete ? kN22FlagComplete : 0u)) {
      std::printf("[pack] FAIL: %s\n", err.c_str());
      return 1;
    }
    for (const auto& t : res.tensors) {
      if (!w.Append(t, err)) {
        std::printf("[pack] FAIL: %s\n", err.c_str());
        return 1;
      }
    }
    if (!w.Close(err)) {
      std::printf("[pack] FAIL: %s\n", err.c_str());
      return 1;
    }
  } else if (!WriteN22File(out_path, spec.spec_sha256, res.tensors, err,
                            mark_complete ? kN22FlagComplete : 0u)) {
    std::printf("[pack] FAIL: %s\n", err.c_str());
    return 1;
  }

  // ---------------------------------------------------------------- reload
  if (stream_mode) {
    // File-backed reader: opens by reading the header and TOC only, so a store
    // far larger than RAM can still be inspected record by record.
    N22FileReader r;
    if (!r.Open(out_path, err)) {
      std::printf("[pack] FAIL: reader: %s\n", err.c_str());
      return 1;
    }
    ok &= check(r.Header().num_records == res.tensors.size(), "streamed record count round-trips");
    ok &= check(r.Header().data_offset >= r.Header().toc_offset + r.Header().toc_bytes,
                "data section starts after the TOC");
    ok &= check(r.FileSize() > 0 && r.TocBytesRead() < r.FileSize(),
                "reader touched only header + TOC, not the payload");
    std::printf("[pack] reader cost: %llu bytes of %llu (%.4f%%)\n",
                static_cast<unsigned long long>(r.TocBytesRead()),
                static_cast<unsigned long long>(r.FileSize()),
                100.0 * static_cast<double>(r.TocBytesRead()) / static_cast<double>(r.FileSize()));

    bool all_hash = true, all_len = true, all_found = true;
    std::string first_bad;
    for (const auto& s : res.stats) {
      const N22RecordEntry* e = r.Find(s.name);
      if (!e) { all_found = false; first_bad = s.name; break; }
      if (!r.VerifyHash(*e, err)) { all_hash = false; first_bad = s.name + ": " + err; break; }
      std::vector<uint8_t> buf;
      if (!r.ReadRecord(s.name, buf, err) || buf.size() != e->record_bytes) {
        all_len = false;
        first_bad = s.name;
        break;
      }
    }
    ok &= check(all_found, "every streamed record is findable by name");
    ok &= check(all_hash, "every streamed record verifies against its recorded FNV-1a");
    ok &= check(all_len, "every streamed record reads back at full length");
    if (!first_bad.empty()) std::printf("[pack] first bad record: %s\n", first_bad.c_str());
  } else {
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
  }

  // ---------------------------------------------------------------- accuracy
  // Bounds are per-quant sanity bands, not quality targets: each is set wide
  // enough to accommodate what the quantiser actually achieves on real weights,
  // so a broken quantiser trips it and a known-good one does not. A single global
  // threshold cannot serve both, because the spec's own cold-tail policy requires
  // Q3 experts that sit well above any Q4-derived bound.
  auto band_rel = [](QuantType q) {
    switch (q) {
      case QuantType::F32: return 1e-12;
      case QuantType::I64: return 1e-12;
      case QuantType::Q8_G32: return 0.02;
      case QuantType::Q4_G32: return 0.12;
      case QuantType::Q3_G32: return 0.25;
    }
    return 0.0;
  };
  auto band_cos = [](QuantType q) {
    switch (q) {
      case QuantType::F32: return 0.999999;
      case QuantType::I64: return 0.999999;
      case QuantType::Q8_G32: return 0.999;
      case QuantType::Q4_G32: return 0.99;
      case QuantType::Q3_G32: return 0.97;
    }
    return 1.0;
  };

  int f32_exact = 0, f32_total = 0, in_band = 0, quant_total = 0;
  double worst_rel = 0.0, worst_cos = 1.0;
  std::string worst_name;
  int out_of_band = 0;
  for (const auto& s : res.stats) {
    if (s.quant == QuantType::F32 || s.quant == QuantType::I64) {
      ++f32_total;
      if (s.rel_l2 < 1e-12) ++f32_exact;
    } else {
      ++quant_total;
      if (s.rel_l2 < band_rel(s.quant) && s.cosine > band_cos(s.quant)) ++in_band; else ++out_of_band;
      if (s.rel_l2 > worst_rel) { worst_rel = s.rel_l2; worst_name = s.name; }
      if (s.cosine < worst_cos) worst_cos = s.cosine;
    }
  }
  ok &= check(f32_total == 0 || f32_exact == f32_total, "F32 records are bit-exact");
  ok &= check(quant_total == 0 || in_band == quant_total,
              "quantised records within their per-quant sanity band");

  // ---------------------------------------------------------------- operator probe
  // Weight-space rel_L2 is not the number that matters; the operator output error
  // is. A linear map's relative output error is scale-invariant, so this reports
  // it for Gaussian and heavy-tailed inputs on real expert weights.
  double probe_out_gauss = 0.0, probe_out_heavy = 0.0, probe_w = 0.0, probe_cos = 0.0;
  int probe_done = 0;
  if (probe_count > 0) {
    const StTensor* stacked = nullptr;
    for (const auto& t : st.Tensors()) {
      if (t.name.rfind(prefix, 0) != 0) continue;
      if (t.Ndim() == 3 && t.name.find(".experts.") != std::string::npos) { stacked = &t; break; }
    }
    if (!stacked) {
      std::printf("\n[probe] no stacked expert tensor under this prefix\n");
    } else {
      const uint64_t n_exp = stacked->shape[0];
      const uint32_t rows = static_cast<uint32_t>(stacked->shape[1]);
      const uint32_t cols = static_cast<uint32_t>(stacked->shape[2]);
      const uint64_t per_expert = static_cast<uint64_t>(rows) * cols *
                                  SafetensorsFile::DtypeSize(stacked->dtype);
      const QuantType q =
          has_probe_quant
              ? probe_quant
              : QuantForRole(spec, ClassifyTensorRole(stacked->name.substr(prefix.size())),
                             opts.expert_choice);
      const int want = probe_count < static_cast<int>(n_exp) ? probe_count : static_cast<int>(n_exp);
      const int stride = want > 0 ? static_cast<int>(n_exp / want) : 1;

      std::printf("\n[probe] %s  %llu experts of [%u x %u], quant %s, sampling every %d\n",
                  stacked->name.c_str(), static_cast<unsigned long long>(n_exp), rows, cols,
                  QuantTypeName(q), stride);

      // Three scale-search configurations, so the benefit of the existing MSE
      // sweep is measured rather than assumed, and leftover headroom is visible.
      static const float kWide[25] = {0.55f, 0.58f, 0.61f, 0.64f, 0.67f, 0.70f, 0.73f, 0.76f,
                                      0.79f, 0.82f, 0.85f, 0.88f, 0.91f, 0.94f, 0.97f, 1.00f,
                                      1.03f, 1.06f, 1.09f, 1.12f, 1.15f, 1.18f, 1.21f, 1.24f,
                                      1.27f};
      ScaleSearchOptions opts3[3];
      opts3[0].enabled = false;                     // alpha = 1.0 only
      opts3[1].enabled = true;                      // built-in 7-point sweep
      opts3[2].enabled = true;                      // wide 25-point sweep
      opts3[2].alphas = kWide;
      opts3[2].n_alphas = 25;
      static const char* kNames[3] = {"no search (alpha=1.0)", "built-in 7-point",
                                      "wide 25-point"};

      std::vector<uint8_t> raw;
      std::vector<float> slice;
      double acc[3][3] = {{0}};  // [config][weight, gauss, heavy]
      double acc_cos[3] = {0, 0, 0};
      int used = 0;
      for (int k = 0; k < want; ++k) {
        const uint64_t e = static_cast<uint64_t>(k) * stride;
        if (e >= n_exp) break;
        if (!st.ReadRawRange(*stacked, e * per_expert, per_expert, raw, err)) break;
        if (!st.ConvertToF32(stacked->dtype, raw.data(), raw.size(), slice, err)) break;
        for (int c = 0; c < 3; ++c) {
          const ProbeStat ps = ProbeMatrix(slice, rows, cols, q, 6700u + e, 4, opts3[c]);
          acc[c][0] += ps.weight_rel_l2;
          acc[c][1] += ps.out_rel_gauss;
          acc[c][2] += ps.out_rel_heavy;
          acc_cos[c] += ps.out_cos_gauss;
        }
        ++used;
      }
      if (used > 0) {
        std::printf("[probe] %d experts, 4 trials each\n", used);
        std::printf("[probe] %-24s %12s %12s %12s %10s\n", "scale search", "weight", "out gauss",
                    "out heavy", "cos");
        for (int c = 0; c < 3; ++c) {
          std::printf("[probe] %-24s %12.4e %12.4e %12.4e %10.6f\n", kNames[c], acc[c][0] / used,
                      acc[c][1] / used, acc[c][2] / used, acc_cos[c] / used);
        }
        probe_w = acc[1][0] / used;
        probe_out_gauss = acc[1][1] / used;
        probe_out_heavy = acc[1][2] / used;
        probe_cos = acc_cos[1] / used;
        probe_done = used;
      }
    }
  }

  // ---------------------------------------------------------------- determinism
  const std::string out2 = out_path + ".again";
  if (stream_mode) {
    N22StreamWriter w2;
    if (!w2.Open(out2, spec.spec_sha256, toc_slots, err,
                mark_complete ? kN22FlagComplete : 0u)) {
      std::printf("[pack] FAIL: %s\n", err.c_str());
      return 1;
    }
    for (const auto& t : res.tensors) {
      if (!w2.Append(t, err)) { std::printf("[pack] FAIL: %s\n", err.c_str()); return 1; }
    }
    if (!w2.Close(err)) { std::printf("[pack] FAIL: %s\n", err.c_str()); return 1; }
  } else if (!WriteN22File(out2, spec.spec_sha256, res.tensors, err,
                            mark_complete ? kN22FlagComplete : 0u)) {
    std::printf("[pack] FAIL: %s\n", err.c_str());
    return 1;
  }
  std::string e1, e2;
  const uint64_t h1 = FnvFile(out_path, e1);
  const uint64_t h2 = FnvFile(out2, e2);
  ok &= check(h1 == h2 && h1 != 0, "two writes are byte-identical (deterministic)");
  fs::remove(out2);

  std::printf("\n[pack] layer marked: %s\n",
              mark_complete ? "COMPLETE" : "PARTIAL (single-shard; not marked complete)");
  std::printf("[pack] %d/%d structural checks\n", structural_pass, structural_total);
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
      js << "  \"probe_experts\": " << probe_done << ",\n";
      js << "  \"probe_weight_rel_l2\": " << probe_w << ",\n";
      js << "  \"probe_out_rel_gauss\": " << probe_out_gauss << ",\n";
      js << "  \"probe_out_rel_heavy\": " << probe_out_heavy << ",\n";
      js << "  \"probe_out_cos_gauss\": " << probe_cos << ",\n";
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
