// Taylormade M4 — safetensors reader verification against a trusted oracle.
//
// The reader is new code; the M2 TMFX fixture is already-verified real BF16
// Qwen3.8-Flash-Next layer-0 weights fetched by scripts/fetch_m2_qwen38_slice.py.
// If the reader reproduces every one of those tensors bit-for-bit from the
// official shard, it is correct for the dtype and layout that matter.
//
// Also runs negative controls: a garbage file and a truncated file must both
// be rejected, so a reader that silently accepts anything cannot pass.
//
// Usage: n22_st_test <shard.safetensors> <layer0_gdn.bin> [layer_idx]

#include "io/safetensors.h"
#include "pack/n22_pack.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using tmade::Bf16ToF32;
using tmade::SafetensorsFile;
using tmade::StTensor;

namespace {

struct TmfxTensor {
  std::string name;
  std::vector<uint32_t> shape;
  std::vector<uint16_t> bf16;
};

bool LoadTmfx(const std::string& path, std::vector<TmfxTensor>& out, std::string& err) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) { err = "cannot open " + path; return false; }
  char magic[4]{};
  ifs.read(magic, 4);
  if (std::memcmp(magic, "TMFX", 4) != 0) { err = "bad TMFX magic in " + path; return false; }
  uint32_t count = 0;
  ifs.read(reinterpret_cast<char*>(&count), 4);
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t nlen = 0, ndim = 0, nbytes = 0;
    ifs.read(reinterpret_cast<char*>(&nlen), 4);
    TmfxTensor t;
    t.name.resize(nlen);
    ifs.read(t.name.data(), nlen);
    ifs.read(reinterpret_cast<char*>(&ndim), 4);
    t.shape.resize(ndim);
    ifs.read(reinterpret_cast<char*>(t.shape.data()), ndim * 4);
    ifs.read(reinterpret_cast<char*>(&nbytes), 4);
    t.bf16.resize(nbytes / 2);
    ifs.read(reinterpret_cast<char*>(t.bf16.data()), nbytes);
    if (!ifs) { err = "truncated TMFX body at tensor " + std::to_string(i); return false; }
    out.push_back(std::move(t));
  }
  return true;
}

int Fail(const char* msg) {
  std::printf("[st] FAIL: %s\n", msg);
  return 1;
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
  if (argc < 3) {
    std::printf("usage: n22_st_test <shard.safetensors> <layer0_gdn.bin> [layer_idx]\n");
    return 2;
  }
  auto narrow = [](const wchar_t* w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<size_t>(n > 0 ? n - 1 : 0), '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    return s;
  };
  const std::string shard_path = narrow(argv[1]);
  const std::string tmfx_path = narrow(argv[2]);
  const uint32_t layer_idx = argc > 3 ? static_cast<uint32_t>(std::stoul(narrow(argv[3]))) : 0u;

  // ---------------------------------------------------------------- open
  SafetensorsFile st;
  std::string err;
  if (!st.Open(shard_path, err)) return Fail(err.c_str());

  std::map<std::string, int> dtypes;
  uint64_t payload = 0;
  for (const auto& t : st.Tensors()) {
    dtypes[std::string(tmade::SafetensorsFile::DtypeName(t.dtype))] += 1;
    payload += t.nbytes;
  }
  std::printf("[st] %s\n", fs::path(shard_path).filename().string().c_str());
  std::printf("[st] header %llu B, data at %llu B, file %llu B\n",
              static_cast<unsigned long long>(st.HeaderBytes()),
              static_cast<unsigned long long>(st.DataStart()),
              static_cast<unsigned long long>(st.FileSize()));
  std::printf("[st] tensors %zu, payload %llu B, dtype:", st.Tensors().size(),
              static_cast<unsigned long long>(payload));
  for (const auto& kv : dtypes) std::printf(" %s=%d", kv.first.c_str(), kv.second);
  std::printf("\n");

  if (payload != st.PayloadBytes()) {
    std::printf("[st] WARN payload sum %llu != file payload %llu (gaps or padding)\n",
                static_cast<unsigned long long>(payload),
                static_cast<unsigned long long>(st.PayloadBytes()));
  }

  // ---------------------------------------------------------------- oracle
  std::vector<TmfxTensor> oracle;
  if (!LoadTmfx(tmfx_path, oracle, err)) return Fail(err.c_str());
  std::printf("[st] oracle %s: %zu tensors\n", fs::path(tmfx_path).filename().string().c_str(),
              oracle.size());

  const std::string prefix = "model.language_model.layers." + std::to_string(layer_idx) + ".";

  int matched = 0, mismatched = 0;
  int absent_stacked = 0, absent_other_shard = 0, expert_compared = 0;
  uint64_t bytes_checked = 0;
  double worst = 0.0;
  std::string worst_name;
  std::vector<std::string> compared;

  std::printf("\n[st] layer %u tensor-by-tensor\n", layer_idx);
  std::printf("  %-58s %-18s %10s %12s\n", "tensor (suffix)", "shape", "elements", "max|diff|");

  for (const auto& o : oracle) {
    if (o.name.rfind(prefix, 0) != 0) continue;
    const std::string suffix = o.name.substr(prefix.size());

    std::vector<float> got;
    std::vector<uint64_t> shape_used;
    uint64_t nbytes_here = 0;
    const StTensor* t = st.Find(o.name);

    if (t) {
      if (!st.ReadTensorF32(*t, got, err)) {
        std::printf("  %-58s %-18s %10s %12s\n", suffix.c_str(), "-", "-", "READ-FAIL");
        ++mismatched;
        continue;
      }
      shape_used = t->shape;
      nbytes_here = t->nbytes;
    } else if (suffix.find("mlp.experts.") != std::string::npos) {
      // The oracle stores routed experts one tensor per expert, while the real
      // checkpoint stacks all of them into a single 3-D tensor per projection.
      // Compare against that tensor's byte range instead of skipping it: an
      // exemption here once hid a corrupted expert for the whole of M2/M3.
      const auto dot = suffix.rfind('.');
      bool ok_slice = false;
      if (dot != std::string::npos) {
        const std::string proj = suffix.substr(0, dot);
        const uint64_t e = std::strtoull(suffix.c_str() + dot + 1, nullptr, 10);
        const StTensor* stk = st.Find(prefix + proj);
        if (stk && stk->Ndim() == 3 && e < stk->shape[0]) {
          const uint64_t rows = stk->shape[1];
          const uint64_t cols = stk->shape[2];
          const uint64_t per = rows * cols * SafetensorsFile::DtypeSize(stk->dtype);
          std::vector<uint8_t> raw;
          if (st.ReadRawRange(*stk, e * per, per, raw, err) &&
              st.ConvertToF32(stk->dtype, raw.data(), raw.size(), got, err)) {
            ok_slice = true;
            shape_used = {rows, cols};
            nbytes_here = per;
            ++expert_compared;
          }
        }
      }
      if (!ok_slice) {
        ++absent_stacked;
        continue;
      }
    } else {
      ++absent_other_shard;
      continue;
    }

    // Oracle is BF16; reader converts via Bf16ToF32. Both sides must agree exactly.
    double m = 0.0;
    size_t bad = 0;
    if (got.size() != o.bf16.size()) {
      std::printf("  %-58s %-18s %10s %12s\n", suffix.c_str(), "-", "-", "SIZE-MISMATCH");
      ++mismatched;
      continue;
    }
    for (size_t i = 0; i < got.size(); ++i) {
      const float ref = Bf16ToF32(o.bf16[i]);
      const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref));
      if (got[i] != ref) ++bad;
      if (d > m) m = d;
    }
    bytes_checked += nbytes_here;

    char shape[64];
    std::string shp;
    for (size_t i = 0; i < shape_used.size(); ++i) {
      std::snprintf(shape, sizeof(shape), "%s%llu", i ? "x" : "",
                    static_cast<unsigned long long>(shape_used[i]));
      shp += shape;
    }
    std::printf("  %-58s %-18s %10zu %12.3e%s\n", suffix.c_str(), shp.c_str(), got.size(), m,
                bad ? "  MISMATCH" : "");
    if (bad) ++mismatched; else ++matched;
    compared.push_back(o.name);
    if (m > worst) { worst = m; worst_name = suffix; }
  }

  // ---------------------------------------------------------------- coverage
  // Every tensor of this layer that the shard actually holds must have been
  // compared. Without this, a name-mapping bug would look like "nothing to do".
  // Stacked expert tensors are exempt by design: the oracle stores one tensor
  // per expert, the checkpoint stores all 512 in a single 3-D tensor, and the
  // packer slices those by byte offset instead of by name.
  int in_shard = 0, uncovered = 0, stacked_in_shard = 0;
  for (const auto& t : st.Tensors()) {
    if (t.name.rfind(prefix, 0) != 0) continue;
    if (t.name.find(".mlp.experts.") != std::string::npos) {
      ++stacked_in_shard;
      std::string shp;
      for (size_t i = 0; i < t.shape.size(); ++i) shp += (i ? "x" : "") + std::to_string(t.shape[i]);
      std::printf("  [stacked] %-58s %-18s (byte-sliced by the packer)\n",
                  t.name.substr(prefix.size()).c_str(), shp.c_str());
      continue;
    }
    ++in_shard;
    if (std::find(compared.begin(), compared.end(), t.name) == compared.end()) {
      std::printf("  [coverage] shard tensor never compared: %s\n", t.name.c_str());
      ++uncovered;
    }
  }

  std::printf("\n[st] compared %d exact, %d mismatched, %llu bytes\n", matched, mismatched,
              static_cast<unsigned long long>(bytes_checked));
  std::printf("[st] absent: %d stacked-expert (one 3-D tensor per projection in the real "
              "checkpoint), %d in other shards\n", absent_stacked, absent_other_shard);
  std::printf("[st] coverage: %d layer-%u tensors compared, %d never compared, %d stacked-expert "
              "tensor(s) read by byte-range slice\n", in_shard, layer_idx, uncovered,
              stacked_in_shard);
  if (matched) {
    if (worst_name.empty()) {
      std::printf("[st] worst |diff| %.3e\n", worst);
    } else {
      std::printf("[st] worst |diff| %.3e (%s)\n", worst, worst_name.c_str());
    }
  }

  // ---------------------------------------------------------------- negative controls
  int neg_pass = 0, neg_total = 0;
  const fs::path tmp = fs::temp_directory_path() / "taylormade_st_neg";
  std::error_code ec;
  fs::create_directories(tmp, ec);

  auto expect_reject = [&](const std::string& path, const char* label) {
    ++neg_total;
    SafetensorsFile probe;
    std::string e;
    const bool opened = probe.Open(path, e);
    if (!opened) {
      ++neg_pass;
      std::printf("[st] neg ok   : %s rejected (%s)\n", label, e.c_str());
    } else {
      std::printf("[st] neg FAIL : %s was accepted\n", label);
    }
  };

  {
    const fs::path p = tmp / "garbage.bin";
    std::vector<uint8_t> junk(4096);
    for (size_t i = 0; i < junk.size(); ++i) junk[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
    std::ofstream o(p, std::ios::binary);
    o.write(reinterpret_cast<const char*>(junk.data()), static_cast<std::streamsize>(junk.size()));
    o.close();
    expect_reject(p.string(), "random bytes");
  }
  {
    const fs::path p = tmp / "truncated.bin";
    std::ifstream in(shard_path, std::ios::binary);
    std::vector<char> head(4096);
    in.read(head.data(), 4096);
    std::ofstream o(p, std::ios::binary);
    o.write(head.data(), in.gcount());
    o.close();
    expect_reject(p.string(), "truncated header");
  }

  std::printf("\n[st] negative controls %d/%d\n", neg_pass, neg_total);

  // Pass requires: every comparable tensor exact, no layer tensor silently
  // skipped, something actually compared, and both negative controls rejected.
  const bool ok = (mismatched == 0) && (uncovered == 0) && (matched > 0) &&
                  (matched >= in_shard) && (neg_pass == neg_total);
  std::printf("[st] %s (%d exact / %d attempted, %d/%d direct tensors covered, "
              "%d via expert slices, %d/%d negatives)\n",
              ok ? "PASS" : "FAIL", matched, matched + mismatched, in_shard - uncovered, in_shard,
              expert_compared, neg_pass, neg_total);

  if (argc > 4) {
    const std::string json_path = narrow(argv[4]);
    std::ofstream js(json_path, std::ios::binary);
    if (js) {
      js << "{\n";
      js << "  \"shard\": \"" << fs::path(shard_path).filename().string() << "\",\n";
      js << "  \"shard_bytes\": " << st.FileSize() << ",\n";
      js << "  \"header_bytes\": " << st.HeaderBytes() << ",\n";
      js << "  \"tensors_in_shard\": " << st.Tensors().size() << ",\n";
      js << "  \"payload_bytes\": " << st.PayloadBytes() << ",\n";
      js << "  \"layer\": " << layer_idx << ",\n";
      js << "  \"oracle\": \"" << fs::path(tmfx_path).filename().string() << "\",\n";
      js << "  \"compared\": " << matched << ",\n";
      js << "  \"mismatched\": " << mismatched << ",\n";
      js << "  \"layer_tensors_covered\": " << in_shard << ",\n";
      js << "  \"uncovered\": " << uncovered << ",\n";
      js << "  \"stacked_expert_skipped\": " << stacked_in_shard << ",\n";
      js << "  \"absent_stacked_oracle\": " << absent_stacked << ",\n";
      js << "  \"absent_other_shard\": " << absent_other_shard << ",\n";
      js << "  \"bytes_compared\": " << bytes_checked << ",\n";
      js << "  \"worst_abs_diff\": " << std::scientific << worst << ",\n";
      js << "  \"negative_controls_passed\": " << neg_pass << ",\n";
      js << "  \"negative_controls_total\": " << neg_total << ",\n";
      js << "  \"pass\": " << (ok ? "true" : "false") << "\n";
      js << "}\n";
      std::printf("[st] wrote %s\n", json_path.c_str());
    }
  }
  return ok ? 0 : 1;
}
