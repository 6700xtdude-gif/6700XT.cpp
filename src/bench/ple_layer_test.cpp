// Taylormade — PLE layer numeric verification against the reference forward pass.
//
// The fixture (test_data/ple/ple_layer_fixture.bin) is built by
// scripts/ple_layer_oracle.py from real checkpoint weights plus the exact
// embedding rows addressed by the test tokens, gathered with HTTP range requests.
// It contains the reference PLE output, so this compares C++ against the
// reference maths on real data rather than synthetic weights.
//
// Usage: n22_ple_layer_test <fixture.bin> [out.json]

#include "core/ple_layer.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

using tmade::PleLayer;
using tmade::PleLayerShape;
using tmade::PleLayerWeights;

namespace {

struct Fixture {
  std::vector<std::pair<std::string, std::vector<float>>> items;
  std::vector<std::pair<std::string, std::vector<uint32_t>>> shapes;

  const std::vector<float>& Get(const std::string& name) const {
    for (const auto& kv : items) {
      if (kv.first == name) return kv.second;
    }
    static const std::vector<float> empty;
    return empty;
  }
  std::vector<uint32_t> Shape(const std::string& name) const {
    for (const auto& kv : shapes) {
      if (kv.first == name) return kv.second;
    }
    return {};
  }
};

template <typename T>
bool ReadPod(std::ifstream& ifs, T& out) {
  ifs.read(reinterpret_cast<char*>(&out), sizeof(T));
  return static_cast<bool>(ifs);
}

bool LoadFixture(const std::string& path, Fixture& fx, std::string& err) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) { err = "cannot open " + path; return false; }
  char magic[4]{};
  ifs.read(magic, 4);
  if (std::memcmp(magic, "PLEF", 4) != 0) { err = "bad PLEF magic"; return false; }
  uint32_t count = 0;
  if (!ReadPod(ifs, count)) { err = "truncated header"; return false; }
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t nlen = 0;
    if (!ReadPod(ifs, nlen)) { err = "truncated name length"; return false; }
    std::string name(nlen, '\0');
    ifs.read(name.data(), nlen);
    uint32_t ndim = 0;
    if (!ReadPod(ifs, ndim)) { err = "truncated ndim"; return false; }
    std::vector<uint32_t> dims(ndim);
    if (ndim) ifs.read(reinterpret_cast<char*>(dims.data()), ndim * 4);
    uint64_t nbytes = 0;
    if (!ReadPod(ifs, nbytes)) { err = "truncated nbytes"; return false; }
    std::vector<float> data(static_cast<size_t>(nbytes / 4));
    if (nbytes) ifs.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(nbytes));
    if (!ifs) { err = "truncated tensor body: " + name; return false; }
    fx.items.emplace_back(name, std::move(data));
    fx.shapes.emplace_back(name, std::move(dims));
  }
  return true;
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
  if (argc < 2) {
    std::printf("usage: n22_ple_layer_test <fixture.bin> [out.json]\n");
    return 2;
  }
  auto narrow = [](const wchar_t* w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<size_t>(n > 0 ? n - 1 : 0), '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    return s;
  };
  const std::string path = narrow(argv[1]);

  Fixture fx;
  std::string err;
  if (!LoadFixture(path, fx, err)) {
    std::printf("[ple] FAIL: %s\n", err.c_str());
    return 1;
  }
  std::printf("[ple] fixture tensors: %zu\n", fx.items.size());
  for (const auto& kv : fx.items) {
    const auto d = fx.Shape(kv.first);
    std::printf("  %-18s [", kv.first.c_str());
    for (size_t i = 0; i < d.size(); ++i) std::printf("%s%u", i ? "," : "", d[i]);
    std::printf("]\n");
  }

  PleLayerShape shape;
  const auto& meta = fx.Get("meta");
  if (meta.size() < 5) { std::printf("[ple] FAIL: fixture missing meta\n"); return 1; }
  shape.hidden = static_cast<uint32_t>(meta[0]);
  shape.hc_count = static_cast<uint32_t>(meta[1]);
  shape.ple_embed_dim = static_cast<uint32_t>(meta[2]);
  shape.conv_kernel = static_cast<uint32_t>(meta[3]);
  shape.conv_dilation = static_cast<uint32_t>(meta[4]);
  shape.rms_eps = 1e-6f;
  std::printf("[ple] shape from fixture: hidden=%u hc=%u emb=%u conv_k=%u dil=%u\n",
              shape.hidden, shape.hc_count, shape.ple_embed_dim, shape.conv_kernel,
              shape.conv_dilation);

  PleLayerWeights w;
  w.key_proj = fx.Get("key_proj.weight");
  w.value_proj = fx.Get("value_proj.weight");
  w.norm_key = fx.Get("norm_key.weight");
  w.norm_query = fx.Get("norm_query.weight");
  w.norm_conv = fx.Get("norm_conv.weight");
  w.conv1d = fx.Get("conv1d.weight");

  PleLayer layer;
  if (!layer.Init(shape, w, err)) {
    std::printf("[ple] FAIL: %s\n", err.c_str());
    return 1;
  }

  const auto& emb = fx.Get("embeddings");
  const auto& hin = fx.Get("hidden_in");
  const auto& ref = fx.Get("ref_ple_out");
  const auto& ref_gate = fx.Get("ref_gate");
  const uint32_t T = static_cast<uint32_t>(fx.Shape("embeddings").empty()
                                               ? 0
                                               : fx.Shape("embeddings")[0]);
  if (T == 0 || ref.empty()) { std::printf("[ple] FAIL: fixture missing reference\n"); return 1; }

  std::vector<float> out(ref.size(), 0.0f);
  if (!layer.Forward(hin.data(), emb.data(), T, out.data())) {
    std::printf("[ple] FAIL: forward returned false\n");
    return 1;
  }

  // ---------------------------------------------------------------- compare
  double diff_sq = 0.0, ref_sq = 0.0, max_abs = 0.0;
  for (size_t i = 0; i < out.size(); ++i) {
    const double d = static_cast<double>(out[i]) - static_cast<double>(ref[i]);
    diff_sq += d * d;
    ref_sq += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    const double a = std::fabs(d);
    if (a > max_abs) max_abs = a;
  }
  const double rel_l2 = std::sqrt(diff_sq) / (std::sqrt(ref_sq) + 1e-30);
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < out.size(); ++i) {
    dot += static_cast<double>(out[i]) * static_cast<double>(ref[i]);
    na += static_cast<double>(out[i]) * static_cast<double>(out[i]);
    nb += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
  }
  const double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);

  // Gates are compared too: they are the only place a sign error could hide
  // behind a cosine that still looks healthy.
  double gate_max = 0.0;
  if (!ref_gate.empty() && layer.LastGate().size() == ref_gate.size()) {
    for (size_t i = 0; i < ref_gate.size(); ++i) {
      const double d = std::fabs(static_cast<double>(layer.LastGate()[i]) -
                                 static_cast<double>(ref_gate[i]));
      if (d > gate_max) gate_max = d;
    }
  }

  std::printf("\n[ple] T=%u  elements=%zu\n", T, out.size());
  std::printf("[ple] rel_L2 = %.3e   cos = %.9f   max|diff| = %.3e   gate max|diff| = %.3e\n",
              rel_l2, cos, max_abs, gate_max);

  // Same bar M2 used for kernel-vs-reference FP32 comparisons.
  const bool ok = (rel_l2 < 1e-4) && (cos > 0.99999) && (gate_max < 1e-4);
  std::printf("[ple] %s\n", ok ? "PASS" : "FAIL");

  if (argc > 2) {
    const std::string js_path = narrow(argv[2]);
    std::ofstream js(js_path, std::ios::binary);
    if (js) {
      js << "{\n";
      js << "  \"T\": " << T << ",\n";
      js << "  \"elements\": " << out.size() << ",\n";
      js << "  \"rel_l2\": " << std::scientific << rel_l2 << ",\n";
      js << "  \"cosine\": " << cos << ",\n";
      js << "  \"max_abs_diff\": " << max_abs << ",\n";
      js << "  \"gate_max_abs_diff\": " << gate_max << ",\n";
      js << "  \"pass\": " << (ok ? "true" : "false") << "\n";
      js << "}\n";
      std::printf("[ple] wrote %s\n", js_path.c_str());
    }
  }
  return ok ? 0 : 1;
}
