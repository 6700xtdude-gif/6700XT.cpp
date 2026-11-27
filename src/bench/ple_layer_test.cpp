// Taylormade — PLE layer numeric verification against the reference forward pass.
//
// The fixture (test_data/ple/ple_layer_fixture.bin) is built by
// scripts/ple_layer_oracle.py from real checkpoint weights plus the exact
// embedding rows addressed by the test tokens, gathered with HTTP range requests.
//
// Three checks:
//   1. prefill vs the reference output          (is the maths right?)
//   2. one-token decode steps vs the same prefill (is the conv state threaded?)
//   3. state must actually persist between calls (a sentinel that fails if the
//      conv history is ignored, so check 2 cannot pass vacuously)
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

struct Diff {
  double rel_l2 = 0.0;
  double cos = 0.0;
  double max_abs = 0.0;
};

Diff Compare(const std::vector<float>& a, const std::vector<float>& b) {
  Diff d;
  double diff_sq = 0.0, ref_sq = 0.0, dot = 0.0, a2 = 0.0, b2 = 0.0;
  const size_t n = a.size() < b.size() ? a.size() : b.size();
  for (size_t i = 0; i < n; ++i) {
    const double x = a[i], y = b[i];
    const double e = x - y;
    diff_sq += e * e;
    ref_sq += y * y;
    dot += x * y;
    a2 += x * x;
    b2 += y * y;
    const double m = std::fabs(e);
    if (m > d.max_abs) d.max_abs = m;
  }
  d.rel_l2 = std::sqrt(diff_sq) / (std::sqrt(ref_sq) + 1e-30);
  d.cos = (a2 > 0.0 && b2 > 0.0) ? (dot / (std::sqrt(a2) * std::sqrt(b2))) : 0.0;
  return d;
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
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

  PleLayerShape shape;
  const auto& meta = fx.Get("meta");
  if (meta.size() < 5) { std::printf("[ple] FAIL: fixture missing meta\n"); return 1; }
  shape.hidden = static_cast<uint32_t>(meta[0]);
  shape.hc_count = static_cast<uint32_t>(meta[1]);
  shape.ple_embed_dim = static_cast<uint32_t>(meta[2]);
  shape.conv_kernel = static_cast<uint32_t>(meta[3]);
  shape.conv_dilation = static_cast<uint32_t>(meta[4]);
  shape.rms_eps = 1e-6f;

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
  const auto emb_shape = fx.Shape("embeddings");
  const uint32_t T = emb_shape.empty() ? 0 : emb_shape[0];
  if (T == 0 || ref.empty()) { std::printf("[ple] FAIL: fixture missing reference\n"); return 1; }

  const uint32_t H = shape.hidden;
  const uint32_t hcH = shape.hc_hidden();
  const uint32_t E = shape.ple_embed_dim;

  std::printf("[ple] shape: hidden=%u hc=%u emb=%u conv_k=%u dil=%u state_len=%u\n", H,
              shape.hc_count, E, shape.conv_kernel, shape.conv_dilation,
              shape.short_conv_state_len());

  int checks_pass = 0, checks_total = 0;
  auto check = [&](bool c, const char* what) {
    ++checks_total;
    if (c) ++checks_pass;
    std::printf("[ple] %s: %s\n", c ? "ok  " : "FAIL", what);
    return c;
  };
  bool ok = true;

  // ---------------------------------------------------------------- 1. prefill vs reference
  std::vector<float> pref(ref.size(), 0.0f);
  layer.ResetState();
  if (!layer.Forward(hin.data(), emb.data(), T, pref.data())) {
    std::printf("[ple] FAIL: forward returned false\n");
    return 1;
  }
  const Diff d_ref = Compare(pref, ref);
  double gate_max = 0.0;
  if (!ref_gate.empty() && layer.LastGate().size() == ref_gate.size()) {
    for (size_t i = 0; i < ref_gate.size(); ++i) {
      const double d = std::fabs(static_cast<double>(layer.LastGate()[i]) -
                                 static_cast<double>(ref_gate[i]));
      if (d > gate_max) gate_max = d;
    }
  }
  std::printf("\n[ple] T=%u prefill\n", T);
  std::printf("[ple]   vs reference : rel_L2 %.3e  cos %.9f  max|diff| %.3e  gate %.3e\n",
              d_ref.rel_l2, d_ref.cos, d_ref.max_abs, gate_max);
  ok &= check(d_ref.rel_l2 < 1e-4 && d_ref.cos > 0.99999 && gate_max < 1e-4,
              "prefill matches the reference");

  // ---------------------------------------------------------------- 2. one-token decode
  std::vector<float> stream(ref.size(), 0.0f);
  layer.ResetState();
  bool step_ok = true;
  for (uint32_t i = 0; i < T; ++i) {
    if (!layer.Forward(hin.data() + static_cast<size_t>(i) * hcH,
                       emb.data() + static_cast<size_t>(i) * E, 1,
                       stream.data() + static_cast<size_t>(i) * hcH)) {
      step_ok = false;
      break;
    }
  }
  const Diff d_stream = Compare(stream, pref);
  std::printf("[ple] T=1 decode loop\n");
  std::printf("[ple]   vs prefill   : rel_L2 %.3e  cos %.9f  max|diff| %.3e\n", d_stream.rel_l2,
              d_stream.cos, d_stream.max_abs);
  ok &= check(step_ok && d_stream.rel_l2 < 1e-6,
              "decode steps reproduce the prefill (conv state threaded)");

  // ---------------------------------------------------------------- 3. sentinel
  // If the conv history were ignored, check 2 would still pass on a stateless
  // implementation. Re-running without a reset must therefore change the result.
  std::vector<float> again(ref.size(), 0.0f);
  if (!layer.Forward(hin.data(), emb.data(), T, again.data())) {
    std::printf("[ple] FAIL: second forward returned false\n");
    layer.ResetState();
    return 1;
  }
  const Diff d_reuse = Compare(again, pref);
  std::printf("[ple] sentinel (no reset before second prefill)\n");
  std::printf("[ple]   vs first   : rel_L2 %.3e\n", d_reuse.rel_l2);
  ok &= check(d_reuse.rel_l2 > 1e-3, "conv state actually persists between calls");
  layer.ResetState();

  std::printf("\n[ple] %d/%d checks\n", checks_pass, checks_total);
  std::printf("[ple] %s\n", ok ? "PASS" : "FAIL");

  if (argc > 2) {
    const std::string js_path = narrow(argv[2]);
    std::ofstream js(js_path, std::ios::binary);
    if (js) {
      js << "{\n";
      js << "  \"T\": " << T << ",\n";
      js << "  \"elements\": " << ref.size() << ",\n";
      js << "  \"prefill_rel_l2\": " << std::scientific << d_ref.rel_l2 << ",\n";
      js << "  \"prefill_cosine\": " << d_ref.cos << ",\n";
      js << "  \"prefill_max_abs_diff\": " << d_ref.max_abs << ",\n";
      js << "  \"prefill_gate_max_abs_diff\": " << gate_max << ",\n";
      js << "  \"decode_vs_prefill_rel_l2\": " << d_stream.rel_l2 << ",\n";
      js << "  \"decode_vs_prefill_max_abs_diff\": " << d_stream.max_abs << ",\n";
      js << "  \"state_persist_rel_l2\": " << d_reuse.rel_l2 << ",\n";
      js << "  \"checks_pass\": " << checks_pass << ",\n";
      js << "  \"checks_total\": " << checks_total << ",\n";
      js << "  \"pass\": " << (ok ? "true" : "false") << "\n";
      js << "}\n";
      std::printf("[ple] wrote %s\n", js_path.c_str());
    }
  }
  return ok ? 0 : 1;
}
