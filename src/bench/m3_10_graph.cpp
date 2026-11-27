// Taylormade M3.10 - synthetic graph orchestration canary.
//
// Runs a complete model graph on the real kernels with no weights from the internet:
//   tokenize -> embed -> [GDN layer, QSA layer] -> final norm -> lm_head -> sample -> detokenize
//
// Architecture: specs/synthetic_tiny.model_spec.json (hidden 256, 2 layers, vocab 1024).
// Layer maths runs on the actual DX12 kernels; embedding is a table gather, the final
// RMSNorm is computed on the host, and lm_head runs through the Q8 GEMV. Weights are
// deterministic (seed 6700), so two runs must emit identical token ids (invariant I7).

#include "core/layer_runtime.h"
#include "core/sampler.h"
#include "core/tokenizer.h"

#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace tmade {
namespace {

double NowMs() {
  static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }();
  LARGE_INTEGER c;
  QueryPerformanceCounter(&c);
  return 1000.0 * static_cast<double>(c.QuadPart) / static_cast<double>(f.QuadPart);
}

LayerWeightsRaw MakeSyntheticLayerWeights(const ModelSpec& sp, uint32_t layer_idx, uint32_t seed) {
  LayerWeightsRaw out;
  std::mt19937 rng(seed + layer_idx * 101u);
  auto add = [&](const std::string& name, uint32_t r, uint32_t c, float scale, bool zero_init = false) {
    TensorData td;
    td.name = name;
    td.rows = r;
    td.cols = c;
    td.f32.resize(static_cast<size_t>(r) * c, 0.0f);
    if (!zero_init) {
      std::normal_distribution<float> dist(0.0f, scale);
      for (auto& v : td.f32) v = dist(rng);
    }
    out.tensors.emplace(name, std::move(td));
  };

  uint32_t H = sp.hidden_size;
  uint32_t hcH = sp.hc_hidden_size();
  for (const char* p : {"attn_hyper_connection", "mlp_hyper_connection"}) {
    add(std::string(p) + ".hc_norm.weight", 1, hcH, 0.05f);
    add(std::string(p) + ".input_mix_weight_down.weight", sp.hc_lowrank, hcH, 0.03f);
    add(std::string(p) + ".input_mix_weight_up.weight", hcH, sp.hc_lowrank, 0.03f);
    add(std::string(p) + ".block_inject_weight.weight", sp.hc_count, hcH, 0.03f);
  }

  if (sp.layer_types[layer_idx] == LayerType::LinearAttention) {
    uint32_t cdim = sp.linear_conv_dim();
    uint32_t vdim = sp.linear_val_dim();
    add("linear_attn.in_proj_qkv.weight", cdim, H, 0.04f);
    add("linear_attn.in_proj_z.weight", vdim, H, 0.04f);
    add("linear_attn.in_proj_b.weight", sp.linear_num_value_heads, H, 0.04f);
    add("linear_attn.in_proj_a.weight", sp.linear_num_value_heads, H, 0.04f);
    add("linear_attn.conv1d.weight", cdim, sp.linear_conv_kernel_dim, 0.08f);
    add("linear_attn.A_log", 1, sp.linear_num_value_heads, 0.3f);
    add("linear_attn.dt_bias", 1, sp.linear_num_value_heads, 0.2f);
    add("linear_attn.norm.weight", 1, sp.linear_value_head_dim, 0.1f);
    for (auto& v : out.tensors["linear_attn.norm.weight"].f32) v += 1.0f;
    add("linear_attn.out_proj.weight", H, vdim, 0.04f);
  } else {
    add("self_attn.q_proj.weight", sp.num_attention_heads * sp.head_dim * 2u, H, 0.04f);
    add("self_attn.k_proj.weight", sp.attn_kv_dim(), H, 0.04f);
    add("self_attn.v_proj.weight", sp.attn_kv_dim(), H, 0.04f);
    add("self_attn.o_proj.weight", H, sp.attn_q_dim(), 0.04f);
    add("self_attn.q_norm.weight", 1, sp.head_dim, 0.05f);
    add("self_attn.k_norm.weight", 1, sp.head_dim, 0.05f);
    add("self_attn.indexer.index_qk_proj.weight", sp.indexer_qk_out_dim(), H, 0.04f);
    add("self_attn.indexer.q_layernorm.weight", 1, sp.indexer_head_dim, 0.05f);
    add("self_attn.indexer.k_layernorm.weight", 1, sp.indexer_head_dim, 0.05f);
  }

  add("mlp.gate.weight", sp.num_experts, H, 0.06f);
  add("mlp.shared_expert.gate_proj.weight", sp.shared_expert_intermediate_size, H, 0.04f);
  add("mlp.shared_expert.up_proj.weight", sp.shared_expert_intermediate_size, H, 0.04f);
  add("mlp.shared_expert.down_proj.weight", H, sp.shared_expert_intermediate_size, 0.04f);
  add("mlp.shared_expert_gate.weight", 1, H, 0.04f);

  for (uint32_t e = 0; e < sp.num_experts; ++e) {
    add("mlp.experts.gate_up_proj." + std::to_string(e), 2u * sp.moe_intermediate_size, H, 0.04f);
    add("mlp.experts.down_proj." + std::to_string(e), H, sp.moe_intermediate_size, 0.04f);
  }
  return out;
}

}  // namespace
}  // namespace tmade

int wmain(int argc, wchar_t** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  using namespace tmade;

  std::string out_path = "reports/m3_10_graph.json";
  uint32_t n_gen = 8;
  if (argc > 1) {
    int n = WideCharToMultiByte(CP_UTF8, 0, argv[1], -1, nullptr, 0, nullptr, nullptr);
    out_path.assign(n > 1 ? n - 1 : 0, '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, argv[1], -1, out_path.data(), n, nullptr, nullptr);
  }
  if (argc > 2) n_gen = static_cast<uint32_t>(_wtoi(argv[2]));

  std::string err;
  Dx12Context dx;
  if (!dx.Init(4096ull * 1024 * 1024, err)) {
    fprintf(stderr, "Dx12Context::Init failed: %s\n", err.c_str());
    return 1;
  }
  CpuAvx2Worker cpu;

  ModelSpec sp;
  if (!LoadModelSpec("specs/synthetic_tiny.model_spec.json", sp, err)) {
    fprintf(stderr, "spec: %s\n", err.c_str());
    return 1;
  }
  Tokenizer tok;
  if (!tok.Load("tokenizer", err)) {
    fprintf(stderr, "tokenizer: %s\n", err.c_str());
    return 1;
  }

  const uint32_t H = sp.hidden_size;
  const uint32_t hcH = sp.hc_hidden_size();
  const uint32_t V = sp.vocab_size;

  // ---- global tensors: embed, final norm, lm_head -------------------------
  std::mt19937 grng(6700);
  std::normal_distribution<float> edist(0.0f, 0.05f);
  std::vector<float> embed(static_cast<size_t>(V) * H);
  for (auto& v : embed) v = edist(grng);
  std::vector<float> final_norm(H, 1.0f);
  std::vector<float> lmhead(static_cast<size_t>(V) * H);
  for (auto& v : lmhead) v = edist(grng);

  std::vector<QuantizedTensor> globals;
  globals.push_back(QuantizeMatrix("embed.weight", embed.data(), V, H, QuantType::Q8_G32));
  globals.push_back(QuantizeMatrix("final_norm.weight", final_norm.data(), 1, H, QuantType::F32));
  globals.push_back(QuantizeMatrix("lm_head.weight", lmhead.data(), V, H, QuantType::Q8_G32));

  fs::create_directories("test_data/verify");
  if (!WriteN22File("test_data/verify/m3_10_globals.n22", sp.spec_sha256, globals, err)) {
    fprintf(stderr, "global pack: %s\n", err.c_str());
    return 1;
  }
  PackedLayerPackage pkg_globals;
  if (!LoadN22File("test_data/verify/m3_10_globals.n22", pkg_globals.n22, err)) return 1;
  {
    uint64_t data_base = pkg_globals.n22.header.data_offset;
    uint64_t bytes = pkg_globals.n22.blob.size() - data_base;
    pkg_globals.vram_weights = dx.CreateBuffer(bytes, D3D12_HEAP_TYPE_DEFAULT,
                                              D3D12_RESOURCE_FLAG_NONE,
                                              D3D12_RESOURCE_STATE_COPY_DEST);
    if (!dx.UploadImmediate(pkg_globals.vram_weights, pkg_globals.n22.blob.data() + data_base, bytes))
      return 1;
    for (const auto& e : pkg_globals.n22.entries) {
      uint64_t rel = e.file_offset - data_base;
      GpuMatrixView gv{};
      gv.w_va = pkg_globals.vram_weights.va + rel;
      gv.s_va = pkg_globals.vram_weights.va + rel + e.scales_offset;
      gv.rows = e.rows;
      gv.cols = e.cols;
      gv.q = static_cast<QuantType>(e.quant_type);
      pkg_globals.gpu_views.emplace(e.name, gv);
    }
  }

  // ---- layers -------------------------------------------------------------
  std::vector<uint32_t> all_exps(sp.num_experts);
  for (uint32_t i = 0; i < sp.num_experts; ++i) all_exps[i] = i;

  std::vector<std::unique_ptr<PackedLayerPackage>> pkgs;
  std::vector<std::unique_ptr<TaylormadeLayerRunner>> runners;
  for (uint32_t li = 0; li < sp.num_hidden_layers; ++li) {
    auto raw = MakeSyntheticLayerWeights(sp, li, 6700);
    auto pkg = std::make_unique<PackedLayerPackage>();
    double rms = 0.0;
    std::string path = "test_data/verify/m3_10_l" + std::to_string(li) + ".n22";
    if (!BuildAndUploadLayer(dx, sp, sp.layer_types[li], raw, all_exps, sp.num_experts, path, *pkg,
                             rms, err, false)) {
      fprintf(stderr, "layer %u pack: %s\n", li, err.c_str());
      return 1;
    }
    auto run = std::make_unique<TaylormadeLayerRunner>();
    if (!run->Init(&dx, &cpu, sp, sp.layer_types[li], pkg.get(), all_exps, 64u)) return 1;
    run->SetExpertSubsetMode(true);
    run->SetExpertAvailableMask(all_exps);
    pkgs.push_back(std::move(pkg));
    runners.push_back(std::move(run));
  }

  // ---- lm_head dispatch ---------------------------------------------------
  auto emit_gemv_q8 = [&](const GpuMatrixView& mv, D3D12_GPU_VIRTUAL_ADDRESS x,
                          D3D12_GPU_VIRTUAL_ADDRESS y) {
    dx.list->SetPipelineState(dx.pso_gemv_q8.Get());
    uint32_t c[4] = {mv.rows, mv.cols, mv.cols / 32u, 0u};
    dx.list->SetComputeRoot32BitConstants(0, 4, c, 0);
    dx.list->SetComputeRootShaderResourceView(1, mv.w_va);
    dx.list->SetComputeRootShaderResourceView(2, mv.s_va);
    dx.list->SetComputeRootShaderResourceView(3, x);
    dx.list->SetComputeRootUnorderedAccessView(9, y);
    dx.list->Dispatch((mv.rows + 31u) / 32u, 1, 1);
  };
  GpuBuffer b_final = dx.CreateBuffer(H * 4ull, D3D12_HEAP_TYPE_DEFAULT,
                                      D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
  GpuBuffer b_logits = dx.CreateBuffer(V * 4ull, D3D12_HEAP_TYPE_DEFAULT,
                                       D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                       D3D12_RESOURCE_STATE_COMMON);

  auto embed_row = [&](uint32_t id) {
    std::vector<float> h(hcH, 0.0f);
    id = std::min(id, V - 1);
    for (uint32_t c = 0; c < sp.hc_count; ++c) {
      for (uint32_t d = 0; d < H; ++d) h[c * H + d] = embed[static_cast<size_t>(id) * H + d];
    }
    return h;
  };

  auto forward_step = [&](std::vector<float> hstate, uint32_t pos) {
    for (uint32_t li = 0; li < sp.num_hidden_layers; ++li) {
      TaylormadeLayerRunner* r = runners[li].get();
      r->UploadHyper(hstate);
      dx.BeginList(); r->EmitDenseAndRouter(pos); dx.SubmitAndWait();
      RoutingInfo ri = r->ReadRouting();
      r->BeginExpertPass(ri);
      dx.BeginList(); r->EmitExpertPass(); dx.SubmitAndWait(); r->WaitExperts();
      dx.BeginList(); r->EmitResidualCombine(true); dx.SubmitAndWait();
      hstate = r->ReadHyper();
    }
    // final norm (host) + lm_head (GPU)
    std::vector<float> h(H);
    for (uint32_t d = 0; d < H; ++d) h[d] = hstate[d];
    double sq = 0.0;
    for (float v : h) sq += static_cast<double>(v) * v;
    float inv = static_cast<float>(1.0 / std::sqrt(sq / H + sp.rms_norm_eps));
    for (uint32_t d = 0; d < H; ++d) h[d] = h[d] * inv * (1.0f + final_norm[d]);
    dx.UploadImmediate(b_final, h.data(), H * 4ull);

    const auto& mv = pkg_globals.gpu_views.at("lm_head.weight");
    dx.BeginList(); emit_gemv_q8(mv, b_final.va, b_logits.va); dx.SubmitAndWait();
    std::vector<float> logits(V);
    dx.ReadbackImmediate(b_logits, logits.data(), V * 4ull);
    return logits;
  };

  const std::string prompt = "Hello, world!";
  auto prompt_ids = tok.Encode(prompt);
  for (auto& id : prompt_ids) id = std::min(id, V - 1);

  auto generate = [&](std::vector<uint32_t>& run_ids, uint32_t tokens) {
    // Each sequence starts from clean KV / GDN state (invariant I7).
    for (auto& r : runners) r->ResetState();
    std::vector<float> hstate = embed_row(run_ids.back());
    uint32_t pos = static_cast<uint32_t>(run_ids.size()) - 1;
    Sampler sampler;
    sampler.Seed(6700);
    SamplerConfig cfg;
    cfg.temperature = 0.0f;  // argmax: fully deterministic
    for (uint32_t i = 0; i < tokens; ++i) {
      auto logits = forward_step(hstate, pos);
      uint32_t t = sampler.Pick(logits, cfg);
      run_ids.push_back(t);
      hstate = embed_row(t);
      ++pos;
    }
  };

  double t0 = NowMs();
  std::vector<uint32_t> ids_a = prompt_ids;
  generate(ids_a, n_gen);
  double ms = NowMs() - t0;

  std::vector<uint32_t> ids_b = prompt_ids;
  generate(ids_b, n_gen);
  bool deterministic = (ids_a == ids_b);

  std::vector<uint32_t> gen_a(ids_a.begin() + prompt_ids.size(), ids_a.end());
  std::string text = tok.Decode(gen_a);

  printf("[M3.10] synthetic graph: %u layers (GDN+QSA), hidden %u, vocab %u\n", sp.num_hidden_layers,
         H, V);
  printf("  prompt  : \"%s\" -> %zu ids\n", prompt.c_str(), prompt_ids.size());
  printf("  generated ids:");
  for (uint32_t id : gen_a) printf(" %u", id);
  printf("\n  text    : \"%s\"\n", text.c_str());
  printf("  %.1f ms for %u tokens | deterministic: %s\n", ms, n_gen,
         deterministic ? "BIT-IDENTICAL" : "MISMATCH");

  time_t now = time(nullptr);
  char ts[32]; tm lt{}; localtime_s(&lt, &now); strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%S", &lt);
  double vd = 0.0, vs = 0.0;
  dx.QueryVram(vd, vs);
  std::ofstream jf(out_path, std::ios::binary);
  jf << "{\n  \"tool\": \"Taylormade n22_graph_canary\",\n"
     << "  \"timestamp_local\": \"" << ts << "\",\n"
     << "  \"spec_sha256\": \"" << sp.spec_sha256 << "\",\n"
     << "  \"config\": {\"layers\": " << sp.num_hidden_layers << ", \"hidden\": " << H
     << ", \"vocab\": " << V << ", \"tokens\": " << n_gen << ", \"seed\": 6700"
     << ", \"architecture\": \"synthetic_tiny (GDN + QSA + MoE)\"},\n"
     << "  \"prompt\": \"" << prompt << "\",\n"
     << "  \"generated_ids\": [";
  for (size_t i = 0; i < gen_a.size(); ++i) jf << gen_a[i] << (i + 1 < gen_a.size() ? ", " : "");
  jf << "],\n  \"generated_text\": \"" << text << "\",\n"
     << "  \"ms\": " << ms << ",\n"
     << "  \"deterministic\": " << (deterministic ? "true" : "false") << ",\n"
     << "  \"vram_dedicated_mib\": " << vd << "\n}\n";

  return deterministic ? 0 : 4;
}
