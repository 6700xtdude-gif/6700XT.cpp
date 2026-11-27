// Taylormade M3.0 — Live Hardware Options Shootout (`seed = 6700`).
// Benchmarks:
//   A) Split-Plane Sync & Lookahead Options S1 / S2 / S3 on real Qwen3.8 Layer 0
//   B) ENDO `hyp.infinity_cache_draft` (32..320 MiB self-resident loop vs cold eviction) + M=4 MTP verify GEMM
// Streams progress lines live into http://127.0.0.1:6700/api/log when Troglodyte is running.

#include "core/cpu_avx2_worker.h"
#include "core/dx12_context.h"
#include "core/model_spec.h"
#include "pack/n22_pack.h"

#include <windows.h>
#include <winhttp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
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

void PostLiveLog(const std::string& line, const char* tone = "main") {
  HINTERNET hSess = WinHttpOpen(L"TaylormadeM3Probe/1.0", WINHTTP_ACCESS_TYPE_NO_PROXY,
                                WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
  if (!hSess) return;
  WinHttpSetTimeouts(hSess, 150, 150, 150, 150);
  HINTERNET hConn = WinHttpConnect(hSess, L"127.0.0.1", 6700, 0);
  if (hConn) {
    HINTERNET hReq = WinHttpOpenRequest(hConn, L"POST", L"/api/log", nullptr,
                                        WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, 0);
    if (hReq) {
      std::string esc;
      esc.reserve(line.size());
      for (char ch : line) {
        if (ch == '"' || ch == '\\') esc += '\\';
        if (ch == '\n' || ch == '\r') esc += ' ';
        else esc += ch;
      }
      std::string body = std::string("{\"line\":\"") + esc + "\",\"tone\":\"" + tone + "\"}";
      const wchar_t* hdr = L"Content-Type: application/json\r\n";
      if (WinHttpSendRequest(hReq, hdr, static_cast<DWORD>(wcslen(hdr)),
                             body.data(), static_cast<DWORD>(body.size()),
                             static_cast<DWORD>(body.size()), 0)) {
        WinHttpReceiveResponse(hReq, nullptr);
      }
      WinHttpCloseHandle(hReq);
    }
    WinHttpCloseHandle(hConn);
  }
  WinHttpCloseHandle(hSess);
}

struct TensorData {
  std::string name;
  uint32_t rows = 0;
  uint32_t cols = 0;
  std::vector<float> f32;
};

struct LayerWeightsRaw {
  std::unordered_map<std::string, TensorData> tensors;
  const TensorData& Get(const std::string& suffix) const {
    auto it = tensors.find(suffix);
    if (it == tensors.end()) {
      fprintf(stderr, "FATAL: Missing tensor suffix '%s'\n", suffix.c_str());
      std::exit(2);
    }
    return it->second;
  }
};

bool LoadTmfxFixture(const std::string& path, uint32_t layer_idx, LayerWeightsRaw& out, std::string& err) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) { err = "Cannot open fixture: " + path; return false; }
  char magic[4]{};
  ifs.read(magic, 4);
  if (std::memcmp(magic, "TMFX", 4) != 0) { err = "Bad TMFX magic in " + path; return false; }
  uint32_t count = 0;
  ifs.read(reinterpret_cast<char*>(&count), 4);
  std::string prefix = "model.language_model.layers." + std::to_string(layer_idx) + ".";
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t nlen = 0, ndim = 0, nbytes = 0;
    ifs.read(reinterpret_cast<char*>(&nlen), 4);
    std::string full_name(nlen, '\0');
    ifs.read(full_name.data(), nlen);
    ifs.read(reinterpret_cast<char*>(&ndim), 4);
    std::vector<uint32_t> shape(ndim);
    ifs.read(reinterpret_cast<char*>(shape.data()), ndim * 4);
    ifs.read(reinterpret_cast<char*>(&nbytes), 4);
    std::vector<uint16_t> bf16(nbytes / 2);
    ifs.read(reinterpret_cast<char*>(bf16.data()), nbytes);

    TensorData td;
    td.name = (full_name.rfind(prefix, 0) == 0) ? full_name.substr(prefix.size()) : full_name;
    if (ndim == 1) { td.rows = 1; td.cols = shape[0]; }
    else if (ndim == 2) { td.rows = shape[0]; td.cols = shape[1]; }
    else if (ndim == 3) { td.rows = shape[0]; td.cols = shape[1] * shape[2]; }
    td.f32.resize(bf16.size());
    for (size_t j = 0; j < bf16.size(); ++j) td.f32[j] = Bf16ToF32(bf16[j]);
    out.tensors.emplace(td.name, std::move(td));
  }
  return static_cast<bool>(ifs);
}

struct GpuMat {
  D3D12_GPU_VIRTUAL_ADDRESS w_va = 0;
  D3D12_GPU_VIRTUAL_ADDRESS s_va = 0;
  uint32_t rows = 0;
  uint32_t cols = 0;
  QuantType q = QuantType::Q8_G32;
};

struct CpuMat {
  const uint8_t* w = nullptr;
  const uint16_t* s = nullptr;
  uint32_t rows = 0;
  uint32_t cols = 0;
  QuantType q = QuantType::Q4_G32;
};

}  // namespace
}  // namespace tmade

int wmain(int argc, wchar_t** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  using namespace tmade;

  std::string out_path = "reports/m3_0_options_probe.json";
  if (argc > 1) {
    int n = WideCharToMultiByte(CP_UTF8, 0, argv[1], -1, nullptr, 0, nullptr, nullptr);
    out_path.assign(n > 1 ? n - 1 : 0, '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, argv[1], -1, out_path.data(), n, nullptr, nullptr);
  }

  std::string err;
  Dx12Context dx;
  if (!dx.Init(5800ull * 1024 * 1024, err)) {
    fprintf(stderr, "Dx12Context::Init failed: %s\n", err.c_str());
    return 1;
  }
  CpuAvx2Worker cpu;
  printf("[M3.0 / Init] DX12 locked (reserved %.1f MiB, ReBAR=%d) | CpuAvx2Worker threads=%u\n",
         dx.reserved_mib, dx.rebar_supported ? 1 : 0, cpu.ThreadCount());
  PostLiveLog("[Taylormade M3.0] Starting live hardware options shootout (seed=6700)...", "bright");

  // ============================================================================
  // Shootout A: S1 / S2 / S3 Split-Plane Sync & Lookahead on Real Qwen3.8 L0
  // ============================================================================
  ModelSpec q38_sp;
  if (!LoadModelSpec("specs/qwen38_flash_next.model_spec.json", q38_sp, err)) {
    fprintf(stderr, "LoadModelSpec failed: %s\n", err.c_str());
    return 1;
  }
  LayerWeightsRaw l0_raw;
  if (!LoadTmfxFixture("test_data/qwen38_m2/layer0_gdn.bin", 0, l0_raw, err)) {
    fprintf(stderr, "LoadTmfxFixture failed: %s\n", err.c_str());
    return 1;
  }
  std::vector<uint32_t> l0_exps;
  for (const auto& [k, _] : l0_raw.tensors) {
    const std::string pfx = "mlp.experts.gate_up_proj.";
    if (k.rfind(pfx, 0) == 0) l0_exps.push_back(static_cast<uint32_t>(std::stoul(k.substr(pfx.size()))));
  }
  std::sort(l0_exps.begin(), l0_exps.end());

  std::vector<QuantizedTensor> qts;
  auto pack_t = [&](const std::string& name, QuantType q) {
    const auto& td = l0_raw.Get(name);
    qts.push_back(QuantizeMatrix(name, td.f32.data(), td.rows, td.cols, q));
  };
  for (const char* p : {"attn_hyper_connection", "mlp_hyper_connection"}) {
    std::string spfx(p);
    pack_t(spfx + ".hc_norm.weight", q38_sp.quant_policy.norm_quant);
    pack_t(spfx + ".input_mix_weight_down.weight", q38_sp.quant_policy.dense_quant);
    pack_t(spfx + ".input_mix_weight_up.weight", q38_sp.quant_policy.dense_quant);
    pack_t(spfx + ".block_inject_weight.weight", q38_sp.quant_policy.router_gate_quant);
  }
  for (const char* nm : {"linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight",
                         "linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight",
                         "linear_attn.out_proj.weight",
                         "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight",
                         "mlp.shared_expert.down_proj.weight"}) {
    pack_t(nm, q38_sp.quant_policy.dense_quant);
  }
  for (const char* nm : {"linear_attn.conv1d.weight", "linear_attn.A_log", "linear_attn.dt_bias", "linear_attn.norm.weight"}) {
    pack_t(nm, q38_sp.quant_policy.norm_quant);
  }
  pack_t("mlp.gate.weight", q38_sp.quant_policy.router_gate_quant);
  pack_t("mlp.shared_expert_gate.weight", q38_sp.quant_policy.router_gate_quant);

  std::vector<uint32_t> hot_exps = {l0_exps[0], l0_exps[1], l0_exps[2]};
  std::vector<uint32_t> cpu_exps;
  for (size_t i = 0; i < 4; ++i) cpu_exps.push_back(l0_exps[3 + i]);
  for (size_t i = 0; i < 3; ++i) cpu_exps.push_back(l0_exps[l0_exps.size() - 3 + i]);

  for (uint32_t e : hot_exps) {
    pack_t("mlp.experts.gate_up_proj." + std::to_string(e), QuantType::Q4_G32);
    pack_t("mlp.experts.down_proj." + std::to_string(e), QuantType::Q4_G32);
  }
  for (size_t i = 0; i < cpu_exps.size(); ++i) {
    QuantType eq = (i < 4) ? QuantType::Q4_G32 : QuantType::Q3_G32;
    pack_t("mlp.experts.gate_up_proj." + std::to_string(cpu_exps[i]), eq);
    pack_t("mlp.experts.down_proj." + std::to_string(cpu_exps[i]), eq);
  }

  uint64_t total_wbytes = 0;
  std::vector<uint64_t> offsets(qts.size());
  for (size_t i = 0; i < qts.size(); ++i) {
    offsets[i] = total_wbytes;
    total_wbytes += qts[i].total_record_bytes;
  }
  std::vector<uint8_t> flat_w(total_wbytes);
  for (size_t i = 0; i < qts.size(); ++i) std::memcpy(flat_w.data() + offsets[i], qts[i].payload.data(), qts[i].payload.size());
  GpuBuffer vram_w = dx.CreateBuffer(total_wbytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
  dx.UploadImmediate(vram_w, flat_w.data(), total_wbytes);

  std::unordered_map<std::string, GpuMat> gmap;
  std::unordered_map<std::string, CpuMat> cmap;
  for (size_t i = 0; i < qts.size(); ++i) {
    const auto& qt = qts[i];
    gmap[qt.name] = {vram_w.va + offsets[i], vram_w.va + offsets[i] + qt.scales_offset, qt.rows, qt.cols, qt.quant_type};
    cmap[qt.name] = {flat_w.data() + offsets[i], reinterpret_cast<const uint16_t*>(flat_w.data() + offsets[i] + qt.scales_offset),
                     qt.rows, qt.cols, qt.quant_type};
  }

  auto mk = [&](uint64_t elems) {
    return dx.CreateBuffer(elems * 4ull, D3D12_HEAP_TYPE_DEFAULT,
                           D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
  };
  uint32_t H = q38_sp.hidden_size, hcH = q38_sp.hc_hidden_size();
  GpuBuffer b_hyper = mk(hcH), b_normed = mk(hcH), b_low = mk(q38_sp.hc_lowrank), b_up = mk(hcH);
  GpuBuffer b_mixed = mk(H), b_inj_raw = mk(q38_sp.hc_count), b_inj_w = mk(q38_sp.hc_count), b_sub_out = mk(H);
  GpuBuffer conv_state = mk((q38_sp.linear_conv_kernel_dim - 1u) * q38_sp.linear_conv_dim());
  GpuBuffer gdn_s = mk(q38_sp.linear_num_value_heads * q38_sp.linear_key_head_dim * q38_sp.linear_value_head_dim);
  GpuBuffer b_qkv = mk(q38_sp.linear_conv_dim()), b_z = mk(q38_sp.linear_val_dim());
  GpuBuffer b_b = mk(q38_sp.linear_num_value_heads), b_a = mk(q38_sp.linear_num_value_heads);
  GpuBuffer b_conv_out = mk(q38_sp.linear_conv_dim()), b_attn_out = mk(q38_sp.linear_val_dim());
  GpuBuffer b_rlogits = mk(q38_sp.num_experts), b_top_w = mk(10u);
  GpuBuffer b_sgate_u = mk(1u), b_sg = mk(q38_sp.shared_expert_intermediate_size), b_su = mk(q38_sp.shared_expert_intermediate_size);
  GpuBuffer b_s_act = mk(q38_sp.shared_expert_intermediate_size), b_sd = mk(H), b_moe_out = mk(H);
  GpuBuffer b_exp_gu = mk(2u * q38_sp.moe_intermediate_size), b_exp_act = mk(q38_sp.moe_intermediate_size);
  GpuBuffer b_exp_out = mk(10u * H);
  GpuBuffer b_cpu_rebar = dx.CreateBuffer(H * 4ull, static_cast<D3D12_HEAP_TYPE>(5),
                                          D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);

  std::vector<float> zero_s(gdn_s.size / 4, 0.0f), ones_x(H, 0.05f), w10(10, 0.1f);
  dx.UploadImmediate(gdn_s, zero_s.data(), zero_s.size() * 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  dx.UploadImmediate(b_mixed, ones_x.data(), ones_x.size() * 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  dx.UploadImmediate(b_top_w, w10.data(), w10.size() * 4, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

  std::vector<CpuExpertJob> cpu_jobs;
  for (uint32_t e : cpu_exps) {
    const auto& gu = cmap.at("mlp.experts.gate_up_proj." + std::to_string(e));
    const auto& dn = cmap.at("mlp.experts.down_proj." + std::to_string(e));
    cpu_jobs.push_back({gu.w, gu.s, gu.q, dn.w, dn.s, dn.q, 0.1f});
  }

  auto emit_gemv = [&](const std::string& nm, D3D12_GPU_VIRTUAL_ADDRESS x_va, D3D12_GPU_VIRTUAL_ADDRESS y_va) {
    const auto& mv = gmap.at(nm);
    ID3D12PipelineState* pso = (mv.q == QuantType::F32)    ? dx.pso_gemv_f32.Get()
                             : (mv.q == QuantType::Q8_G32) ? dx.pso_gemv_q8.Get()
                             : (mv.q == QuantType::Q4_G32) ? dx.pso_gemv_q4.Get()
                             : dx.pso_gemv_q3.Get();
    dx.list->SetPipelineState(pso);
    uint32_t c[4] = {mv.rows, mv.cols, mv.cols / 32u, 0u};
    dx.list->SetComputeRoot32BitConstants(0, 4, c, 0);
    dx.list->SetComputeRootShaderResourceView(1, mv.w_va);
    dx.list->SetComputeRootShaderResourceView(2, (mv.q == QuantType::F32) ? mv.w_va : mv.s_va);
    dx.list->SetComputeRootShaderResourceView(3, x_va);
    dx.list->SetComputeRootUnorderedAccessView(9, y_va);
    dx.list->Dispatch((mv.rows + 31u) / 32u, 1, 1);
  };
  auto emit_hc_pre = [&](const char* pfx) {
    std::string s(pfx);
    dx.list->SetPipelineState(dx.pso_norms.Get());
    uint32_t nc[8] = {H, q38_sp.hc_count, H, 0, 0, 0, 0, 0};
    std::memcpy(&nc[3], &q38_sp.rms_norm_eps, 4);
    dx.list->SetComputeRoot32BitConstants(0, 8, nc, 0);
    dx.list->SetComputeRootShaderResourceView(1, b_hyper.va);
    dx.list->SetComputeRootShaderResourceView(2, gmap.at(s + ".hc_norm.weight").w_va);
    dx.list->SetComputeRootUnorderedAccessView(9, b_normed.va);
    dx.list->Dispatch(q38_sp.hc_count, 1, 1);
    dx.UavBarrier(b_normed);
    emit_gemv(s + ".input_mix_weight_down.weight", b_normed.va, b_low.va);
    dx.UavBarrier(b_low);
    dx.list->SetPipelineState(dx.pso_hc.Get());
    uint32_t hcs[4] = {q38_sp.hc_lowrank, q38_sp.hc_count, 2u, 0u};
    dx.list->SetComputeRoot32BitConstants(0, 4, hcs, 0);
    dx.list->SetComputeRootShaderResourceView(1, b_low.va);
    dx.list->SetComputeRootUnorderedAccessView(9, b_low.va);
    dx.list->Dispatch((q38_sp.hc_lowrank + 255u) / 256u, 1, 1);
    dx.UavBarrier(b_low);
    emit_gemv(s + ".input_mix_weight_up.weight", b_low.va, b_up.va);
    emit_gemv(s + ".block_inject_weight.weight", b_normed.va, b_inj_raw.va);
    dx.UavBarrier(b_up); dx.UavBarrier(b_inj_raw);
    dx.list->SetPipelineState(dx.pso_hc.Get());
    uint32_t hcm[4] = {H, q38_sp.hc_count, 0u, 0u};
    dx.list->SetComputeRoot32BitConstants(0, 4, hcm, 0);
    dx.list->SetComputeRootShaderResourceView(1, b_normed.va);
    dx.list->SetComputeRootShaderResourceView(2, b_up.va);
    dx.list->SetComputeRootShaderResourceView(3, b_inj_raw.va);
    dx.list->SetComputeRootUnorderedAccessView(9, b_mixed.va);
    dx.list->SetComputeRootUnorderedAccessView(10, b_inj_w.va);
    dx.list->Dispatch((H + 255u) / 256u, 1, 1);
    dx.UavBarrier(b_mixed);
  };
  auto emit_hc_combine = [&](const GpuBuffer& sub) {
    dx.list->SetPipelineState(dx.pso_hc.Get());
    uint32_t hcc[4] = {H, q38_sp.hc_count, 1u, 0u};
    dx.list->SetComputeRoot32BitConstants(0, 4, hcc, 0);
    dx.list->SetComputeRootShaderResourceView(1, sub.va);
    dx.list->SetComputeRootShaderResourceView(2, b_inj_w.va);
    dx.list->SetComputeRootUnorderedAccessView(9, b_hyper.va);
    dx.list->Dispatch((hcH + 255u) / 256u, 1, 1);
    dx.UavBarrier(b_hyper);
  };
  auto emit_dense_and_router = [&]() {
    emit_hc_pre("attn_hyper_connection");
    emit_gemv("linear_attn.in_proj_qkv.weight", b_mixed.va, b_qkv.va);
    emit_gemv("linear_attn.in_proj_z.weight", b_mixed.va, b_z.va);
    emit_gemv("linear_attn.in_proj_b.weight", b_mixed.va, b_b.va);
    emit_gemv("linear_attn.in_proj_a.weight", b_mixed.va, b_a.va);
    dx.UavBarrier(b_qkv); dx.UavBarrier(b_z); dx.UavBarrier(b_b); dx.UavBarrier(b_a);
    dx.list->SetPipelineState(dx.pso_gdn.Get());
    uint32_t gc0[8] = {0u, q38_sp.linear_conv_dim(), q38_sp.linear_conv_kernel_dim, q38_sp.linear_num_key_heads,
                       q38_sp.linear_num_value_heads, q38_sp.linear_key_head_dim, q38_sp.linear_value_head_dim, 0u};
    std::memcpy(&gc0[7], &q38_sp.rms_norm_eps, 4);
    dx.list->SetComputeRoot32BitConstants(0, 8, gc0, 0);
    dx.list->SetComputeRootShaderResourceView(1, b_qkv.va);
    dx.list->SetComputeRootShaderResourceView(2, gmap.at("linear_attn.conv1d.weight").w_va);
    dx.list->SetComputeRootUnorderedAccessView(9, conv_state.va);
    dx.list->SetComputeRootUnorderedAccessView(10, b_conv_out.va);
    dx.list->Dispatch((q38_sp.linear_conv_dim() + 127u) / 128u, 1, 1);
    dx.UavBarrier(b_conv_out);
    gc0[0] = 1u;
    dx.list->SetComputeRoot32BitConstants(0, 8, gc0, 0);
    dx.list->SetComputeRootShaderResourceView(1, b_conv_out.va);
    dx.list->SetComputeRootShaderResourceView(2, b_b.va);
    dx.list->SetComputeRootShaderResourceView(3, b_a.va);
    dx.list->SetComputeRootShaderResourceView(4, gmap.at("linear_attn.A_log").w_va);
    dx.list->SetComputeRootShaderResourceView(5, gmap.at("linear_attn.dt_bias").w_va);
    dx.list->SetComputeRootUnorderedAccessView(9, gdn_s.va);
    dx.list->SetComputeRootUnorderedAccessView(10, b_attn_out.va);
    dx.list->Dispatch(q38_sp.linear_num_value_heads, 1, 1);
    dx.UavBarrier(b_attn_out);
    dx.list->SetPipelineState(dx.pso_norms.Get());
    uint32_t nc[8] = {q38_sp.linear_value_head_dim, q38_sp.linear_num_value_heads, 0u, 0u, 1u, 0u, 0u, 0u};
    std::memcpy(&nc[3], &q38_sp.rms_norm_eps, 4);
    dx.list->SetComputeRoot32BitConstants(0, 8, nc, 0);
    dx.list->SetComputeRootShaderResourceView(1, b_attn_out.va);
    dx.list->SetComputeRootShaderResourceView(2, gmap.at("linear_attn.norm.weight").w_va);
    dx.list->SetComputeRootShaderResourceView(3, b_z.va);
    dx.list->SetComputeRootUnorderedAccessView(9, b_attn_out.va);
    dx.list->Dispatch(q38_sp.linear_num_value_heads, 1, 1);
    dx.UavBarrier(b_attn_out);
    emit_gemv("linear_attn.out_proj.weight", b_attn_out.va, b_sub_out.va);
    dx.UavBarrier(b_sub_out);
    emit_hc_combine(b_sub_out);
    emit_hc_pre("mlp_hyper_connection");
    emit_gemv("mlp.gate.weight", b_mixed.va, b_rlogits.va);
  };
  auto emit_shared_and_hot = [&]() {
    emit_gemv("mlp.shared_expert.gate_proj.weight", b_mixed.va, b_sg.va);
    emit_gemv("mlp.shared_expert.up_proj.weight", b_mixed.va, b_su.va);
    emit_gemv("mlp.shared_expert_gate.weight", b_mixed.va, b_sgate_u.va);
    dx.UavBarrier(b_sg); dx.UavBarrier(b_su);
    dx.list->SetPipelineState(dx.pso_swiglu.Get());
    uint32_t sc[2] = {q38_sp.shared_expert_intermediate_size, 1u};
    dx.list->SetComputeRoot32BitConstants(0, 2, sc, 0);
    dx.list->SetComputeRootShaderResourceView(1, b_sg.va);
    dx.list->SetComputeRootShaderResourceView(2, b_su.va);
    dx.list->SetComputeRootUnorderedAccessView(9, b_s_act.va);
    dx.list->Dispatch((q38_sp.shared_expert_intermediate_size + 255u) / 256u, 1, 1);
    dx.UavBarrier(b_s_act);
    emit_gemv("mlp.shared_expert.down_proj.weight", b_s_act.va, b_sd.va);
    for (size_t k = 0; k < hot_exps.size(); ++k) {
      std::string es = std::to_string(hot_exps[k]);
      emit_gemv("mlp.experts.gate_up_proj." + es, b_mixed.va, b_exp_gu.va);
      dx.UavBarrier(b_exp_gu);
      dx.list->SetPipelineState(dx.pso_swiglu.Get());
      uint32_t ec[2] = {q38_sp.moe_intermediate_size, 0u};
      dx.list->SetComputeRoot32BitConstants(0, 2, ec, 0);
      dx.list->SetComputeRootShaderResourceView(1, b_exp_gu.va);
      dx.list->SetComputeRootUnorderedAccessView(9, b_exp_act.va);
      dx.list->Dispatch((q38_sp.moe_intermediate_size + 255u) / 256u, 1, 1);
      dx.UavBarrier(b_exp_act);
      emit_gemv("mlp.experts.down_proj." + es, b_exp_act.va, b_exp_out.va + k * H * 4ull);
    }
  };
  auto emit_combine = [&]() {
    dx.list->SetPipelineState(dx.pso_moe.Get());
    uint32_t mc[8] = {1u, q38_sp.num_experts, q38_sp.num_experts_per_tok, 1u, H, 3u, 1u, 0u};
    dx.list->SetComputeRoot32BitConstants(0, 8, mc, 0);
    dx.list->SetComputeRootShaderResourceView(1, b_sd.va);
    dx.list->SetComputeRootShaderResourceView(2, b_sgate_u.va);
    dx.list->SetComputeRootShaderResourceView(3, b_exp_out.va);
    dx.list->SetComputeRootShaderResourceView(4, b_cpu_rebar.va);
    dx.list->SetComputeRootShaderResourceView(5, b_top_w.va);
    dx.list->SetComputeRootUnorderedAccessView(10, b_moe_out.va);
    dx.list->Dispatch((H + 255u) / 256u, 1, 1);
    dx.UavBarrier(b_moe_out);
    emit_hc_combine(b_moe_out);
  };

  constexpr int kWarm = 10, kReps = 100;
  auto median = [](std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  auto tok48 = [](double ms) { return 1000.0 / (48.0 * ms); };

  // GPU alone (Dense + Shared + 3 Hot + Combine in 1 cmdlist with SpinPoll)
  double gpu_alone_ms = 0.0;
  {
    std::vector<double> ts;
    for (int i = 0; i < kWarm + kReps; ++i) {
      double t0 = NowMs();
      dx.BeginList();
      emit_dense_and_router();
      dx.UavBarrier(b_rlogits);
      emit_shared_and_hot();
      dx.UavBarrier(b_sd);
      emit_combine();
      dx.SubmitAsync();
      dx.WaitIdleSpin();
      if (i >= kWarm) ts.push_back(NowMs() - t0);
    }
    gpu_alone_ms = median(ts);
  }

  // S1: 3 submits/layer, WaitForSingleObject event wait
  double s1_ms = 0.0;
  {
    std::vector<double> ts;
    for (int i = 0; i < kWarm + kReps; ++i) {
      double t0 = NowMs();
      dx.BeginList(); emit_dense_and_router(); dx.SubmitAndWait();
      cpu.StartBatch(ones_x.data(), H, q38_sp.moe_intermediate_size, cpu_jobs.data(),
                     static_cast<uint32_t>(cpu_jobs.size()), static_cast<float*>(b_cpu_rebar.mapped));
      dx.BeginList(); emit_shared_and_hot(); dx.SubmitAsync();
      cpu.WaitBatch(); dx.WaitIdle();
      dx.BeginList(); emit_combine(); dx.SubmitAndWait();
      if (i >= kWarm) ts.push_back(NowMs() - t0);
    }
    s1_ms = median(ts);
  }

  // S2: 2 submits/layer (fused prev combine + WaitIdleSpin)
  double s2_ms = 0.0;
  {
    std::vector<double> ts;
    for (int i = 0; i < kWarm + kReps; ++i) {
      double t0 = NowMs();
      dx.BeginList(); emit_combine(); emit_dense_and_router(); dx.SubmitAsync(); dx.WaitIdleSpin();
      cpu.StartBatch(ones_x.data(), H, q38_sp.moe_intermediate_size, cpu_jobs.data(),
                     static_cast<uint32_t>(cpu_jobs.size()), static_cast<float*>(b_cpu_rebar.mapped));
      dx.BeginList(); emit_shared_and_hot(); dx.SubmitAsync();
      cpu.WaitBatch(); dx.WaitIdleSpin();
      if (i >= kWarm) ts.push_back(NowMs() - t0);
    }
    s2_ms = median(ts);
  }

  // S3: 1 submit/layer (1-layer router lookahead -> full overlap in 1 GPU list + WaitIdleSpin)
  double s3_ms = 0.0;
  {
    std::vector<double> ts;
    for (int i = 0; i < kWarm + kReps; ++i) {
      double t0 = NowMs();
      cpu.StartBatch(ones_x.data(), H, q38_sp.moe_intermediate_size, cpu_jobs.data(),
                     static_cast<uint32_t>(cpu_jobs.size()), static_cast<float*>(b_cpu_rebar.mapped));
      dx.BeginList();
      emit_combine();
      emit_dense_and_router();
      dx.UavBarrier(b_rlogits);
      emit_shared_and_hot();
      dx.SubmitAsync();
      cpu.WaitBatch();
      dx.WaitIdleSpin();
      if (i >= kWarm) ts.push_back(NowMs() - t0);
    }
    s3_ms = median(ts);
  }

  printf("\n[Shootout A — Qwen3.8 Layer 0 Split-Plane Options (100 reps, 3 GPU Q4 + 4 CPU Q4 + 3 CPU Q3)]\n");
  printf("  GPU Alone (Dense+Shared+3Hot) : %6.3f ms/layer => %5.1f tok/s ceiling\n", gpu_alone_ms, tok48(gpu_alone_ms));
  printf("  S1 (3-submit Event-Wait)      : %6.3f ms/layer => %5.1f tok/s (48L)\n", s1_ms, tok48(s1_ms));
  printf("  S2 (2-submit SpinPoll+Fuse)   : %6.3f ms/layer => %5.1f tok/s (48L)\n", s2_ms, tok48(s2_ms));
  printf("  S3 (1-submit Lookahead+Spin)  : %6.3f ms/layer => %5.1f tok/s (48L)\n", s3_ms, tok48(s3_ms));
  {
    char msg[256];
    snprintf(msg, sizeof msg,
             "[Shootout A] S1=%.2fms(%.1ft/s) | S2=%.2fms(%.1ft/s) | S3 Lookahead=%.2fms(%.1f tok/s)",
             s1_ms, tok48(s1_ms), s2_ms, tok48(s2_ms), s3_ms, tok48(s3_ms));
    PostLiveLog(msg, "main");
  }

  // ============================================================================
  // Shootout B: pso_gemm_q4_m4 Exactness + ENDO hyp.infinity_cache_draft Sweep
  // ============================================================================
  constexpr uint32_t kSweepK = 4096u;
  constexpr uint32_t kFlushRows = 116736u;  // 116736 * 2304 B = 268.9 MB > 2.8x MALL
  constexpr uint32_t kMaxSweepRows = 145664u;  // ~320 MiB

  // Exactness check for pso_gemm_q4_m4 on [512, 4096] at seed=6700
  double m4_max_abs_err = 0.0;
  {
    constexpr uint32_t cN = 512u, cK = 4096u;
    std::mt19937 rng(6700);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    std::vector<float> wf(static_cast<size_t>(cN) * cK);
    for (auto& v : wf) v = dist(rng);
    QuantizedTensor qt = QuantizeMatrix("m4_test", wf.data(), cN, cK, QuantType::Q4_G32);
    std::vector<float> dq = DequantizeMatrix(qt);
    std::vector<float> xf(4ull * cK);
    for (auto& v : xf) v = dist(rng);

    GpuBuffer gw = dx.CreateBuffer(qt.total_record_bytes, D3D12_HEAP_TYPE_DEFAULT,
                                   D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    dx.UploadImmediate(gw, qt.payload.data(), qt.total_record_bytes);
    GpuBuffer gx = dx.CreateBuffer(xf.size() * 4ull, D3D12_HEAP_TYPE_DEFAULT,
                                   D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    dx.UploadImmediate(gx, xf.data(), xf.size() * 4ull);
    GpuBuffer gy = mk(4ull * cN);

    dx.BeginList();
    dx.list->SetPipelineState(dx.pso_gemm_q4_m4.Get());
    uint32_t c[4] = {cN, cK, cK / 32u, 4u};
    dx.list->SetComputeRoot32BitConstants(0, 4, c, 0);
    dx.list->SetComputeRootShaderResourceView(1, gw.va);
    dx.list->SetComputeRootShaderResourceView(2, gw.va + qt.scales_offset);
    dx.list->SetComputeRootShaderResourceView(3, gx.va);
    dx.list->SetComputeRootUnorderedAccessView(9, gy.va);
    dx.list->Dispatch((cN + 15u) / 16u, 1, 1);
    dx.SubmitAsync(); dx.WaitIdleSpin();

    std::vector<float> got(4ull * cN);
    dx.ReadbackImmediate(gy, got.data(), got.size() * 4ull);
    for (uint32_t m = 0; m < 4u; ++m) {
      for (uint32_t r = 0; r < cN; ++r) {
        double acc = 0.0;
        for (uint32_t k = 0; k < cK; ++k) acc += static_cast<double>(dq[r * cK + k]) * xf[m * cK + k];
        m4_max_abs_err = std::max(m4_max_abs_err, std::abs(static_cast<double>(got[m * cN + r]) - acc));
      }
    }
  }
  bool m4_exact_pass = m4_max_abs_err < 1e-4;
  printf("\n[Shootout B — M=4 GEMM Exactness & 96 MB Infinity Cache Draft/MTP Sweep]\n");
  printf("  pso_gemm_q4_m4 exactness (seed=6700): max_abs_err=%.2e [%s]\n",
         m4_max_abs_err, m4_exact_pass ? "PASS" : "FAIL");
  if (!m4_exact_pass) {
    PostLiveLog("[M3.0] ERROR: pso_gemm_q4_m4 exactness check failed", "amber");
    return 3;
  }

  // Allocate one large Q4_G32 matrix pool (~320 MiB) + 256 MiB MALL flush pool
  uint32_t G = kSweepK / 32u;
  uint64_t row_wb = G * 16ull;
  uint64_t row_sb = G * 2ull;
  GpuBuffer sw_w = dx.CreateBuffer(static_cast<uint64_t>(kMaxSweepRows) * row_wb, D3D12_HEAP_TYPE_DEFAULT,
                                   D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
  GpuBuffer sw_s = dx.CreateBuffer(static_cast<uint64_t>(kMaxSweepRows) * row_sb, D3D12_HEAP_TYPE_DEFAULT,
                                   D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
  GpuBuffer fl_w = dx.CreateBuffer(static_cast<uint64_t>(kFlushRows) * row_wb, D3D12_HEAP_TYPE_DEFAULT,
                                   D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
  GpuBuffer fl_s = dx.CreateBuffer(static_cast<uint64_t>(kFlushRows) * row_sb, D3D12_HEAP_TYPE_DEFAULT,
                                   D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
  GpuBuffer sw_x = mk(4ull * kSweepK);
  GpuBuffer sw_y = mk(4ull * kMaxSweepRows);
  {
    std::vector<uint8_t> init_w(sw_w.size, 0x55u);  // finite non-zero nibbles
    std::vector<uint16_t> init_s(kMaxSweepRows * G, 0x3400u);  // finite 0.25 FP16 scales
    dx.UploadImmediate(fl_w, init_w.data(), fl_w.size);
    dx.UploadImmediate(sw_w, init_w.data(), sw_w.size);
    dx.UploadImmediate(sw_s, init_s.data(), sw_s.size);
    dx.UploadImmediate(fl_s, init_s.data(), fl_s.size);
    std::vector<float> xi(4ull * kSweepK, 0.01f);
    dx.UploadImmediate(sw_x, xi.data(), xi.size() * 4ull, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  }

  auto dispatch_flush = [&]() {
    dx.list->SetPipelineState(dx.pso_gemv_q4.Get());
    uint32_t c[4] = {kFlushRows, kSweepK, G, 0u};
    dx.list->SetComputeRoot32BitConstants(0, 4, c, 0);
    dx.list->SetComputeRootShaderResourceView(1, fl_w.va);
    dx.list->SetComputeRootShaderResourceView(2, fl_s.va);
    dx.list->SetComputeRootShaderResourceView(3, sw_x.va);
    dx.list->SetComputeRootUnorderedAccessView(9, sw_y.va);
    dx.list->Dispatch((kFlushRows + 31u) / 32u, 1, 1);
    dx.UavBarrier(sw_y);
  };

  struct MallPoint {
    uint32_t target_mib;
    double exact_mib;
    double b1_warm_ms;
    double b1_warm_gb_s;
    double b2_cold_ms;
    double b2_cold_gb_s;
    double b3_m4_ms;
    double b3_eff_tok_speedup;
  };
  std::vector<MallPoint> mall_pts;
  const uint32_t mib_list[] = {32u, 64u, 88u, 112u, 160u, 320u};

  for (uint32_t tmib : mib_list) {
    uint32_t nrows = (((tmib * 1024u * 1024u) / (G * 18u)) + 255u) & ~255u;
    nrows = std::min(nrows, kMaxSweepRows);
    uint64_t bytes = static_cast<uint64_t>(nrows) * G * 18ull;
    double exact_mib = static_cast<double>(bytes) / (1024.0 * 1024.0);
    uint32_t rows_per_layer = nrows / 8u;

    auto emit_chain_m1 = [&]() {
      dx.list->SetPipelineState(dx.pso_gemv_q4.Get());
      for (uint32_t l = 0; l < 8u; ++l) {
        uint32_t c[4] = {rows_per_layer, kSweepK, G, 0u};
        dx.list->SetComputeRoot32BitConstants(0, 4, c, 0);
        dx.list->SetComputeRootShaderResourceView(1, sw_w.va + l * rows_per_layer * row_wb);
        dx.list->SetComputeRootShaderResourceView(2, sw_s.va + l * rows_per_layer * row_sb);
        dx.list->SetComputeRootShaderResourceView(3, sw_x.va);
        dx.list->SetComputeRootUnorderedAccessView(9, sw_y.va);
        dx.list->Dispatch((rows_per_layer + 31u) / 32u, 1, 1);
        dx.UavBarrier(sw_y);
      }
    };
    auto emit_chain_m4 = [&]() {
      dx.list->SetPipelineState(dx.pso_gemm_q4_m4.Get());
      for (uint32_t l = 0; l < 8u; ++l) {
        uint32_t c[4] = {rows_per_layer, kSweepK, G, 4u};
        dx.list->SetComputeRoot32BitConstants(0, 4, c, 0);
        dx.list->SetComputeRootShaderResourceView(1, sw_w.va + l * rows_per_layer * row_wb);
        dx.list->SetComputeRootShaderResourceView(2, sw_s.va + l * rows_per_layer * row_sb);
        dx.list->SetComputeRootShaderResourceView(3, sw_x.va);
        dx.list->SetComputeRootUnorderedAccessView(9, sw_y.va);
        dx.list->Dispatch((rows_per_layer + 15u) / 16u, 1, 1);
        dx.UavBarrier(sw_y);
      }
    };

    // B1: Warm 4-pass consecutive (tests hyp.infinity_cache_draft without external eviction)
    std::vector<double> t_b1, t_b2, t_b3;
    for (int rep = 0; rep < 25; ++rep) {
      dx.BeginList(); emit_chain_m1(); dx.SubmitAsync(); dx.WaitIdleSpin();  // warm up self
      double t0 = NowMs();
      dx.BeginList();
      for (int p = 0; p < 4; ++p) emit_chain_m1();
      dx.SubmitAsync(); dx.WaitIdleSpin();
      double dt = (NowMs() - t0) / 4.0;
      if (rep >= 5) t_b1.push_back(dt);
    }

    // B2: Cold M=1 (after 256 MiB MALL flush)
    for (int rep = 0; rep < 25; ++rep) {
      dx.BeginList(); dispatch_flush(); dx.SubmitAsync(); dx.WaitIdleSpin();
      double t0 = NowMs();
      dx.BeginList(); emit_chain_m1(); dx.SubmitAsync(); dx.WaitIdleSpin();
      double dt = NowMs() - t0;
      if (rep >= 5) t_b2.push_back(dt);
    }

    // B3: M=4 Multi-Token Verify (after 256 MiB MALL flush)
    for (int rep = 0; rep < 25; ++rep) {
      dx.BeginList(); dispatch_flush(); dx.SubmitAsync(); dx.WaitIdleSpin();
      double t0 = NowMs();
      dx.BeginList(); emit_chain_m4(); dx.SubmitAsync(); dx.WaitIdleSpin();
      double dt = NowMs() - t0;
      if (rep >= 5) t_b3.push_back(dt);
    }

    double b1_ms = median(t_b1), b2_ms = median(t_b2), b3_ms = median(t_b3);
    double b1_gbs = static_cast<double>(bytes) / (b1_ms * 1e6);
    double b2_gbs = static_cast<double>(bytes) / (b2_ms * 1e6);
    double eff_x = b2_ms / (b3_ms / 4.0);
    mall_pts.push_back({tmib, exact_mib, b1_ms, b1_gbs, b2_ms, b2_gbs, b3_ms, eff_x});
    printf("  %3u MiB (%6.2f MiB): WarmLoop=%.3fms (%5.1f GB/s) | ColdM1=%.3fms (%5.1f GB/s) | M4_Verify=%.3fms (%.2fx tok/s)\n",
           tmib, exact_mib, b1_ms, b1_gbs, b2_ms, b2_gbs, b3_ms, eff_x);

    char msg[256];
    snprintf(msg, sizeof msg,
             "[MALL %uMiB] Warm=%.1f GB/s | Cold=%.1f GB/s | M=4 MTP=%.2fx tokens/read",
             tmib, b1_gbs, b2_gbs, eff_x);
    PostLiveLog(msg, (tmib <= 88u) ? "bright" : "dim");
  }

  // JSON report
  fs::create_directories(fs::path(out_path).parent_path());
  time_t now = time(nullptr);
  char ts[32]; tm lt{}; localtime_s(&lt, &now); strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%S", &lt);
  std::ofstream jf(out_path, std::ios::binary);
  jf << "{\n"
     << "  \"tool\": \"Taylormade n22_m3_opt_probe\",\n"
     << "  \"timestamp_local\": \"" << ts << "\",\n"
     << "  \"shootout_a_sync_and_lookahead\": {\n"
     << "    \"gpu_alone_ms\": " << gpu_alone_ms << ",\n"
     << "    \"gpu_alone_48l_tok_s\": " << tok48(gpu_alone_ms) << ",\n"
     << "    \"s1_event_3sub_ms\": " << s1_ms << ",\n"
     << "    \"s1_48l_tok_s\": " << tok48(s1_ms) << ",\n"
     << "    \"s2_spin_2sub_ms\": " << s2_ms << ",\n"
     << "    \"s2_48l_tok_s\": " << tok48(s2_ms) << ",\n"
     << "    \"s3_lookahead_1sub_ms\": " << s3_ms << ",\n"
     << "    \"s3_48l_tok_s\": " << tok48(s3_ms) << "\n"
     << "  },\n"
     << "  \"m4_q4_gemm_exact_pass\": " << (m4_exact_pass ? "true" : "false") << ",\n"
     << "  \"m4_q4_gemm_max_abs_err\": " << m4_max_abs_err << ",\n"
     << "  \"shootout_b_mall_and_m4_sweep\": [\n";
  for (size_t i = 0; i < mall_pts.size(); ++i) {
    const auto& p = mall_pts[i];
    jf << "    {\"target_mib\": " << p.target_mib << ", \"exact_mib\": " << p.exact_mib
       << ", \"b1_warm_ms\": " << p.b1_warm_ms << ", \"b1_warm_gb_s\": " << p.b1_warm_gb_s
       << ", \"b2_cold_ms\": " << p.b2_cold_ms << ", \"b2_cold_gb_s\": " << p.b2_cold_gb_s
       << ", \"b3_m4_ms\": " << p.b3_m4_ms << ", \"b3_eff_tok_speedup\": " << p.b3_eff_tok_speedup
       << "}" << (i + 1 < mall_pts.size() ? "," : "") << "\n";
  }
  jf << "  ]\n}\n";
  PostLiveLog("[Taylormade M3.0] Options shootout finished -> reports/m3_0_options_probe.json", "bright");
  return 0;
}
