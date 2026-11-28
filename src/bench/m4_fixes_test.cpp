// Taylormade — pre-build M4 fixes verification suite.
//
// Tests:
//   1. SafetensorsFile::ConvertToF32 refuses I64; ReadI64 preserves exact 64-bit ints.
//   2. layer1_full.n22 (when present): kN22FlagComplete, I64 PLE metadata bit-exact
//      against shards 5 & 37, and F32 PLE norm roles.
//   3. N22StreamWriter::Abort() and destructor leave unreadable/invalid .n22 files.
//   4. LoadN22File & N22FileReader enforce kN22FlagComplete when require_complete=true.
//   5. PleStoreReader persistent handle passes repeated Gather() calls.
//   6. GraphModel::InitFromStore loads real-layout globals + layers + PLE store and
//      emits bit-identical logits (I7); LoadPackedLayerFromN22 on real Layer 0 & 1
//      stays within Tier 1A+1B VRAM budget.

#include "core/dx12_context.h"
#include "core/layer_runtime.h"
#include "core/model_spec.h"
#include "core/qsa_limits.h"
#include "io/safetensors.h"
#include "pack/n22_pack.h"
#include "pack/n22_stream.h"
#include "pack/ple_store.h"
#include "serve/graph_model.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace tmade;

namespace {

int g_pass = 0;
int g_total = 0;

bool Check(bool cond, const char* what) {
  ++g_total;
  if (cond) ++g_pass;
  std::printf("[m4fix] %s: %s\n", cond ? "ok  " : "FAIL", what);
  return cond;
}

}  // namespace

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  const std::string work = "test_data/verify/m4_fixes";
  fs::create_directories(work);

  bool all_ok = true;
  std::string err;

  // ---------------------------------------------------------------- 1. I64 guard & exact read
  const std::string shard5 = "D:/taylormade_m4/raw/model-00005-of-00131.safetensors";
  const std::string shard37 = "D:/taylormade_m4/raw/model-00037-of-00131.safetensors";
  if (fs::exists(shard5)) {
    SafetensorsFile st5;
    all_ok &= Check(st5.Open(shard5, err), "open real shard 5");
    std::vector<float> bad_f32;
    std::string ferr;
    const std::string mult_name = "model.language_model.layers.1.ple.ple_embedding.layer_multipliers";
    all_ok &= Check(!st5.ReadF32(mult_name, bad_f32, ferr),
                    "ReadF32 rejects I64 layer_multipliers");
    std::vector<int64_t> mults;
    all_ok &= Check(st5.ReadI64(mult_name, mults, err) && mults.size() == 3 &&
                        mults[0] == 23703573157769LL && mults[1] == 20109073645365LL &&
                        mults[2] == 8052911324071LL,
                    "ReadI64 reads exact 64-bit layer_multipliers from shard 5");
  } else {
    std::printf("[m4fix] SKIP shard 5 check (not on disk)\n");
  }

  // ---------------------------------------------------------------- 2. layer1_full.n22 audit
  const std::string l1_path = "D:/taylormade_m4/store/layer1_full.n22";
  if (fs::exists(l1_path)) {
    N22FileReader r1;
    all_ok &= Check(r1.Open(l1_path, err, true), "layer1_full.n22 opens with require_complete=true");

    const char* f32_norms[] = {"ple.norm_conv.weight", "ple.norm_key.weight",
                               "ple.norm_query.weight"};
    for (const char* nm : f32_norms) {
      const N22RecordEntry* e = r1.Find(nm);
      all_ok &= Check(e != nullptr && static_cast<QuantType>(e->quant_type) == QuantType::F32, nm);
    }

    const N22RecordEntry* em = r1.Find("ple.ple_embedding.layer_multipliers");
    const N22RecordEntry* eo = r1.Find("ple.ple_embedding.ngram_heads_offsets");
    const N22RecordEntry* ev = r1.Find("ple.ple_embedding.ngram_heads_vocab_sizes");
    all_ok &= Check(em && static_cast<QuantType>(em->quant_type) == QuantType::I64,
                    "layer_multipliers packed as I64");
    all_ok &= Check(eo && static_cast<QuantType>(eo->quant_type) == QuantType::I64,
                    "ngram_heads_offsets packed as I64");
    all_ok &= Check(ev && static_cast<QuantType>(ev->quant_type) == QuantType::I64,
                    "ngram_heads_vocab_sizes packed as I64");

    if (fs::exists(shard5) && fs::exists(shard37) && em && eo && ev) {
      SafetensorsFile st5, st37;
      st5.Open(shard5, err);
      st37.Open(shard37, err);
      std::vector<int64_t> src_m, src_o, src_v;
      st5.ReadI64("model.language_model.layers.1.ple.ple_embedding.layer_multipliers", src_m, err);
      st37.ReadI64("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets", src_o, err);
      st37.ReadI64("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes", src_v, err);

      std::vector<uint8_t> bm, bo, bv;
      r1.ReadRecord(em->name, bm, err);
      r1.ReadRecord(eo->name, bo, err);
      r1.ReadRecord(ev->name, bv, err);
      all_ok &= Check(std::memcmp(bm.data(), src_m.data(), src_m.size() * 8) == 0,
                      "layer1_full.n22 layer_multipliers bit-exact vs shard 5");
      all_ok &= Check(std::memcmp(bo.data(), src_o.data(), src_o.size() * 8) == 0,
                      "layer1_full.n22 ngram_heads_offsets bit-exact vs shard 37");
      all_ok &= Check(std::memcmp(bv.data(), src_v.data(), src_v.size() * 8) == 0,
                      "layer1_full.n22 ngram_heads_vocab_sizes bit-exact vs shard 37");
    }
  } else {
    std::printf("[m4fix] SKIP layer1_full.n22 check (not built yet)\n");
  }

  // ---------------------------------------------------------------- 3. Abort & destructor safety
  {
    std::vector<float> dummy(64, 1.5f);
    QuantizedTensor qt = QuantizeMatrix("t", dummy.data(), 2, 32, QuantType::Q8_G32);

    const std::string p_dtor = work + "/aborted_dtor.n22";
    {
      N22StreamWriter w;
      all_ok &= Check(w.Open(p_dtor, "abc", 16, err, kN22FlagComplete), "open dtor abort file");
      all_ok &= Check(w.Append(qt, err), "append to dtor abort file");
      // Intentionally drop without Close().
    }
    N22FileReader r;
    N22LoadedFile lf;
    std::string e1, e2;
    all_ok &= Check(!r.Open(p_dtor, e1, false), "unclosed N22StreamWriter rejected by N22FileReader");
    all_ok &= Check(!LoadN22File(p_dtor, lf, e2, kN22LoadMaxBytes, false),
                    "unclosed N22StreamWriter rejected by LoadN22File");

    const std::string p_abort = work + "/aborted_explicit.n22";
    {
      N22StreamWriter w;
      w.Open(p_abort, "abc", 16, err, kN22FlagComplete);
      w.Append(qt, err);
      w.Abort();
    }
    all_ok &= Check(!r.Open(p_abort, e1, false), "Abort() leaves unreadable file");
  }

  // ---------------------------------------------------------------- 4. Complete flag enforcement
  {
    std::vector<float> dummy(64, 0.25f);
    QuantizedTensor qt = QuantizeMatrix("t", dummy.data(), 2, 32, QuantType::Q8_G32);
    const std::string p_part = work + "/partial.n22";
    all_ok &= Check(WriteN22File(p_part, "abc", {qt}, err, 0u), "write partial .n22");

    N22FileReader r;
    N22LoadedFile lf;
    std::string e1, e2;
    all_ok &= Check(!r.Open(p_part, e1, true), "N22FileReader rejects partial when require_complete=true");
    all_ok &= Check(!LoadN22File(p_part, lf, e2, kN22LoadMaxBytes, true),
                    "LoadN22File rejects partial when require_complete=true");
    all_ok &= Check(r.Open(p_part, e1, false), "N22FileReader opens partial when require_complete=false");
    all_ok &= Check(LoadN22File(p_part, lf, e2, kN22LoadMaxBytes, false),
                    "LoadN22File opens partial when require_complete=false");

    const std::string gp = "test_data/verify/globals_partial.n22";
    if (fs::exists(gp)) {
      all_ok &= Check(!LoadN22File(gp, lf, e2, kN22LoadMaxBytes, true),
                      "globals_partial.n22 rejected with require_complete=true");
    }
  }

  // ---------------------------------------------------------------- 5. PleStoreReader persistent handle
  {
    const std::string pp = work + "/persist.pler";
    const uint32_t dim = 32;
    const uint64_t rows = 200;
    PleStoreWriter pw;
    all_ok &= Check(pw.Open(pp, dim, kPleDtypeBf16, err), "open test .pler");
    std::vector<uint16_t> data(rows * dim);
    for (uint64_t r = 0; r < rows; ++r) {
      for (uint32_t d = 0; d < dim; ++d) data[r * dim + d] = static_cast<uint16_t>(r * 37u + d);
    }
    all_ok &= Check(pw.AppendRows(data.data(), rows, err) && pw.Close(err), "write + close test .pler");

    PleStoreReader pr;
    all_ok &= Check(pr.Open(pp, err) && pr.IsOpen(), "open PleStoreReader persistent handle");
    const uint64_t idx[4] = {0, 77, 150, 199};
    std::vector<uint16_t> out(4 * dim);
    bool g_ok = true;
    for (int rep = 0; rep < 50; ++rep) {
      if (!pr.Gather(idx, 4, out.data(), err)) { g_ok = false; break; }
      for (int i = 0; i < 4; ++i) {
        for (uint32_t d = 0; d < dim; ++d) {
          if (out[i * dim + d] != static_cast<uint16_t>(idx[i] * 37u + d)) g_ok = false;
        }
      }
    }
    all_ok &= Check(g_ok, "PleStoreReader 50x repeated Gather() exact via persistent handle");
  }

  // ---------------------------------------------------------------- 6. GraphModel::InitFromStore
  {
    // Build a complete 2-layer synthetic store with PLE attached on layer 1 (1-based: [2]).
    const std::string sdir = work + "/store";
    fs::create_directories(sdir);
    const std::string spec_p = work + "/tiny_ple.model_spec.json";
    {
      std::ifstream src("specs/synthetic_tiny.model_spec.json");
      std::string text((std::istreambuf_iterator<char>(src)), std::istreambuf_iterator<char>());
      const std::string target = "\"ple_layer_ids\": [],";
      const size_t p = text.find(target);
      if (p != std::string::npos) {
        text.replace(p, target.size(), "\"ple_layer_ids\": [2],\n  \"eos_token_id\": 1,");
      }
      std::ofstream dst(spec_p, std::ios::binary);
      dst << text;
    }

    // Generate synthetic store from synthetic GraphModel workdir, then augment layer1 with PLE
    // and write a small .pler file.
    const std::string synth_dir = work + "/synth_src";
    {
      GraphModel gm_gen;
      GraphModel::Config gc;
      gc.spec_path = spec_p;
      gc.workdir = synth_dir;
      all_ok &= Check(gm_gen.Init(gc, err), "generate baseline synthetic store");
    }

    ModelSpec sp;
    all_ok &= Check(LoadModelSpec(spec_p, sp, err), "load tiny_ple spec");

    // Copy globals.n22 and layer0.n22; rewrite layer1.n22 adding PLE tensors.
    fs::copy_file(synth_dir + "/globals.n22", sdir + "/globals.n22",
                  fs::copy_options::overwrite_existing);
    fs::copy_file(synth_dir + "/layer0.n22", sdir + "/layer0.n22",
                  fs::copy_options::overwrite_existing);

    const uint32_t ple_dim = 32;
    const uint32_t head_count = 4;  // ngram_size=3, heads_per_ngram=2 -> 4 heads * 8 dims = 32
    const uint64_t ple_rows = 64;
    const std::string ple_path = sdir + "/ple.pler";
    {
      PleStoreWriter pw;
      all_ok &= Check(pw.Open(ple_path, ple_dim / head_count, kPleDtypeBf16, err),
                      "open synthetic ple.pler");
      std::vector<uint16_t> rows(ple_rows * (ple_dim / head_count), 0x3C00u);  // 1.0 in bf16-ish
      for (size_t i = 0; i < rows.size(); ++i) rows[i] = static_cast<uint16_t>(0x3C00u + (i % 17));
      all_ok &= Check(pw.AppendRows(rows.data(), ple_rows, err) && pw.Close(err),
                      "write synthetic ple.pler");
    }

    {
      N22LoadedFile l1;
      all_ok &= Check(LoadN22File(synth_dir + "/layer1.n22", l1, err), "load synthetic layer1");
      std::vector<QuantizedTensor> recs;
      for (const auto& e : l1.entries) {
        QuantizedTensor qt;
        qt.name = e.name;
        qt.rows = e.rows;
        qt.cols = e.cols;
        qt.quant_type = static_cast<QuantType>(e.quant_type);
        qt.weights_bytes = e.weights_bytes;
        qt.scales_offset = e.scales_offset;
        qt.scales_bytes = e.scales_bytes;
        qt.total_record_bytes = e.record_bytes;
        qt.payload.assign(l1.blob.begin() + e.file_offset,
                          l1.blob.begin() + e.file_offset + e.record_bytes);
        recs.push_back(std::move(qt));
      }

      const int64_t mults[3] = {101, 203, 307};
      const int64_t vsizes[4] = {13, 13, 13, 13};
      const int64_t offsets[4] = {0, 13, 26, 39};
      recs.push_back(PackRawI64("ple.ple_embedding.layer_multipliers", mults, 1, 3));
      recs.push_back(PackRawI64("ple.ple_embedding.ngram_heads_vocab_sizes", vsizes, 1, 4));
      recs.push_back(PackRawI64("ple.ple_embedding.ngram_heads_offsets", offsets, 1, 4));

      const uint32_t H = sp.hidden_size;
      const uint32_t hcH = sp.hc_hidden_size();
      std::vector<float> kp(hcH * ple_dim, 0.02f);
      std::vector<float> vp(H * ple_dim, 0.02f);
      std::vector<float> nk(hcH, 0.0f), nq(hcH, 0.0f), nc(hcH, 0.0f);
      std::vector<float> cv(hcH * 4, 0.05f);
      recs.push_back(QuantizeMatrix("ple.key_proj.weight", kp.data(), hcH, ple_dim, QuantType::Q8_G32));
      recs.push_back(QuantizeMatrix("ple.value_proj.weight", vp.data(), H, ple_dim, QuantType::Q8_G32));
      recs.push_back(QuantizeMatrix("ple.norm_key.weight", nk.data(), 1, hcH, QuantType::F32));
      recs.push_back(QuantizeMatrix("ple.norm_query.weight", nq.data(), 1, hcH, QuantType::F32));
      recs.push_back(QuantizeMatrix("ple.norm_conv.weight", nc.data(), 1, hcH, QuantType::F32));
      recs.push_back(QuantizeMatrix("ple.conv1d.weight", cv.data(), hcH, 4, QuantType::F32));

      all_ok &= Check(WriteN22File(sdir + "/layer1.n22", sp.spec_sha256, recs, err, kN22FlagComplete),
                      "write layer1.n22 with PLE + kN22FlagComplete");
    }

    GraphModel gm;
    GraphModel::Config rc;
    rc.spec_path = spec_p;
    rc.store_dir = sdir;
    rc.ple_path = ple_path;
    rc.hot_experts_per_layer = 4;
    rc.max_seq = 64;
    rc.require_complete = true;
    all_ok &= Check(gm.Init(rc, err), "GraphModel::InitFromStore (2 layers + PLE)");
    if (!err.empty()) std::printf("[m4fix]   InitFromStore err: %s\n", err.c_str());

    const std::vector<uint32_t> toks = {4, 12, 9};
    auto log1 = gm.Logits(toks);
    auto log2 = gm.Logits(toks);
    float max_abs = 0.0f;
    for (float v : log1) {
      const float av = v < 0.0f ? -v : v;
      if (av > max_abs) max_abs = av;
    }
    all_ok &= Check(log1.size() == sp.vocab_size && max_abs > 1e-6f && log1 == log2,
                    "InitFromStore logits non-zero and deterministic across repeat runs (I7)");

    const std::vector<uint32_t> long_toks = {4, 12, 9, 15, 7, 21, 3, 18, 6, 11};
    std::vector<uint32_t> inc_prefix = {4, 12, 9};
    gm.Logits(inc_prefix);
    std::vector<float> log_inc;
    for (size_t k = 3; k < long_toks.size(); ++k) {
      inc_prefix.push_back(long_toks[k]);
      log_inc = gm.Logits(inc_prefix);
    }
    gm.Logits({1});
    auto log_full = gm.Logits(long_toks);
    all_ok &= Check(log_inc == log_full,
                    "InitFromStore incremental decode bit-identical to fresh full prefill across 10 tokens + PLE");
  }

  // ---------------------------------------------------------------- 7. Real L0+L1 VRAM budget check
  const std::string l0_path = "D:/taylormade_m4/store/layer0_full.n22";
  if (fs::exists(l0_path) && fs::exists(l1_path)) {
    Dx12Context dx;
    all_ok &= Check(dx.Init(4096ull * 1024 * 1024, err), "DX12 init for real L0+L1 load check");
    ModelSpec qsp;
    all_ok &= Check(LoadModelSpec("specs/qwen38_flash_next.model_spec.json", qsp, err),
                    "load real Qwen3.8 spec");
    double v0 = 0, s0 = 0, v1 = 0, s1 = 0;
    dx.QueryVram(v0, s0);
    PackedLayerPackage p0, p1;
    const std::vector<uint32_t> hot = {0, 1, 2};
    all_ok &= Check(LoadPackedLayerFromN22(dx, qsp, l0_path, hot, p0, err, true),
                    "LoadPackedLayerFromN22 real layer0_full.n22");
    all_ok &= Check(LoadPackedLayerFromN22(dx, qsp, l1_path, hot, p1, err, true),
                    "LoadPackedLayerFromN22 real layer1_full.n22");
    dx.QueryVram(v1, s1);
    const double delta_mib = v1 - v0;
    std::printf("[m4fix] real L0+L1 VRAM delta: %.1f MiB (shared %.1f MiB), p0 gpu_views=%zu cpu_views=%zu\n",
                delta_mib, s1 - s0, p0.gpu_views.size(), p0.cpu_views.size());
    all_ok &= Check(delta_mib < 500.0 && (s1 - s0) < 10.0,
                    "real L0+L1 VRAM delta < 500 MiB (only dense + 3 hot experts uploaded)");
  } else {
    std::printf("[m4fix] SKIP real L0+L1 VRAM check (stores missing)\n");
  }

  // ---------------------------------------------------------------- 7. PLE is not optional
  // A PLE layer served without its row store loads and generates plausible text while
  // missing 102.47 GB (28.5%) of the model. The graph must refuse rather than skip it.
  // Uses the synthetic store from check 6, which genuinely has both layers plus PLE and
  // therefore reaches the PLE branch instead of failing earlier on a missing file.
  {
    const std::string synth_store = work + "/store";
    if (std::filesystem::exists(synth_store + "/layer1.n22") &&
        std::filesystem::exists(synth_store + "/globals.n22")) {
      GraphModel gm;
      GraphModel::Config pc;
      pc.spec_path = work + "/tiny_ple.model_spec.json";
      pc.store_dir = synth_store;
      pc.ple_path = "";  // deliberately absent
      pc.hot_experts_per_layer = 4;
      pc.max_seq = 64;
      pc.require_complete = true;
      std::string perr;
      const bool refused = !gm.Init(pc, perr);
      if (!refused) std::printf("[m4fix]   PLE-less init was ACCEPTED\n");
      else if (perr.find("requires PLE") == std::string::npos)
        std::printf("[m4fix]   refused for the wrong reason: %s\n", perr.c_str());
      all_ok &= Check(refused && perr.find("requires PLE") != std::string::npos,
                      "Init refuses a PLE layer with no ple_path (no silent 28.5% drop)");
    } else {
      std::printf("[m4fix] SKIP PLE-required check (synthetic store missing)\n");
    }
  }

  // ---------------------------------------------------------------- 8. Shader LDS capacity guards
  {
    ModelSpec base_sp;
    std::string lerr;
    Dx12Context dx_lim;
    if (LoadModelSpec("specs/synthetic_tiny.model_spec.json", base_sp, lerr) &&
        dx_lim.Init(64ull * 1024 * 1024, lerr)) {
      CpuAvx2Worker cpu_lim(1);
      PackedLayerPackage dummy_pkg;

      ModelSpec bad_exp = base_sp;
      bad_exp.num_experts = kN22MoeMaxExperts + 1u;
      TaylormadeLayerRunner r_exp;
      all_ok &= Check(!r_exp.Init(&dx_lim, &cpu_lim, bad_exp, LayerType::LinearAttention,
                                  &dummy_pkg, {}, 64),
                      "LayerRunner::Init rejects num_experts > kN22MoeMaxExperts");

      ModelSpec bad_ihd = base_sp;
      bad_ihd.indexer_head_dim = kN22QsaMaxIndexerHeadDim + 1u;
      TaylormadeLayerRunner r_ihd;
      all_ok &= Check(!r_ihd.Init(&dx_lim, &cpu_lim, bad_ihd, LayerType::IndexedAttention,
                                  &dummy_pkg, {}, 64),
                      "LayerRunner::Init rejects QSA indexer_head_dim > kN22QsaMaxIndexerHeadDim");
    } else {
      all_ok &= Check(false, "Load synthetic_tiny spec + DX12 for shader capacity checks");
    }
  }

  std::printf("\n[m4fix] %d/%d checks\n", g_pass, g_total);
  std::printf("[m4fix] %s\n", all_ok ? "PASS" : "FAIL");
  return all_ok ? 0 : 1;
}
