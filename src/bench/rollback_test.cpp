// Taylormade — KV / GDN rollback determinism test (Part B of
// reports/MTP_ROLLBACK_AND_SEMANTICS_2026-11-27.md).
//
// `RollbackRestoresBitIdenticalState` + negative controls (§B.5.4):
//
//   [prefix + bad_draft] -> RollbackSpeculativeState() == [prefix]   (memcmp, not allclose)
//   next-token logits [prefix + good] match a clean fresh [prefix + good] run
//   re-snapshot after rollback equals the original snapshot
//   CHECK_FAILS no-rollback diverges
//   CHECK_FAILS Truncate(N) without GDN restore diverges (GDN cannot be rewound by `pos`)
//
// GPU part: specs/synthetic_tiny.model_spec.json, temperature=0-equivalent (we
// compare Logits() outputs directly; no sampler), seed 6700, max_seq >= N+2,
// dx_.WaitIdle() before readback, no hardcoded model dims (Invariant I1).
// PLE part (§B.5.4): PleLayer is host-resident f32; SnapshotConvState /
// RestoreConvState round-trip is bit-identical, no GPU needed. No model
// downloads, no external artifacts, no DX12 binaries launched by this test's
// build step.
//
// This test is built as target `n22_rollback_test`. Building does not run it.

#include "core/ple_layer.h"
#include "serve/graph_model.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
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
  std::printf("[rollback] %s: %s\n", cond ? "ok  " : "FAIL", what);
  return cond;
}

// memcmp on raw bytes (not allclose). Equal size required.
bool MemEq(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size()) == 0);
}

bool FloatVecEq(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

bool U32VecEq(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) { return a == b; }

std::vector<uint32_t> Concat(std::vector<uint32_t> a, uint32_t tok) {
  a.push_back(tok);
  return a;
}

std::vector<uint8_t> ReadbackAll(const char* ctx, GraphModel& m) {
  std::vector<uint8_t> out;
  if (!m.ReadbackAll(out)) std::printf("[rollback] WARN readback failed: %s\n", ctx);
  return out;
}

bool GdnLayersEq(const std::vector<GdnStepState>& a, const std::vector<GdnStepState>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].valid != b[i].valid) return false;
    if (!FloatVecEq(a[i].gdn_s, b[i].gdn_s)) return false;
    if (!FloatVecEq(a[i].conv_state, b[i].conv_state)) return false;
  }
  return true;
}

// --- GraphModel rollback test (GPU; synthetic tiny; no external model) -------

bool RollbackRestoresBitIdenticalState(const std::string& root, std::string& err) {
  const std::string spec = "specs/synthetic_tiny.model_spec.json";
  GraphModel::Config base;
  base.spec_path = spec;
  base.seed = 6700;   // deterministic synthetic weights (Invariant I7, seed 6700)
  base.max_seq = 64;  // >= |prefix| + 2

  auto mkcfg = [&](const std::string& sub) {
    GraphModel::Config c = base;
    c.workdir = root + "/" + sub;
    return c;
  };

  // Fixed token ids; |prefix| = N >= 1; bad != good; all < vocab.
  std::vector<uint32_t> prefix = {3u, 17u, 259u, 512u};  // N = 4
  const uint32_t N = static_cast<uint32_t>(prefix.size());
  const uint32_t bad = 777u;
  const uint32_t good = 555u;

  GraphModel m;
  if (!m.Init(mkcfg("m"), err)) return Check(false, "GraphModel::Init synthetic_tiny");
  const uint32_t V = m.VocabSize();
  if (bad >= V || good >= V || bad == good) { err = "token id setup"; return Check(false, err.c_str()); }
  for (uint32_t id : prefix) if (id >= V) { err = "prefix id >= vocab"; return Check(false, err.c_str()); }

  // ---- reach S_N ----
  m.Logits(prefix);  // temperature=0 equivalent: raw logits, no sampling
  const std::vector<uint8_t> snap_bytes = ReadbackAll("snap", m);

  GraphModel::SpeculativeCheckpoint snap = m.SnapshotSpeculativeState();
  Check(snap.pos == N, "checkpoint.pos == N (token count at snapshot)");
  Check(U32VecEq(snap.cached_ids, prefix), "checkpoint.cached_ids == prefix");
  Check(snap.layers.size() == m.spec().num_hidden_layers, "checkpoint.layers sized per runner");
  {
    size_t n_gdn = 0, gdn_filled = 0;
    for (uint32_t li = 0; li < m.spec().num_hidden_layers; ++li) {
      const bool is_gdn = m.spec().layer_types[li] == LayerType::LinearAttention;
      if (is_gdn) ++n_gdn;
      if (snap.layers[li].valid) {
        ++gdn_filled;
        // GDN sizes derived from ModelSpec (Invariant I1), no hardcoded dims.
        const ModelSpec& sp = m.spec();
        Check(snap.layers[li].gdn_s.size() ==
                  static_cast<size_t>(sp.linear_num_value_heads) * sp.linear_key_head_dim *
                      sp.linear_value_head_dim,
              "gdn_s size == nv*dk*dv");
        Check(snap.layers[li].conv_state.size() ==
                  static_cast<size_t>(sp.linear_conv_kernel_dim - 1u) * sp.linear_conv_dim(),
              "conv_state size == (K-1)*cdim");
      } else {
        Check(!is_gdn, "QSA layer has no GDN snapshot (valid=false)");
      }
    }
    Check(gdn_filled == n_gdn, "every GDN layer snapshot filled");
  }

  // ---- reference: fresh model, never saw `bad`, never saw rollback ----
  GraphModel ref;
  if (!ref.Init(mkcfg("ref"), err)) return Check(false, "reference GraphModel::Init");
  ref.Logits(prefix);
  const std::vector<uint8_t> ref_bytes = ReadbackAll("ref", ref);

  // sanity: fresh-prefix state matches snapshot state byte-for-byte
  Check(MemEq(snap_bytes, ref_bytes), "fresh [prefix] state == baseline snapshot state");

  // ---- advance with a BAD draft ----
  const std::vector<float> logits_bad = m.Logits(Concat(prefix, bad));  // S_{N+1}
  (void)logits_bad;  // not asserted; state-level divergence checked via ReadbackAll
  Check(U32VecEq(m.cached_ids(), Concat(prefix, bad)), "cached_ids == prefix + [bad] after draft");
  {
    const std::vector<uint8_t> after_bad = ReadbackAll("after_bad", m);
    Check(!MemEq(after_bad, snap_bytes), "bad draft perturbs state (S_{N+1} != S_N)");
  }

  // ---- rollback ----
  m.RollbackSpeculativeState(snap);
  const std::vector<uint8_t> after = ReadbackAll("after", m);

  // 1) bit-identical to snapshot
  Check(MemEq(after, snap_bytes), "RollbackRestoresBitIdenticalState: memcmp == 0 vs baseline snapshot");
  // 2) bit-identical to fresh [prefix] (no bad ever processed)
  Check(MemEq(after, ref_bytes), "memcmp == 0 vs fresh [prefix] reference");
  // 3) bookkeeping
  Check(m.cached_ids().size() == N, "cached_ids restored to N");
  Check(U32VecEq(m.cached_ids(), prefix), "cached_ids == prefix after rollback");

  // 5) re-snapshot after rollback equals original snapshot
  const GraphModel::SpeculativeCheckpoint snap2 = m.SnapshotSpeculativeState();
  Check(snap2.pos == snap.pos, "re-snapshot pos equals original");
  Check(U32VecEq(snap2.cached_ids, snap.cached_ids), "re-snapshot cached_ids equals original");
  Check(GdnLayersEq(snap2.layers, snap.layers), "re-snapshot GDN bytes equal original snapshot");
  Check(FloatVecEq(snap2.ple_conv_state, snap.ple_conv_state), "re-snapshot PLE conv equals original");
  Check(U32VecEq(snap2.cached_ple_ctx, snap.cached_ple_ctx), "re-snapshot cached_ple_ctx equals original");

  // 4) next-token logits identical: [prefix+bad->rollback] + good == fresh [prefix+good]
  const std::vector<float> after_logits = m.Logits(Concat(prefix, good));
  const std::vector<float> reference_logits = ref.Logits(Concat(prefix, good));
  Check(after_logits.size() == V && reference_logits.size() == V, "logits size == vocab");
  Check(after_logits.size() == reference_logits.size() &&
            (after_logits.empty() ||
             std::memcmp(after_logits.data(), reference_logits.data(),
                         after_logits.size() * sizeof(float)) == 0),
        "Logits(prefix+good) after rollback == fresh Logits(prefix+good), memcmp == 0");

  // ---- CHECK_FAILS: two tokens processed -> state != S_N; rollback restores S_N
  {
    GraphModel m4;
    if (!m4.Init(mkcfg("twotok"), err)) return Check(false, "neg two-token init");
    m4.Logits(prefix);
    const std::vector<uint8_t> base4 = ReadbackAll("twotok_base", m4);
    const GraphModel::SpeculativeCheckpoint ck4 = m4.SnapshotSpeculativeState();
    m4.Logits(Concat(prefix, bad));                 // -> S_{N+1}
    m4.Logits(Concat(Concat(prefix, bad), good));   // -> S_{N+2}
    const std::vector<uint8_t> two = ReadbackAll("twotok_two", m4);
    Check(!MemEq(two, base4), "CHECK_FAILS two tokens processed: S_{N+2} != S_N");
    m4.RollbackSpeculativeState(ck4);               // restore snapshot at N
    const std::vector<uint8_t> back = ReadbackAll("twotok_back", m4);
    Check(MemEq(back, base4), "single rollback restores S_N after two tokens");
  }

  // ---- CHECK_FAILS: no-rollback diverges ----------------------------------
  {
    GraphModel m2;
    if (!m2.Init(mkcfg("norollback"), err)) return Check(false, "neg no-rollback init");
    m2.Logits(prefix);
    const std::vector<uint8_t> base2 = ReadbackAll("norollback_base", m2);
    const GraphModel::SpeculativeCheckpoint ck2 = m2.SnapshotSpeculativeState();
    m2.Logits(Concat(prefix, bad));  // process bad, DO NOT rollback
    const std::vector<uint8_t> no_rb = ReadbackAll("norollback", m2);
    Check(!MemEq(no_rb, base2), "CHECK_FAILS no-rollback: state diverges (S_{N+1} != S_N)");
    (void)ck2;
  }

  // ---- CHECK_FAILS: Truncate(N) without GDN restore diverges --------------
  {
    GraphModel m3;
    if (!m3.Init(mkcfg("trunc_only"), err)) return Check(false, "neg truncate init");
    m3.Logits(prefix);
    const std::vector<uint8_t> base3 = ReadbackAll("trunc_base", m3);
    m3.Logits(Concat(prefix, bad));           // poison GDN with bad draft -> S_{N+1}
    m3.Truncate(N);                           // QSA + cached_ids truncated ONLY; GDN NOT restored
    const std::vector<uint8_t> trunc_state = ReadbackAll("trunc_only", m3);
    Check(!MemEq(trunc_state, base3), "CHECK_FAILS Truncate without GDN restore: state diverges");
    // cached_ids was restored to N, so can_continue would kick in; GDN is still S_{N+1}.
    Check(m3.cached_ids().size() == N, "Truncate restores cached_ids to N");
    const std::vector<float> trunc_logits = m3.Logits(Concat(prefix, good));
    // reference for prefix+good on a clean model
    GraphModel m3ref;
    if (!m3ref.Init(mkcfg("trunc_ref"), err)) return Check(false, "neg truncate ref init");
    const std::vector<float> clean = m3ref.Logits(Concat(prefix, good));
    Check(trunc_logits.size() == clean.size() &&
              (trunc_logits.empty() ||
               std::memcmp(trunc_logits.data(), clean.data(), trunc_logits.size() * sizeof(float)) != 0),
          "CHECK_FAILS Truncate without GDN restore: Logits(prefix+good) diverges");
  }

  return true;
}

// --- 1-slot GPU-resident checkpoint (CopyBufferRegion) round trip ------------

bool RunGpuResidentSlot(const std::string& root, std::string& err) {
  GraphModel::Config cfg;
  cfg.spec_path = "specs/synthetic_tiny.model_spec.json";
  cfg.seed = 6700;
  cfg.max_seq = 64;
  cfg.workdir = root + "/slot";

  const std::vector<uint32_t> prefix = {3u, 17u, 259u, 512u};
  const uint32_t N = static_cast<uint32_t>(prefix.size());
  const uint32_t bad = 777u, good = 555u;

  GraphModel m;
  if (!m.Init(cfg, err)) return Check(false, "slot GraphModel::Init");
  m.Logits(prefix);
  const std::vector<uint8_t> base = ReadbackAll("slot_base", m);

  // reference
  GraphModel::Config rcfg = cfg; rcfg.workdir = root + "/slot_ref";
  GraphModel ref; if (!ref.Init(rcfg, err)) return Check(false, "slot ref init");

  // GPU-resident 1-slot pre-allocated checkpoint (zero host bytes for GDN).
  m.SnapshotSpeculativeStateIntoSlot();  // or SnapshotSpeculativeStateInto(m.CheckpointSlot())
  const GraphModel::SpeculativeCheckpoint& slot = m.CheckpointSlot();
  Check(slot.gpu_resident, "1-slot checkpoint marked gpu_resident");
  Check(slot.pos == N, "1-slot pos == N");
  {
    size_t n_gdn = 0;
    for (uint32_t li = 0; li < m.spec().num_hidden_layers; ++li)
      if (m.spec().layer_types[li] == LayerType::LinearAttention) ++n_gdn;
    Check(slot.gpu_layers.size() == n_gdn, "1-slot pre-allocated per-GDN GPU buffers");
  }

  m.Logits(Concat(prefix, bad));   // perturb
  m.RollbackSpeculativeStateSlot();  // restore from pre-allocated slot
  const std::vector<uint8_t> after = ReadbackAll("slot_after", m);
  Check(MemEq(after, base), "GPU-resident slot rollback: memcmp == 0 vs baseline");
  Check(m.cached_ids().size() == N, "slot rollback cached_ids == N");

  // next-token identical
  const std::vector<float> a = m.Logits(Concat(prefix, good));
  ref.Logits(prefix);
  const std::vector<float> r = ref.Logits(Concat(prefix, good));
  Check(a.size() == r.size() && (a.empty() || std::memcmp(a.data(), r.data(), a.size() * sizeof(float)) == 0),
        "GPU-resident slot: Logits(prefix+good) memcmp == 0");

  return true;
}

// --- PLE conv1d rollback (host f32; no GPU) ----------------------------------

bool RunPleRollback() {
  // Shape derived per-instance; nothing hardcoded about a real model (Invariant I1).
  PleLayerShape shape;
  shape.hidden = 8;
  shape.hc_count = 4;
  shape.ple_embed_dim = 16;
  shape.conv_kernel = 4;
  shape.conv_dilation = 3;
  shape.rms_eps = 1e-6f;
  const uint32_t hcH = shape.hc_hidden();
  const uint32_t E = shape.ple_embed_dim;
  const size_t state_len = static_cast<size_t>(shape.short_conv_state_len()) * hcH;

  PleLayerWeights w;
  w.key_proj.assign(static_cast<size_t>(hcH) * E, 0.0f);
  w.value_proj.assign(static_cast<size_t>(shape.hidden) * E, 0.0f);
  w.norm_key.assign(hcH, 0.0f);
  w.norm_query.assign(hcH, 0.0f);
  w.norm_conv.assign(hcH, 0.0f);
  w.conv1d.assign(static_cast<size_t>(hcH) * shape.conv_kernel, 0.0f);
  for (size_t i = 0; i < w.key_proj.size(); ++i) w.key_proj[i] = 0.01f * static_cast<float>((i % 7) + 1);
  for (size_t i = 0; i < w.value_proj.size(); ++i) w.value_proj[i] = 0.01f * static_cast<float>((i % 5) + 1);
  for (size_t i = 0; i < w.conv1d.size(); ++i) w.conv1d[i] = 0.02f * static_cast<float>((i % 3) + 1);

  auto make_hidden = [&](uint32_t tag) {
    std::vector<float> h(hcH);
    for (uint32_t i = 0; i < hcH; ++i) h[i] = 0.03f * static_cast<float>((i + tag) % 11 + 1);
    return h;
  };
  auto make_emb = [&](uint32_t tag) {
    std::vector<float> e(E);
    for (uint32_t i = 0; i < E; ++i) e[i] = 0.05f * static_cast<float>((i + tag) % 13 + 1);
    return e;
  };

  PleLayer ple;
  std::string err;
  if (!ple.Init(shape, w, err)) return Check(false, "PleLayer::Init");
  Check(ple.SnapshotConvState().size() == state_len, "PLE conv_state size == short_conv_state_len*hcH");

  // Build a prefix, advance conv, snapshot.
  const uint32_t N = 5;
  for (uint32_t t = 0; t < N; ++t) {
    auto h = make_hidden(t);
    auto e = make_emb(t);
    std::vector<float> out(hcH);
    ple.Forward(h.data(), e.data(), 1, out.data());
  }
  const std::vector<float> conv_snap = ple.SnapshotConvState();
  Check(conv_snap.size() == state_len, "PLE snapshot len");

  // baseline output for a `good` token from S_N
  auto gh = make_hidden(1000u);
  auto ge = make_emb(1000u);
  std::vector<float> good_out_baseline(hcH);
  // fresh clone for reference: rebuild prefix then good
  PleLayer refple;
  if (!refple.Init(shape, w, err)) return Check(false, "PleLayer ref init");
  for (uint32_t t = 0; t < N; ++t) {
    auto h = make_hidden(t); auto e = make_emb(t); std::vector<float> o(hcH);
    refple.Forward(h.data(), e.data(), 1, o.data());
  }
  refple.Forward(gh.data(), ge.data(), 1, good_out_baseline.data());

  // process a BAD token (advances conv past S_N)
  auto bh = make_hidden(999u); auto be = make_emb(999u); std::vector<float> bad_out(hcH);
  ple.Forward(bh.data(), be.data(), 1, bad_out.data());
  Check(!FloatVecEq(ple.SnapshotConvState(), conv_snap), "bad token perturbs PLE conv");

  // rollback
  ple.RestoreConvState(conv_snap);
  const std::vector<float> conv_after = ple.SnapshotConvState();
  Check(FloatVecEq(conv_after, conv_snap), "PLE RestoreConvState bit-identical (memcmp==0)");

  // subsequent `good` forward identical to clean reference
  std::vector<float> good_out(hcH);
  ple.Forward(gh.data(), ge.data(), 1, good_out.data());
  Check(FloatVecEq(good_out, good_out_baseline), "PLE: prefix+bad->restore+good == fresh prefix+good");

  // CHECK_FAILS (PLE §B.5.4): restore cached ctx/ids but NOT conv_state -> output differs.
  PleLayer neg;
  if (!neg.Init(shape, w, err)) return Check(false, "PleLayer neg init");
  for (uint32_t t = 0; t < N; ++t) {
    auto h = make_hidden(t); auto e = make_emb(t); std::vector<float> o(hcH);
    neg.Forward(h.data(), e.data(), 1, o.data());
  }
  neg.Forward(bh.data(), be.data(), 1, bad_out.data());  // advance past S_N; do NOT restore conv
  std::vector<float> neg_out(hcH);
  neg.Forward(gh.data(), ge.data(), 1, neg_out.data());
  Check(!FloatVecEq(neg_out, good_out_baseline), "CHECK_FAILS PLE without conv restore: output diverges");

  // zero-pad / truncate semantics of RestoreConvState
  neg.RestoreConvState({});  // empty -> zeroed conv
  {
    const std::vector<float> z = neg.SnapshotConvState();
    bool all_zero = !z.empty();
    for (float v : z) all_zero = all_zero && (v == 0.0f);
    Check(all_zero && z.size() == state_len, "RestoreConvState empty -> zero-pad, size preserved");
  }
  return true;
}

}  // namespace

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  std::string err;

  const std::string root = "test_data/verify/rollback";
  std::error_code ec;
  fs::create_directories(root, ec);

  bool ok = true;
  ok &= RollbackRestoresBitIdenticalState(root, err);
  ok &= RunGpuResidentSlot(root, err);
  ok &= RunPleRollback();
  if (!err.empty()) std::fprintf(stderr, "[rollback] err: %s\n", err.c_str());

  std::printf("[rollback] RollbackRestoresBitIdenticalState + negative controls: %d/%d checks passed\n",
              g_pass, g_total);
  return (ok && g_pass == g_total) ? 0 : 1;
}
