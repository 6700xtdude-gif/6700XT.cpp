#include "pack/shard_pack.h"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace tmade {
namespace {

double RelL2AndCos(const std::vector<float>& back, const std::vector<float>& src, double& cos) {
  double d2 = 0.0, n2 = 0.0, dot = 0.0, a2 = 0.0, b2 = 0.0;
  const size_t n = back.size() < src.size() ? back.size() : src.size();
  for (size_t i = 0; i < n; ++i) {
    const double x = back[i], y = src[i];
    d2 += (x - y) * (x - y);
    n2 += y * y;
    dot += x * y;
    a2 += x * x;
    b2 += y * y;
  }
  // A zero reconstruction is not "perfectly similar": report 0, not 1.
  cos = (a2 > 0.0 && b2 > 0.0) ? (dot / (std::sqrt(a2) * std::sqrt(b2))) : 0.0;
  return std::sqrt(d2) / (std::sqrt(n2) + 1e-30);
}

}  // namespace

bool PackShard(const SafetensorsFile& st, const ModelSpec& spec, const ShardPackOptions& opts,
               ShardPackResult& out, std::string& err) {
  out = ShardPackResult{};
  const std::string& pfx = opts.layer_prefix;

  for (const auto& t : st.Tensors()) {
    if (t.name.rfind(pfx, 0) != 0) continue;
    const std::string rel = t.name.substr(pfx.size());
    const size_t elem = SafetensorsFile::DtypeSize(t.dtype);

    // The PLE n-gram table is row-addressed, not matrix-multiplied: a token reads
    // ~16 rows of 160 dims. Quantising 102 GB of it into group-32 matmul records
    // would be wrong in both layout and size, so it belongs to its own row store.
    if (rel.find("ngram_embedding") != std::string::npos) continue;

    // 64-bit integer metadata (PLE hash multipliers, vocab sizes, offsets) must
    // be preserved bit-exact and never cast through float32.
    if (t.dtype == StDtype::I64) {
      std::vector<int64_t> vals;
      if (!st.ReadTensorI64(t, vals, err)) return false;
      uint32_t rows = 0, cols = 0;
      t.RowsCols(rows, cols);
      if (rows == 0 || cols == 0) {
        err = "empty I64 tensor: " + t.name;
        return false;
      }
      QuantizedTensor qt = PackRawI64(rel, vals.data(), rows, cols);
      PackedTensorStat s;
      s.name = rel;
      s.role = TensorRole::Norm;
      s.quant = QuantType::I64;
      s.rows = rows;
      s.cols = cols;
      s.source_bytes = t.nbytes;
      s.packed_bytes = qt.total_record_bytes;
      s.rel_l2 = 0.0;
      s.cosine = 1.0;

      out.source_bytes += t.nbytes;
      out.packed_bytes += qt.total_record_bytes;
      out.tensors.push_back(std::move(qt));
      out.stats.push_back(std::move(s));
      continue;
    }

    // Stacked routed experts: [n_experts, X, Y] -> one record per expert.
    const bool stacked = t.Ndim() == 3 && rel.find(".experts.") != std::string::npos;
    if (stacked && opts.split_stacked_experts) {
      const uint64_t n_exp = t.shape[0];
      const uint64_t rows = t.shape[1];
      const uint64_t cols = t.shape[2];
      const uint64_t per_expert_bytes = rows * cols * elem;

      uint64_t begin = opts.expert_begin;
      uint64_t end = opts.expert_end ? opts.expert_end : n_exp;
      if (end > n_exp) end = n_exp;
      if (begin > end) begin = end;

      std::vector<uint8_t> raw;
      std::vector<float> slice;
      for (uint64_t e = begin; e < end; ++e) {
        const ExpertQuantChoice e_choice =
            (opts.expert_choice == ExpertQuantChoice::Cold || e >= opts.cold_expert_from)
                ? ExpertQuantChoice::Cold
                : ExpertQuantChoice::Hot;
        const QuantType q = QuantForRole(spec, TensorRole::Expert, e_choice);
        if (!st.ReadRawRange(t, e * per_expert_bytes, per_expert_bytes, raw, err)) return false;
        if (!st.ConvertToF32(t.dtype, raw.data(), raw.size(), slice, err)) return false;

        const std::string name = rel + "." + std::to_string(e);
        if (cols % 32 != 0) {
          err = "expert width not a multiple of 32, cannot group-quantise: " + name;
          return false;
        }
        QuantizedTensor qt = QuantizeMatrix(name, slice.data(), static_cast<uint32_t>(rows),
                                            static_cast<uint32_t>(cols), q);

        PackedTensorStat s;
        s.name = name;
        s.role = TensorRole::Expert;
        s.quant = q;
        s.rows = static_cast<uint32_t>(rows);
        s.cols = static_cast<uint32_t>(cols);
        s.source_bytes = per_expert_bytes;
        s.packed_bytes = qt.total_record_bytes;
        s.rel_l2 = RelL2AndCos(DequantizeMatrix(qt), slice, s.cosine);

        out.source_bytes += per_expert_bytes;
        out.packed_bytes += qt.total_record_bytes;
        out.tensors.push_back(std::move(qt));
        out.stats.push_back(std::move(s));
      }
      continue;
    }

    std::vector<float> data;
    if (!st.ReadTensorF32(t, data, err)) return false;

    uint32_t rows = 0, cols = 0;
    t.RowsCols(rows, cols);
    if (rows == 0 || cols == 0) {
      err = "empty tensor: " + t.name;
      return false;
    }
    const TensorRole role = ClassifyTensorRole(rel);
    QuantType q = QuantForRole(spec, role, opts.expert_choice);
    // Group-32 needs a width that divides into groups of 32. Tensors that do not
    // fit (depthwise conv kernels and other odd shapes) are kept exact rather
    // than quantised into a shape that does not exist.
    bool f32_fallback = false;
    if (q != QuantType::F32 && cols % 32 != 0) {
      q = QuantType::F32;
      f32_fallback = true;
    }
    QuantizedTensor qt = QuantizeMatrix(rel, data.data(), rows, cols, q);

    PackedTensorStat s;
    s.name = rel;
    s.role = role;
    s.quant = q;
    s.rows = rows;
    s.cols = cols;
    s.source_bytes = t.nbytes;
    s.packed_bytes = qt.total_record_bytes;
    s.f32_fallback = f32_fallback;
    s.rel_l2 = RelL2AndCos(DequantizeMatrix(qt), data, s.cosine);

    out.source_bytes += t.nbytes;
    out.packed_bytes += qt.total_record_bytes;
    out.tensors.push_back(std::move(qt));
    out.stats.push_back(std::move(s));
  }

  if (out.tensors.empty()) {
    err = "no tensors matched prefix '" + pfx + "'";
    return false;
  }
  return true;
}

}  // namespace tmade
