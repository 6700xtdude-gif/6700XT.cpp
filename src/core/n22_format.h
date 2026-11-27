#pragma once
// SPEC-002 §4 — .n22 4 KB-aligned container format & Group-32 SoA tensor descriptors.

#include "core/model_spec.h"

#include <cstdint>

namespace tmade {

constexpr uint32_t kN22Magic = 0x32324E54u;  // "TN22"
constexpr uint32_t kN22Version = 1u;
constexpr uint64_t kN22PageSize = 4096ull;
constexpr uint64_t kN22SubAlign = 256ull;

// Header flags, stored in N22FileHeader::reserved0.
// A store built from a single shard holds only the tensors that shard carries.
// That is structurally valid but is not a whole layer, so the distinction has to
// be recorded or a partial pack is indistinguishable from a complete one.
constexpr uint32_t kN22FlagComplete = 1u << 0;  // every tensor of the layer is present

// Default ceiling for LoadN22File, which materialises the whole file. Layers are
// expected to be per-file stores; anything far beyond this is probably a
// monolithic build that should be read with N22FileReader instead.
constexpr uint64_t kN22LoadMaxBytes = 16ull * 1024 * 1024 * 1024;

inline uint64_t AlignUp(uint64_t v, uint64_t align) {
  return (v + align - 1ull) & ~(align - 1ull);
}

#pragma pack(push, 1)
struct N22FileHeader {
  uint32_t magic;
  uint32_t version;
  uint32_t num_records;
  uint32_t reserved0;
  char spec_sha256[64];
  uint64_t toc_offset;
  uint64_t toc_bytes;
  uint64_t data_offset;
};

struct N22RecordEntry {
  char name[96];
  uint32_t rows;
  uint32_t cols;
  uint8_t quant_type;  // QuantType
  uint8_t reserved[3];
  uint64_t file_offset;      // 4096-aligned
  uint64_t record_bytes;     // 4096-aligned total size
  uint64_t weights_bytes;    // 256-aligned within record (relative offset 0)
  uint64_t scales_offset;    // relative to file_offset (256-aligned)
  uint64_t scales_bytes;     // 256-aligned
  uint64_t fnv1a_64;         // deterministic payload hash (I7)
};
#pragma pack(pop)

inline uint32_t BytesPerGroup32(QuantType q) {
  switch (q) {
    case QuantType::F32: return 128u;   // 32 * 4B
    case QuantType::Q8_G32: return 32u; // 32 * 1B
    case QuantType::Q4_G32: return 16u; // 32 * 0.5B
    case QuantType::Q3_G32: return 12u; // 3 * uint32
    case QuantType::I64: return 256u;   // 32 * 8B (raw int64 metadata)
  }
  return 0u;
}

inline void ComputeSoaLayout(uint32_t rows, uint32_t cols, QuantType q,
                             uint64_t& weights_bytes, uint64_t& scales_offset,
                             uint64_t& scales_bytes, uint64_t& total_record_bytes) {
  if (q == QuantType::F32 || q == QuantType::I64) {
    const uint64_t elem_bytes = (q == QuantType::I64) ? 8ull : 4ull;
    uint64_t raw = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) * elem_bytes;
    weights_bytes = AlignUp(raw, kN22SubAlign);
    scales_offset = weights_bytes;
    scales_bytes = 0;
    total_record_bytes = AlignUp(weights_bytes, kN22PageSize);
    return;
  }
  uint64_t groups = static_cast<uint64_t>(rows) * (cols / 32ull);
  weights_bytes = AlignUp(groups * BytesPerGroup32(q), kN22SubAlign);
  scales_offset = weights_bytes;
  scales_bytes = AlignUp(groups * 2ull, kN22SubAlign);
  total_record_bytes = AlignUp(weights_bytes + scales_bytes, kN22PageSize);
}

inline uint64_t Fnv1a64(const void* data, size_t len) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < len; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

}  // namespace tmade
