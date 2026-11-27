#pragma once
// Group-32 quantizers, dequantizers, and deterministic .n22 file builder/reader (I2, I7).

#include "core/n22_format.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace tmade {

uint16_t F32ToF16(float value);
float F16ToF32(uint16_t h);
float Bf16ToF32(uint16_t b);

struct QuantizedTensor {
  std::string name;
  uint32_t rows = 0;
  uint32_t cols = 0;
  QuantType quant_type = QuantType::F32;
  uint64_t weights_bytes = 0;
  uint64_t scales_offset = 0;
  uint64_t scales_bytes = 0;
  uint64_t total_record_bytes = 0;
  std::vector<uint8_t> payload;  // 4096-aligned size = total_record_bytes
};

QuantizedTensor QuantizeMatrix(const std::string& name, const float* data,
                               uint32_t rows, uint32_t cols, QuantType q);

// Scale-search control. The default path already does a 7-point MSE sweep; this
// lets a caller turn it off or widen the grid, so the benefit can be measured
// rather than assumed.
struct ScaleSearchOptions {
  bool enabled = true;
  const float* alphas = nullptr;  // nullptr keeps the built-in grid
  int n_alphas = 0;
};

QuantizedTensor QuantizeMatrixEx(const std::string& name, const float* data, uint32_t rows,
                                 uint32_t cols, QuantType q, const ScaleSearchOptions& opt);

// Lossless raw 64-bit integer packing (never cast through float).
QuantizedTensor PackRawI64(const std::string& name, const int64_t* data, uint32_t rows,
                           uint32_t cols);

std::vector<float> DequantizeMatrix(const QuantizedTensor& qt);

struct PackedTensorInput {
  std::string name;
  const QuantizedTensor* tensor = nullptr;
};

bool WriteN22File(const std::string& path, const std::string& spec_sha256,
                  const std::vector<QuantizedTensor>& tensors, std::string& err,
                  uint32_t flags = 0u);

// Bytes of an .n22 file, either read into a heap buffer or mapped read-only.
//
// Mapping matters for the full model: all 48 layer stores together are ~73 GB at Q4 and
// ~57 GB at Q3, against ~51 GB of usable RAM. A mapped weight file costs no private
// commit and its clean pages are evictable without touching the pagefile, so the OS keeps
// only the working set resident. A heap-loaded blob is dirty memory and cannot be
// reclaimed for free -- which is why holding every layer resident needed more RAM than
// the machine has.
class N22Blob {
 public:
  N22Blob() = default;
  ~N22Blob();
  N22Blob(const N22Blob&) = delete;
  N22Blob& operator=(const N22Blob&) = delete;
  N22Blob(N22Blob&&) noexcept;
  N22Blob& operator=(N22Blob&&) noexcept;

  bool Read(const std::string& path, std::string& err);              // heap copy
  bool Map(const std::string& path, std::string& err);               // read-only view
  void clear();

  const uint8_t* data() const { return data_; }
  const uint8_t* begin() const { return data_; }
  size_t size() const { return size_; }
  bool empty() const { return size_ == 0; }
  bool mapped() const { return view_ != nullptr; }

 private:
  std::vector<uint8_t> owned_;
  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
  void* file_ = nullptr;
  void* map_ = nullptr;
  void* view_ = nullptr;
};

struct N22LoadedFile {
  N22FileHeader header{};
  std::vector<N22RecordEntry> entries;
  std::unordered_map<std::string, size_t> index_by_name;
  N22Blob blob;

  const N22RecordEntry* Find(const std::string& name) const;
  const uint8_t* WeightsPtr(const N22RecordEntry& e) const;
  const uint16_t* ScalesPtr(const N22RecordEntry& e) const;
};

bool LoadN22File(const std::string& path, N22LoadedFile& out, std::string& err,
                 uint64_t max_bytes = kN22LoadMaxBytes, bool require_complete = false);

// Same validation, but the payload is mapped instead of copied, so address space is
// consumed without private commit. Hash verification is off by default here: it would
// touch every page and defeat the point of mapping.
bool MapN22File(const std::string& path, N22LoadedFile& out, std::string& err,
                bool require_complete = false, bool verify_hashes = false);

}  // namespace tmade
