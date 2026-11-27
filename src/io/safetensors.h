// Taylormade — HuggingFace safetensors reader.
//
// Reads the header only (8-byte little-endian length + JSON), then extracts
// individual tensors on demand with a seek. Nothing is memory-mapped and no
// tensor is loaded unless asked for, so a 3.4 GB shard costs 8 KB to inspect.
//
// Format (https://github.com/huggingface/safetensors):
//   [u64 header_len][header_len bytes of JSON][tensor payload, contiguous]
//   JSON: { "__metadata__": {...}, "<tensor>": {"dtype":"BF16",
//           "shape":[r,c], "data_offsets":[begin,end]} }
// data_offsets are relative to the start of the payload section.

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace tmade {

enum class StDtype : uint8_t {
  F64,
  F32,
  F16,
  Bf16,
  I64,
  I32,
  I16,
  I8,
  U8,
  Bool,
  F8E4M3,
  F8E5M2,
  Unknown,
};

struct StTensor {
  std::string name;
  std::string dtype_str;
  StDtype dtype = StDtype::Unknown;
  std::vector<uint64_t> shape;
  uint64_t begin = 0;   // byte offset inside the payload section
  uint64_t end = 0;
  uint64_t numel = 0;
  uint64_t nbytes = 0;

  uint32_t Ndim() const { return static_cast<uint32_t>(shape.size()); }
  // Row/col view used by the layer runtime: 1-D -> (1, n), 3-D -> (s0, s1*s2).
  void RowsCols(uint32_t& rows, uint32_t& cols) const;
};

class SafetensorsFile {
 public:
  // Parses the header and validates dtype/shape/offset consistency.
  // Returns false with a message in `err` on any structural problem.
  bool Open(const std::string& path, std::string& err);

  const StTensor* Find(const std::string& name) const;
  const std::vector<StTensor>& Tensors() const { return tensors_; }

  // Converts BF16/F16/F32/F64 to f32. Rejects I64 (lossy).
  bool ReadF32(const std::string& name, std::vector<float>& out, std::string& err) const;
  bool ReadTensorF32(const StTensor& t, std::vector<float>& out, std::string& err) const;

  // Lossless int64 tensor read (used for PLE hash multipliers, vocab sizes, offsets).
  bool ReadI64(const std::string& name, std::vector<int64_t>& out, std::string& err) const;
  bool ReadTensorI64(const StTensor& t, std::vector<int64_t>& out, std::string& err) const;

  // Raw bytes exactly as stored (no conversion). Used by the packer.
  bool ReadRaw(const StTensor& t, std::vector<uint8_t>& out, std::string& err) const;

  // A byte range inside a tensor, without reading the whole thing. Needed to
  // slice a stacked expert tensor ([512, X, Y] = five hundred 2-D matrices)
  // without ever holding the full 1.7 GB in memory.
  bool ReadRawRange(const StTensor& t, uint64_t byte_offset, uint64_t byte_count,
                    std::vector<uint8_t>& out, std::string& err) const;

  // Convert a raw buffer to f32 according to `dtype`.
  bool ConvertToF32(StDtype dtype, const uint8_t* raw, size_t raw_bytes, std::vector<float>& out,
                    std::string& err) const;

  uint64_t HeaderBytes() const { return header_bytes_; }
  uint64_t DataStart() const { return data_start_; }
  uint64_t FileSize() const { return file_size_; }
  uint64_t PayloadBytes() const { return file_size_ - data_start_; }
  const std::string& Path() const { return path_; }

  static const char* DtypeName(StDtype d);
  static StDtype ParseDtype(const std::string& s);
  static size_t DtypeSize(StDtype d);

 private:
  std::string path_;
  std::vector<StTensor> tensors_;
  std::unordered_map<std::string, size_t> index_;
  uint64_t header_bytes_ = 0;
  uint64_t data_start_ = 0;
  uint64_t file_size_ = 0;
};

}  // namespace tmade
