// Taylormade — PLE n-gram row store.
//
// The PLE table is 320,001,536 rows of 160 dims (51.2 B params, 102.4 GB BF16).
// It is never matrix-multiplied: a token reads one row per head, 16 rows totalling
// 5 KB. So it must not be packed as group-32 matmul records — it needs flat,
// row-addressable storage that can be read 320 bytes at a time.
//
// The checkpoint splits the table into 128 files of 2,500,012 rows purely by size.
// Rebuilding it as one row-major file makes row addressing a multiply instead of a
// file lookup, which is what the runtime wants.

#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace tmade {

constexpr uint32_t kPleStoreMagic = 0x52454C50u;  // "PLER"
constexpr uint32_t kPleStoreVersion = 1u;
constexpr uint32_t kPleDtypeBf16 = 0u;

#pragma pack(push, 1)
struct PleStoreHeader {
  uint32_t magic;
  uint32_t version;
  uint32_t dim;            // 160
  uint32_t dtype;          // kPleDtypeBf16
  uint64_t rows;           // 320,001,536
  uint64_t data_offset;    // 4096-aligned
};
#pragma pack(pop)

inline uint64_t PleRowBytes(uint32_t dim, uint32_t dtype) {
  return static_cast<uint64_t>(dim) * (dtype == kPleDtypeBf16 ? 2ull : 1ull);
}

// Writes rows in order. Rows may be appended in chunks, so a 102 GB table can be
// built by streaming source shards one at a time.
class PleStoreWriter {
 public:
  ~PleStoreWriter();

  bool Open(const std::string& path, uint32_t dim, uint32_t dtype, std::string& err);
  // data holds n_rows * PleRowBytes(dim, dtype) bytes, already in the target dtype.
  bool AppendRows(const void* data, uint64_t n_rows, std::string& err);
  bool Close(std::string& err);

  uint64_t RowsWritten() const { return rows_; }

 private:
  std::FILE* f_ = nullptr;
  std::string path_;
  uint32_t dim_ = 0;
  uint32_t dtype_ = 0;
  uint64_t rows_ = 0;
  bool closed_ = false;
};

class PleStoreReader {
 public:
  PleStoreReader() = default;
  ~PleStoreReader();
  PleStoreReader(const PleStoreReader&) = delete;
  PleStoreReader& operator=(const PleStoreReader&) = delete;
  PleStoreReader(PleStoreReader&& other) noexcept;
  PleStoreReader& operator=(PleStoreReader&& other) noexcept;

  bool Open(const std::string& path, std::string& err);
  void Close();
  bool IsOpen() const { return f_ != nullptr; }
  const PleStoreHeader& Header() const { return header_; }
  uint64_t RowBytes() const { return PleRowBytes(header_.dim, header_.dtype); }

  bool ReadRows(uint64_t first_row, uint64_t n_rows, void* out, std::string& err) const;
  bool ReadRow(uint64_t row, void* out, std::string& err) const { return ReadRows(row, 1, out, err); }

  // Gathers `count` rows by index into out, which must hold count * RowBytes().
  // This is the access pattern the runtime uses: one call per token, 16 indices.
  bool Gather(const uint64_t* rows, uint32_t count, void* out, std::string& err) const;

 private:
  std::string path_;
  mutable std::FILE* f_ = nullptr;
  PleStoreHeader header_{};
  uint64_t file_size_ = 0;
};

// Converts `count` f32 values to BF16 in place-safe fashion (src may be large).
void F32ToBf16Buffer(const float* src, size_t count, uint16_t* dst);

}  // namespace tmade
