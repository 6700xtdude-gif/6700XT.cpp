// Taylormade — streaming .n22 writer and file-backed reader.
//
// The in-memory writer (WriteN22File) needs the whole tensor set up front, and
// LoadN22File reads the entire file into a blob. Both are fine for an M2 layer
// fixture and impossible for a 178 GB store built shard by shard.
//
// The format needs the TOC before the data, but the record count is not known
// until the last shard has been packed. So the writer reserves a fixed TOC
// region at Open and lays records down from a data offset that never moves; at
// Close it back-fills the header and the entries. The reserve costs a few MB of
// file size and is reported, not hidden.

#pragma once

#include "core/n22_format.h"
#include "pack/n22_pack.h"

#include <cstdint>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace tmade {

// TOC reserve, in record slots. 131,072 slots is ~20 MB and covers a whole-model
// single file (a 48-layer store with every expert listed is on the order of 50 k
// records). Per-layer files need far less; callers should size it to their count
// rather than take the default, because the reserve is file size that is real.
constexpr uint64_t kN22DefaultTocReserve = 1ull << 17;

class N22StreamWriter {
 public:
  ~N22StreamWriter();

  // toc_reserve_slots is how many record entries to reserve room for.
  bool Open(const std::string& path, const std::string& spec_sha256, uint64_t toc_reserve_slots,
            std::string& err, uint32_t flags = 0u);

  // Appends one record at the current cursor. The payload must already be sized
  // to total_record_bytes by QuantizeMatrix.
  bool Append(const QuantizedTensor& t, std::string& err);

  // Update header flags (e.g. kN22FlagComplete) before calling Close().
  void SetFlags(uint32_t flags) { flags_ = flags; }

  // Closes the stream WITHOUT writing the header/TOC, leaving the reserved
  // header all-zero (invalid magic) so an aborted pack cannot look valid.
  void Abort();

  // Back-fills the header and TOC. Safe to call twice; the second is a no-op.
  bool Close(std::string& err);

  uint64_t RecordCount() const { return entries_.size(); }
  uint64_t DataOffset() const { return data_offset_; }
  uint64_t BytesWritten() const { return cursor_; }
  uint64_t TocReserveBytes() const { return toc_reserve_bytes_; }
  uint32_t Flags() const { return flags_; }

 private:
  std::ofstream ofs_;
  std::string path_;
  std::string spec_sha256_;
  std::vector<N22RecordEntry> entries_;
  uint64_t data_offset_ = 0;
  uint64_t cursor_ = 0;
  uint64_t toc_reserve_bytes_ = 0;
  uint32_t flags_ = 0;
  bool closed_ = false;
};

class N22FileReader {
 public:
  // Reads only the header and the TOC, never the payload.
  bool Open(const std::string& path, std::string& err, bool require_complete = false);

  bool IsComplete() const { return (header_.reserved0 & kN22FlagComplete) != 0u; }
  const N22FileHeader& Header() const { return header_; }
  const std::vector<N22RecordEntry>& Entries() const { return entries_; }
  const N22RecordEntry* Find(const std::string& name) const;

  bool ReadRecord(const std::string& name, std::vector<uint8_t>& out, std::string& err) const;
  bool ReadRange(const N22RecordEntry& e, uint64_t offset, uint64_t len, std::vector<uint8_t>& out,
                 std::string& err) const;

  // Streams the record's bytes and compares the FNV-1a the writer recorded.
  bool VerifyHash(const N22RecordEntry& e, std::string& err) const;

  uint64_t FileSize() const { return file_size_; }
  uint64_t TocBytesRead() const { return toc_bytes_read_; }

 private:
  std::string path_;
  N22FileHeader header_{};
  std::vector<N22RecordEntry> entries_;
  std::unordered_map<std::string, size_t> index_by_name_;
  uint64_t file_size_ = 0;
  uint64_t toc_bytes_read_ = 0;
};

}  // namespace tmade
