#include "pack/n22_stream.h"

#include <cstdio>
#include <cstring>

namespace tmade {
namespace {

bool ReadExact(std::ifstream& ifs, void* dst, size_t n) {
  if (n == 0) return true;
  ifs.read(static_cast<char*>(dst), static_cast<std::streamsize>(n));
  return static_cast<bool>(ifs);
}

}  // namespace

// ---------------------------------------------------------------- writer
N22StreamWriter::~N22StreamWriter() {
  // Never finalise an unclosed stream on destruction: an aborted pack must
  // leave an unreadable zero header, not a plausible-looking partial store.
  if (ofs_.is_open() && !closed_) {
    Abort();
  }
}

void N22StreamWriter::Abort() {
  if (ofs_.is_open()) {
    ofs_.close();
  }
  closed_ = true;
}

bool N22StreamWriter::Open(const std::string& path, const std::string& spec_sha256,
                           uint64_t toc_reserve_slots, std::string& err, uint32_t flags) {
  path_ = path;
  spec_sha256_ = spec_sha256;
  flags_ = flags;
  entries_.clear();
  closed_ = false;

  toc_reserve_bytes_ = toc_reserve_slots * sizeof(N22RecordEntry);
  data_offset_ = AlignUp(kN22PageSize + toc_reserve_bytes_, kN22PageSize);
  cursor_ = data_offset_;

  ofs_.open(path, std::ios::binary | std::ios::trunc);
  if (!ofs_) { err = "cannot create " + path; return false; }

  // Reserve header page + TOC region with zeros so the data offset is fixed and
  // deterministic from the first byte written.
  std::vector<char> zeros(static_cast<size_t>(data_offset_), 0);
  ofs_.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
  if (!ofs_) { err = "cannot write reserve region"; return false; }

  std::printf("[n22w] %s: reserved %.2f MB TOC, data at %llu\n", path.c_str(),
              static_cast<double>(toc_reserve_bytes_) / 1e6,
              static_cast<unsigned long long>(data_offset_));
  return true;
}

bool N22StreamWriter::Append(const QuantizedTensor& t, std::string& err) {
  if (closed_) { err = "append after close"; return false; }
  if (t.name.size() >= sizeof(N22RecordEntry::name)) {
    err = "tensor name too long for a .n22 record: " + t.name;
    return false;
  }
  if (t.payload.size() != t.total_record_bytes) {
    err = "payload size does not match record size: " + t.name;
    return false;
  }
  if (entries_.size() * sizeof(N22RecordEntry) >= toc_reserve_bytes_) {
    err = "TOC reserve exhausted; reopen with a larger reserve";
    return false;
  }

  N22RecordEntry e{};
  std::memcpy(e.name, t.name.data(), t.name.size());
  e.rows = t.rows;
  e.cols = t.cols;
  e.quant_type = static_cast<uint8_t>(t.quant_type);
  e.file_offset = cursor_;
  e.record_bytes = t.total_record_bytes;
  e.weights_bytes = t.weights_bytes;
  e.scales_offset = t.scales_offset;
  e.scales_bytes = t.scales_bytes;
  e.fnv1a_64 = Fnv1a64(t.payload.data(), t.payload.size());

  ofs_.seekp(static_cast<std::streamoff>(cursor_), std::ios::beg);
  ofs_.write(reinterpret_cast<const char*>(t.payload.data()),
             static_cast<std::streamsize>(t.payload.size()));
  if (!ofs_) { err = "write failed for " + t.name; return false; }

  cursor_ += t.total_record_bytes;
  entries_.push_back(e);
  return true;
}

bool N22StreamWriter::Close(std::string& err) {
  if (closed_) return true;

  N22FileHeader hdr{};
  hdr.magic = kN22Magic;
  hdr.version = kN22Version;
  hdr.num_records = static_cast<uint32_t>(entries_.size());
  std::memcpy(hdr.spec_sha256, spec_sha256_.data(),
              std::min<size_t>(sizeof(hdr.spec_sha256), spec_sha256_.size()));
  hdr.toc_offset = kN22PageSize;
  hdr.toc_bytes = entries_.size() * sizeof(N22RecordEntry);
  hdr.data_offset = data_offset_;
  hdr.reserved0 = flags_;

  ofs_.seekp(0, std::ios::beg);
  ofs_.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
  if (!entries_.empty()) {
    // The TOC lives at hdr.toc_offset, not immediately after the header.
    ofs_.seekp(static_cast<std::streamoff>(hdr.toc_offset), std::ios::beg);
    ofs_.write(reinterpret_cast<const char*>(entries_.data()),
               static_cast<std::streamsize>(hdr.toc_bytes));
  }
  ofs_.flush();
  if (!ofs_) { err = "failed to finalise header/TOC"; return false; }

  ofs_.close();
  closed_ = true;
  std::printf("[n22w] %s: %zu records, %.3f MB payload, %.3f MB file\n", path_.c_str(),
              entries_.size(), static_cast<double>(cursor_ - data_offset_) / 1e6,
              static_cast<double>(cursor_) / 1e6);
  return true;
}

// ---------------------------------------------------------------- reader
bool N22FileReader::Open(const std::string& path, std::string& err, bool require_complete) {
  path_ = path;
  entries_.clear();
  index_by_name_.clear();
  toc_bytes_read_ = 0;

  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) { err = "cannot open " + path; return false; }
  file_size_ = static_cast<uint64_t>(ifs.tellg());
  if (file_size_ < sizeof(N22FileHeader)) { err = "file smaller than header: " + path; return false; }

  ifs.seekg(0, std::ios::beg);
  if (!ReadExact(ifs, &header_, sizeof(header_))) { err = "cannot read header"; return false; }
  if (header_.magic != kN22Magic || header_.version != kN22Version) {
    err = "bad .n22 magic/version: " + path;
    return false;
  }
  if (require_complete && !IsComplete()) {
    err = "refusing to open partial .n22 (kN22FlagComplete not set): " + path;
    return false;
  }
  if (header_.toc_offset + header_.toc_bytes > file_size_) { err = "TOC outside file"; return false; }
  // Same consistency rule as LoadN22File, and again before the resize: a corrupt
  // record count must not be able to size the entries vector.
  if (header_.toc_offset < sizeof(N22FileHeader) ||
      header_.toc_bytes > file_size_ - header_.toc_offset) {
    err = "TOC outside file";
    return false;
  }
  if (static_cast<uint64_t>(header_.num_records) * sizeof(N22RecordEntry) != header_.toc_bytes) {
    err = "TOC size does not match record count: " + std::to_string(header_.toc_bytes) +
          " bytes for " + std::to_string(header_.num_records) + " records";
    return false;
  }
  if (header_.data_offset > file_size_) { err = "data offset outside file"; return false; }

  entries_.resize(header_.num_records);
  if (header_.num_records) {
    ifs.seekg(static_cast<std::streamoff>(header_.toc_offset), std::ios::beg);
    if (!ReadExact(ifs, entries_.data(), static_cast<size_t>(header_.toc_bytes))) {
      err = "cannot read TOC";
      return false;
    }
  }
  toc_bytes_read_ = sizeof(header_) + header_.toc_bytes;

  for (size_t i = 0; i < entries_.size(); ++i) {
    const auto& e = entries_[i];
    if (e.file_offset < header_.data_offset || e.file_offset + e.record_bytes > file_size_) {
      err = std::string("record outside data section: ") + e.name;
      return false;
    }
    index_by_name_.emplace(std::string(e.name, strnlen(e.name, sizeof(e.name))), i);
  }
  return true;
}

const N22RecordEntry* N22FileReader::Find(const std::string& name) const {
  auto it = index_by_name_.find(name);
  return it == index_by_name_.end() ? nullptr : &entries_[it->second];
}

bool N22FileReader::ReadRange(const N22RecordEntry& e, uint64_t offset, uint64_t len,
                              std::vector<uint8_t>& out, std::string& err) const {
  if (offset > e.record_bytes || len > e.record_bytes - offset) {
    err = "range outside record";
    return false;
  }
  std::ifstream ifs(path_, std::ios::binary);
  if (!ifs) { err = "cannot open " + path_; return false; }
  ifs.seekg(static_cast<std::streamoff>(e.file_offset + offset), std::ios::beg);
  out.resize(static_cast<size_t>(len));
  if (len && !ReadExact(ifs, out.data(), static_cast<size_t>(len))) {
    err = "short read";
    return false;
  }
  return true;
}

bool N22FileReader::ReadRecord(const std::string& name, std::vector<uint8_t>& out,
                               std::string& err) const {
  const N22RecordEntry* e = Find(name);
  if (!e) { err = "record not found: " + name; return false; }
  return ReadRange(*e, 0, e->record_bytes, out, err);
}

bool N22FileReader::VerifyHash(const N22RecordEntry& e, std::string& err) const {
  std::ifstream ifs(path_, std::ios::binary);
  if (!ifs) { err = "cannot open " + path_; return false; }
  ifs.seekg(static_cast<std::streamoff>(e.file_offset), std::ios::beg);
  uint64_t h = 14695981039346656037ull;
  std::vector<char> buf(1u << 20);
  uint64_t remaining = e.record_bytes;
  while (remaining) {
    const size_t want = remaining < buf.size() ? static_cast<size_t>(remaining) : buf.size();
    if (!ReadExact(ifs, buf.data(), want)) { err = "short read while hashing"; return false; }
    for (size_t i = 0; i < want; ++i) {
      h ^= static_cast<uint8_t>(buf[i]);
      h *= 1099511628211ull;
    }
    remaining -= want;
  }
  if (h != e.fnv1a_64) { err = std::string("hash mismatch on ") + e.name; return false; }
  return true;
}

}  // namespace tmade
