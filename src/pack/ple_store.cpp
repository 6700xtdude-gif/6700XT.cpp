#include "pack/ple_store.h"

#include "core/n22_format.h"

#include <cstring>

namespace tmade {
namespace {

bool ValidDtype(uint32_t dtype) {
  return dtype == kPleDtypeBf16 || dtype == 1u;  // 1 = Q8 rows, reserved
}

}  // namespace

void F32ToBf16Buffer(const float* src, size_t count, uint16_t* dst) {
  for (size_t i = 0; i < count; ++i) {
    uint32_t bits;
    std::memcpy(&bits, &src[i], 4);
    // Round-to-nearest-even on the 16 discarded bits.
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    dst[i] = static_cast<uint16_t>(bits >> 16);
  }
}

// ---------------------------------------------------------------- writer
PleStoreWriter::~PleStoreWriter() {
  if (f_) {
    std::fclose(f_);
    f_ = nullptr;
  }
}

bool PleStoreWriter::Open(const std::string& path, uint32_t dim, uint32_t dtype,
                          std::string& err) {
  path_ = path;
  dim_ = dim;
  dtype_ = dtype;
  rows_ = 0;
  closed_ = false;

  if (dim == 0) { err = "dim must be non-zero"; return false; }
  if (!ValidDtype(dtype)) { err = "unsupported store dtype"; return false; }

  if (fopen_s(&f_, path.c_str(), "wb") != 0 || !f_) {
    err = "cannot create " + path;
    return false;
  }

  PleStoreHeader hdr{};
  hdr.magic = kPleStoreMagic;
  hdr.version = kPleStoreVersion;
  hdr.dim = dim;
  hdr.dtype = dtype;
  hdr.rows = 0;  // filled at Close
  hdr.data_offset = AlignUp(sizeof(PleStoreHeader), kN22PageSize);

  std::vector<char> zeros(static_cast<size_t>(hdr.data_offset), 0);
  std::memcpy(zeros.data(), &hdr, sizeof(hdr));
  if (std::fwrite(zeros.data(), 1, zeros.size(), f_) != zeros.size()) {
    err = "cannot write header";
    return false;
  }
  std::printf("[pler] %s: dim %u dtype %u data at %llu\n", path.c_str(), dim, dtype,
              static_cast<unsigned long long>(hdr.data_offset));
  return true;
}

bool PleStoreWriter::AppendRows(const void* data, uint64_t n_rows, std::string& err) {
  if (closed_ || !f_) { err = "append after close"; return false; }
  if (n_rows == 0) return true;
  const uint64_t bytes = n_rows * PleRowBytes(dim_, dtype_);
  if (std::fwrite(data, 1, static_cast<size_t>(bytes), f_) != bytes) {
    err = "short write";
    return false;
  }
  rows_ += n_rows;
  return true;
}

bool PleStoreWriter::Close(std::string& err) {
  if (closed_) return true;
  if (!f_) { err = "not open"; return false; }

  PleStoreHeader hdr{};
  hdr.magic = kPleStoreMagic;
  hdr.version = kPleStoreVersion;
  hdr.dim = dim_;
  hdr.dtype = dtype_;
  hdr.rows = rows_;
  hdr.data_offset = AlignUp(sizeof(PleStoreHeader), kN22PageSize);

  if (_fseeki64(f_, 0, SEEK_SET) != 0) { err = "seek failed"; return false; }
  if (std::fwrite(&hdr, 1, sizeof(hdr), f_) != sizeof(hdr)) { err = "header rewrite failed"; return false; }
  std::fflush(f_);
  std::fclose(f_);
  f_ = nullptr;
  closed_ = true;
  std::printf("[pler] %s: %llu rows, %.3f GB payload\n", path_.c_str(),
              static_cast<unsigned long long>(rows_),
              static_cast<double>(rows_ * PleRowBytes(dim_, dtype_)) / 1e9);
  return true;
}

// ---------------------------------------------------------------- reader
PleStoreReader::~PleStoreReader() {
  Close();
}

PleStoreReader::PleStoreReader(PleStoreReader&& other) noexcept
    : path_(std::move(other.path_)),
      f_(other.f_),
      header_(other.header_),
      file_size_(other.file_size_) {
  other.f_ = nullptr;
  other.header_ = {};
  other.file_size_ = 0;
}

PleStoreReader& PleStoreReader::operator=(PleStoreReader&& other) noexcept {
  if (this != &other) {
    Close();
    path_ = std::move(other.path_);
    f_ = other.f_;
    header_ = other.header_;
    file_size_ = other.file_size_;
    other.f_ = nullptr;
    other.header_ = {};
    other.file_size_ = 0;
  }
  return *this;
}

void PleStoreReader::Close() {
  if (f_) {
    std::fclose(f_);
    f_ = nullptr;
  }
}

bool PleStoreReader::Open(const std::string& path, std::string& err) {
  Close();
  path_ = path;
  if (fopen_s(&f_, path.c_str(), "rb") != 0 || !f_) {
    f_ = nullptr;
    err = "cannot open " + path;
    return false;
  }
  // 64-bit seek: a 102 GB table is far past the 2 GB a 32-bit long can address.
  if (_fseeki64(f_, 0, SEEK_END) != 0) {
    Close();
    err = "seek to end failed (file too large for the current path?)";
    return false;
  }
  file_size_ = static_cast<uint64_t>(_ftelli64(f_));
  if (_fseeki64(f_, 0, SEEK_SET) != 0) {
    Close();
    err = "seek to start failed";
    return false;
  }
  const bool read_ok = std::fread(&header_, 1, sizeof(header_), f_) == sizeof(header_);
  if (!read_ok) { Close(); err = "truncated header"; return false; }

  if (header_.magic != kPleStoreMagic || header_.version != kPleStoreVersion) {
    Close();
    err = "bad magic/version";
    return false;
  }
  if (!ValidDtype(header_.dtype) || header_.dim == 0) { Close(); err = "bad dtype/dim"; return false; }
  const uint64_t need = header_.data_offset + header_.rows * PleRowBytes(header_.dim, header_.dtype);
  if (header_.data_offset < sizeof(PleStoreHeader) || need > file_size_) {
    Close();
    err = "store truncated: header declares more rows than the file holds";
    return false;
  }
  return true;
}

bool PleStoreReader::ReadRows(uint64_t first_row, uint64_t n_rows, void* out,
                              std::string& err) const {
  if (n_rows == 0) return true;
  if (!f_) { err = "PleStoreReader not open"; return false; }
  if (first_row > header_.rows || n_rows > header_.rows - first_row) {
    err = "row range outside the store";
    return false;
  }
  const uint64_t off = header_.data_offset + first_row * RowBytes();
  if (_fseeki64(f_, static_cast<__int64>(off), SEEK_SET) != 0) {
    err = "seek failed";
    return false;
  }
  const size_t want = static_cast<size_t>(n_rows * RowBytes());
  const size_t got = std::fread(out, 1, want, f_);
  if (got != want) { err = "short read"; return false; }
  return true;
}

bool PleStoreReader::Gather(const uint64_t* rows, uint32_t count, void* out,
                            std::string& err) const {
  auto* dst = static_cast<uint8_t*>(out);
  const uint64_t rb = RowBytes();
  for (uint32_t i = 0; i < count; ++i) {
    if (!ReadRow(rows[i], dst + static_cast<size_t>(i) * rb, err)) return false;
  }
  return true;
}

}  // namespace tmade
