#include "pack/n22_pack.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace tmade {

uint16_t F32ToF16(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, 4);
  uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = bits & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x800000u) >> (1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);  // clamp to max finite FP16
  uint32_t round_mant = mant + 0x1000u;
  if (round_mant & 0x800000u) {
    round_mant = 0;
    ++exp;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (round_mant >> 13));
}

float F16ToF32(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 1;
      while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
      mant &= 0x3FFu;
      bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, 4);
  return out;
}

float Bf16ToF32(uint16_t b) {
  uint32_t bits = static_cast<uint32_t>(b) << 16;
  float out = 0.0f;
  std::memcpy(&out, &bits, 4);
  return out;
}

QuantizedTensor QuantizeMatrix(const std::string& name, const float* data,
                               uint32_t rows, uint32_t cols, QuantType q) {
  return QuantizeMatrixEx(name, data, rows, cols, q, ScaleSearchOptions{});
}

QuantizedTensor PackRawI64(const std::string& name, const int64_t* data, uint32_t rows,
                           uint32_t cols) {
  QuantizedTensor qt;
  qt.name = name;
  qt.rows = rows;
  qt.cols = cols;
  qt.quant_type = QuantType::I64;
  ComputeSoaLayout(rows, cols, QuantType::I64, qt.weights_bytes, qt.scales_offset, qt.scales_bytes,
                   qt.total_record_bytes);
  qt.payload.assign(static_cast<size_t>(qt.total_record_bytes), 0u);
  const size_t nbytes = static_cast<size_t>(rows) * static_cast<size_t>(cols) * sizeof(int64_t);
  if (nbytes > 0) std::memcpy(qt.payload.data(), data, nbytes);
  return qt;
}

QuantizedTensor QuantizeMatrixEx(const std::string& name, const float* data, uint32_t rows,
                                 uint32_t cols, QuantType q, const ScaleSearchOptions& opt) {
  QuantizedTensor qt;
  qt.name = name;
  qt.rows = rows;
  qt.cols = cols;
  qt.quant_type = q;
  ComputeSoaLayout(rows, cols, q, qt.weights_bytes, qt.scales_offset, qt.scales_bytes, qt.total_record_bytes);
  qt.payload.assign(static_cast<size_t>(qt.total_record_bytes), 0u);

  if (q == QuantType::I64) {
    // Call PackRawI64 for int64 tensors; never cast through float.
    return qt;
  }

  if (q == QuantType::F32) {
    std::memcpy(qt.payload.data(), data, static_cast<size_t>(rows) * cols * sizeof(float));
    return qt;
  }

  uint32_t groups_per_row = cols / 32u;
  uint64_t total_groups = static_cast<uint64_t>(rows) * groups_per_row;
  uint8_t* w_dst = qt.payload.data();
  uint16_t* s_dst = reinterpret_cast<uint16_t*>(qt.payload.data() + qt.scales_offset);

  for (uint64_t g = 0; g < total_groups; ++g) {
    const float* blk = data + g * 32ull;
    float max_pos = 0.0f;
    float min_neg = 0.0f;
    for (int k = 0; k < 32; ++k) {
      max_pos = std::max(max_pos, blk[k]);
      min_neg = std::min(min_neg, blk[k]);
    }
    float raw_scale = 0.0f;
    if (q == QuantType::Q8_G32) {
      raw_scale = std::max(max_pos, -min_neg) / 127.0f;
    } else if (q == QuantType::Q4_G32) {
      raw_scale = std::max(max_pos / 7.0f, -min_neg / 8.0f);
    } else {
      raw_scale = std::max(max_pos / 3.0f, -min_neg / 4.0f);
    }

    uint16_t hs = 0u;
    float sc = 0.0f;
    if (q == QuantType::Q8_G32) {
      hs = (raw_scale > 0.0f) ? F32ToF16(raw_scale) : 0u;
      sc = F16ToF32(hs);
    } else if (raw_scale > 0.0f && !opt.enabled) {
      // Search disabled: use the min/max scale directly. Leaving the scale at
      // zero here would silently quantise the whole tensor to zeros.
      hs = F32ToF16(raw_scale);
      sc = F16ToF32(hs);
    } else if (raw_scale > 0.0f && opt.enabled) {
      constexpr float kDefaultAlphas[7] = {0.68f, 0.74f, 0.80f, 0.86f, 0.92f, 0.96f, 1.00f};
      const bool custom = (opt.alphas != nullptr && opt.n_alphas > 0);
      const float* alphas = custom ? opt.alphas : kDefaultAlphas;
      const int n_alphas = custom ? opt.n_alphas : 7;
      const int lo = (q == QuantType::Q4_G32) ? -8 : -4;
      const int hi = (q == QuantType::Q4_G32) ? 7 : 3;
      double best_err = 1e300;
      uint16_t best_hs = F32ToF16(raw_scale);
      float best_sc = F16ToF32(best_hs);
      for (int a = 0; a < n_alphas; ++a) {
        const float alpha = alphas[a];
        uint16_t cand_hs = F32ToF16(raw_scale * alpha);
        float cand_sc = F16ToF32(cand_hs);
        if (cand_sc <= 0.0f) continue;
        float cand_inv = 1.0f / cand_sc;
        double err_sum = 0.0;
        for (int k = 0; k < 32; ++k) {
          int qi = static_cast<int>(std::lrintf(blk[k] * cand_inv));
          qi = std::clamp(qi, lo, hi);
          double d = static_cast<double>(qi) * cand_sc - static_cast<double>(blk[k]);
          err_sum += d * d;
        }
        if (err_sum < best_err) {
          best_err = err_sum;
          best_hs = cand_hs;
          best_sc = cand_sc;
        }
      }
      hs = best_hs;
      sc = best_sc;
    }
    s_dst[g] = hs;
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    if (q == QuantType::Q8_G32) {
      int8_t* dst = reinterpret_cast<int8_t*>(w_dst + g * 32ull);
      for (int k = 0; k < 32; ++k) {
        int qi = static_cast<int>(std::lrintf(blk[k] * inv_sc));
        dst[k] = static_cast<int8_t>(std::clamp(qi, -127, 127));
      }
    } else if (q == QuantType::Q4_G32) {
      uint32_t* dst = reinterpret_cast<uint32_t*>(w_dst + g * 16ull);
      for (int w = 0; w < 4; ++w) {
        uint32_t word = 0;
        for (int j = 0; j < 8; ++j) {
          int qi = static_cast<int>(std::lrintf(blk[w * 8 + j] * inv_sc));
          uint32_t u = static_cast<uint32_t>(std::clamp(qi, -8, 7) + 8);
          word |= (u << (j * 4));
        }
        dst[w] = word;
      }
    } else {  // Q3_G32
      uint32_t* dst = reinterpret_cast<uint32_t*>(w_dst + g * 12ull);
      uint32_t u0 = 0, u1 = 0, u2 = 0;
      for (int k = 0; k < 32; ++k) {
        int qi = static_cast<int>(std::lrintf(blk[k] * inv_sc));
        uint32_t u = static_cast<uint32_t>(std::clamp(qi, -4, 3) + 4);
        if (k < 16) u0 |= ((u & 3u) << (k * 2));
        else u1 |= ((u & 3u) << ((k - 16) * 2));
        u2 |= (((u >> 2) & 1u) << k);
      }
      dst[0] = u0;
      dst[1] = u1;
      dst[2] = u2;
    }
  }
  return qt;
}

std::vector<float> DequantizeMatrix(const QuantizedTensor& qt) {
  if (qt.quant_type == QuantType::I64) return {};
  std::vector<float> out(static_cast<size_t>(qt.rows) * qt.cols, 0.0f);
  if (qt.quant_type == QuantType::F32) {
    std::memcpy(out.data(), qt.payload.data(), out.size() * sizeof(float));
    return out;
  }
  uint32_t groups_per_row = qt.cols / 32u;
  uint64_t total_groups = static_cast<uint64_t>(qt.rows) * groups_per_row;
  const uint8_t* w_src = qt.payload.data();
  const uint16_t* s_src = reinterpret_cast<const uint16_t*>(qt.payload.data() + qt.scales_offset);

  for (uint64_t g = 0; g < total_groups; ++g) {
    float sc = F16ToF32(s_src[g]);
    float* dst = out.data() + g * 32ull;
    if (qt.quant_type == QuantType::Q8_G32) {
      const int8_t* src = reinterpret_cast<const int8_t*>(w_src + g * 32ull);
      for (int k = 0; k < 32; ++k) dst[k] = static_cast<float>(src[k]) * sc;
    } else if (qt.quant_type == QuantType::Q4_G32) {
      const uint32_t* src = reinterpret_cast<const uint32_t*>(w_src + g * 16ull);
      for (int w = 0; w < 4; ++w) {
        uint32_t word = src[w];
        for (int j = 0; j < 8; ++j) {
          float q = static_cast<float>((word >> (j * 4)) & 0xFu) - 8.0f;
          dst[w * 8 + j] = q * sc;
        }
      }
    } else {
      const uint32_t* src = reinterpret_cast<const uint32_t*>(w_src + g * 12ull);
      uint32_t u0 = src[0], u1 = src[1], u2 = src[2];
      for (int k = 0; k < 32; ++k) {
        uint32_t lo = (k < 16) ? ((u0 >> (k * 2)) & 3u) : ((u1 >> ((k - 16) * 2)) & 3u);
        uint32_t hi = (u2 >> k) & 1u;
        float q = static_cast<float>(lo | (hi << 2)) - 4.0f;
        dst[k] = q * sc;
      }
    }
  }
  return out;
}

bool WriteN22File(const std::string& path, const std::string& spec_sha256,
                  const std::vector<QuantizedTensor>& tensors, std::string& err,
                  uint32_t flags) {
  uint64_t toc_bytes = static_cast<uint64_t>(tensors.size()) * sizeof(N22RecordEntry);
  uint64_t data_offset = AlignUp(kN22PageSize + toc_bytes, kN22PageSize);

  N22FileHeader hdr{};
  hdr.magic = kN22Magic;
  hdr.version = kN22Version;
  hdr.num_records = static_cast<uint32_t>(tensors.size());
  std::memcpy(hdr.spec_sha256, spec_sha256.data(), std::min<size_t>(64, spec_sha256.size()));
  hdr.toc_offset = kN22PageSize;
  hdr.toc_bytes = toc_bytes;
  hdr.data_offset = data_offset;
  hdr.reserved0 = flags;

  std::vector<N22RecordEntry> entries(tensors.size());
  uint64_t cursor = data_offset;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    auto& e = entries[i];
    std::memset(&e, 0, sizeof e);
    if (t.name.size() >= sizeof(e.name)) {
      err = "Tensor name too long for .n22 record: " + t.name;
      return false;
    }
    std::memcpy(e.name, t.name.data(), t.name.size());
    e.rows = t.rows;
    e.cols = t.cols;
    e.quant_type = static_cast<uint8_t>(t.quant_type);
    e.file_offset = cursor;
    e.record_bytes = t.total_record_bytes;
    e.weights_bytes = t.weights_bytes;
    e.scales_offset = t.scales_offset;
    e.scales_bytes = t.scales_bytes;
    e.fnv1a_64 = Fnv1a64(t.payload.data(), t.payload.size());
    cursor += t.total_record_bytes;
  }

  std::ofstream ofs(path, std::ios::binary);
  if (!ofs) { err = "Failed to open output .n22: " + path; return false; }

  std::vector<uint8_t> page0(kN22PageSize, 0u);
  std::memcpy(page0.data(), &hdr, sizeof hdr);
  ofs.write(reinterpret_cast<const char*>(page0.data()), static_cast<std::streamsize>(page0.size()));
  ofs.write(reinterpret_cast<const char*>(entries.data()), static_cast<std::streamsize>(toc_bytes));

  uint64_t written = kN22PageSize + toc_bytes;
  if (data_offset > written) {
    std::vector<uint8_t> pad(static_cast<size_t>(data_offset - written), 0u);
    ofs.write(reinterpret_cast<const char*>(pad.data()), static_cast<std::streamsize>(pad.size()));
  }
  for (const auto& t : tensors) {
    ofs.write(reinterpret_cast<const char*>(t.payload.data()), static_cast<std::streamsize>(t.payload.size()));
  }
  if (!ofs) { err = "Write error on .n22: " + path; return false; }
  return true;
}

const N22RecordEntry* N22LoadedFile::Find(const std::string& name) const {
  auto it = index_by_name.find(name);
  return (it == index_by_name.end()) ? nullptr : &entries[it->second];
}
const uint8_t* N22LoadedFile::WeightsPtr(const N22RecordEntry& e) const {
  return blob.data() + e.file_offset;
}
const uint16_t* N22LoadedFile::ScalesPtr(const N22RecordEntry& e) const {
  return reinterpret_cast<const uint16_t*>(blob.data() + e.file_offset + e.scales_offset);
}

// ---------------------------------------------------------------- N22Blob
namespace {

std::wstring Widen(const std::string& s) {
  if (s.empty()) return std::wstring();
  const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), nullptr, 0);
  std::wstring w(static_cast<size_t>(n > 0 ? n : 0), L'\0');
  if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), w.data(), n);
  return w;
}

}  // namespace

N22Blob::~N22Blob() { clear(); }

N22Blob::N22Blob(N22Blob&& o) noexcept { *this = std::move(o); }

N22Blob& N22Blob::operator=(N22Blob&& o) noexcept {
  if (this == &o) return *this;
  clear();
  owned_ = std::move(o.owned_);
  file_ = o.file_;
  map_ = o.map_;
  view_ = o.view_;
  size_ = o.size_;
  data_ = view_ ? o.data_ : owned_.data();
  if (!view_ && owned_.empty()) data_ = nullptr;
  o.file_ = nullptr;
  o.map_ = nullptr;
  o.view_ = nullptr;
  o.data_ = nullptr;
  o.size_ = 0;
  return *this;
}

void N22Blob::clear() {
  if (view_) {
    UnmapViewOfFile(view_);
    view_ = nullptr;
  }
  if (map_) {
    CloseHandle(static_cast<HANDLE>(map_));
    map_ = nullptr;
  }
  if (file_) {
    CloseHandle(static_cast<HANDLE>(file_));
    file_ = nullptr;
  }
  std::vector<uint8_t>().swap(owned_);
  data_ = nullptr;
  size_ = 0;
}

bool N22Blob::Read(const std::string& path, std::string& err) {
  clear();
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    err = "Failed to open .n22: " + path;
    return false;
  }
  const std::streamoff n = ifs.tellg();
  if (n < 0) {
    err = "Failed to size .n22: " + path;
    return false;
  }
  ifs.seekg(0);
  owned_.resize(static_cast<size_t>(n));
  if (n > 0 && !ifs.read(reinterpret_cast<char*>(owned_.data()),
                         static_cast<std::streamsize>(n))) {
    err = "Failed to read .n22: " + path;
    return false;
  }
  data_ = owned_.data();
  size_ = owned_.size();
  return true;
}

bool N22Blob::Map(const std::string& path, std::string& err) {
  clear();
  const std::wstring wpath = Widen(path);
  HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ,
                         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                         OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (h == INVALID_HANDLE_VALUE) {
    err = "cannot open for mapping: " + path;
    return false;
  }
  LARGE_INTEGER sz{};
  if (!GetFileSizeEx(h, &sz) || sz.QuadPart <= 0) {
    CloseHandle(h);
    err = "empty or unsizeable file: " + path;
    return false;
  }
  HANDLE m = CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!m) {
    CloseHandle(h);
    err = "CreateFileMapping failed: " + path;
    return false;
  }
  void* base = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
  if (!base) {
    CloseHandle(m);
    CloseHandle(h);
    err = "MapViewOfFile failed: " + path;
    return false;
  }
  file_ = h;
  map_ = m;
  view_ = base;
  data_ = static_cast<const uint8_t*>(base);
  size_ = static_cast<size_t>(sz.QuadPart);
  return true;
}

// ---------------------------------------------------------------- shared validation
namespace {

// Validates header, TOC and record bounds against out.blob. verify_hashes is optional on
// the mapped path: hashing every record would touch every page and defeat the purpose.
bool ValidateN22(N22LoadedFile& out, const std::string& path, std::string& err,
                 bool require_complete, bool verify_hashes) {
  const size_t sz = out.blob.size();
  if (sz < sizeof(N22FileHeader)) {
    err = "Truncated .n22 header";
    return false;
  }
  std::memcpy(&out.header, out.blob.data(), sizeof(N22FileHeader));
  if (out.header.magic != kN22Magic || out.header.version != kN22Version) {
    err = "Invalid .n22 magic/version";
    return false;
  }
  if (require_complete && (out.header.reserved0 & kN22FlagComplete) == 0u) {
    err = "refusing to load partial .n22 (kN22FlagComplete not set): " + path;
    return false;
  }
  // The TOC must lie inside the file and describe exactly as many records as the header
  // claims. Both checks run before the resize, so a corrupt record count cannot drive a
  // huge allocation, and a TOC pointing past the end cannot be read from outside the file.
  {
    const uint64_t entry_sz = sizeof(N22RecordEntry);
    const uint64_t toc_off = out.header.toc_offset;
    const uint64_t toc_len = out.header.toc_bytes;
    if (toc_off < sizeof(N22FileHeader) || toc_off > sz || toc_len > sz - toc_off) {
      err = "TOC outside the file: offset " + std::to_string(toc_off) + " + " +
            std::to_string(toc_len) + " bytes, file is " + std::to_string(sz);
      return false;
    }
    if (static_cast<uint64_t>(out.header.num_records) * entry_sz != toc_len) {
      err = "TOC size " + std::to_string(toc_len) + " does not match " +
            std::to_string(out.header.num_records) + " records of " + std::to_string(entry_sz);
      return false;
    }
  }
  out.entries.resize(out.header.num_records);
  if (out.header.toc_bytes > 0) {
    std::memcpy(out.entries.data(), out.blob.data() + out.header.toc_offset,
                static_cast<size_t>(out.header.toc_bytes));
  }
  out.index_by_name.clear();
  for (size_t i = 0; i < out.entries.size(); ++i) {
    const auto& e = out.entries[i];
    // Overflow-safe: file_offset + record_bytes can wrap on a corrupt entry.
    if (e.file_offset < out.header.data_offset || e.file_offset > sz ||
        e.record_bytes > sz - e.file_offset) {
      err = "Record out of bounds";
      return false;
    }
    if (verify_hashes) {
      const uint64_t h = Fnv1a64(out.blob.data() + e.file_offset,
                                 static_cast<size_t>(e.record_bytes));
      if (h != e.fnv1a_64) {
        err = std::string("Hash mismatch on ") + e.name;
        return false;
      }
    }
    out.index_by_name.emplace(std::string(e.name), i);
  }
  return true;
}

}  // namespace

bool LoadN22File(const std::string& path, N22LoadedFile& out, std::string& err,
                 uint64_t max_bytes, bool require_complete) {
  out = N22LoadedFile{};
  {
    std::ifstream probe(path, std::ios::binary | std::ios::ate);
    if (!probe) {
      err = "Failed to open .n22: " + path;
      return false;
    }
    const std::streamoff n = probe.tellg();
    if (n > 0 && static_cast<uint64_t>(n) > max_bytes) {
      err = "refusing to load " + std::to_string(n) + " bytes (limit " +
            std::to_string(max_bytes) + "); use MapN22File or N22FileReader for large stores";
      return false;
    }
  }
  if (!out.blob.Read(path, err)) return false;
  if (!ValidateN22(out, path, err, require_complete, true)) {
    out.blob.clear();
    return false;
  }
  return true;
}

bool MapN22File(const std::string& path, N22LoadedFile& out, std::string& err,
                bool require_complete, bool verify_hashes) {
  out = N22LoadedFile{};
  if (!out.blob.Map(path, err)) return false;
  if (!ValidateN22(out, path, err, require_complete, verify_hashes)) {
    out.blob.clear();
    return false;
  }
  return true;
}

}  // namespace tmade
