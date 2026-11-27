// Taylormade — safetensors reader implementation.
//
// Deliberately dependency-free: a small recursive-descent JSON reader walks the
// header, and tensor payloads are pulled with a seek on demand. Only the subset
// of JSON that safetensors emits is supported (objects, strings, arrays of
// numbers, nested objects) and anything unexpected is a hard error rather than
// a silent skip.

#include "io/safetensors.h"

#include "pack/n22_pack.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>

namespace tmade {
namespace {

// ---------------------------------------------------------------- JSON subset
struct JsonValue {
  enum class Kind { Null, Str, Num, Arr, Obj } kind = Kind::Null;
  std::string str;
  double num = 0.0;
  std::vector<JsonValue> arr;
  std::vector<std::pair<std::string, JsonValue>> obj;

  const JsonValue* Get(const std::string& key) const {
    for (const auto& kv : obj) {
      if (kv.first == key) return &kv.second;
    }
    return nullptr;
  }
};

class JsonReader {
 public:
  JsonReader(const char* p, size_t n) : p_(p), n_(n) {}

  bool Parse(JsonValue& out, std::string& err) {
    SkipWs();
    if (!ParseValue(out, 0)) {
      err = err_.empty() ? "malformed JSON" : err_;
      return false;
    }
    SkipWs();
    if (i_ != n_) {
      err = "trailing bytes after JSON value";
      return false;
    }
    return true;
  }

 private:
  static constexpr int kMaxDepth = 64;

  void SkipWs() {
    while (i_ < n_ && (p_[i_] == ' ' || p_[i_] == '\t' || p_[i_] == '\n' || p_[i_] == '\r')) ++i_;
  }

  bool Fail(const char* msg) {
    if (err_.empty()) {
      char buf[128];
      std::snprintf(buf, sizeof(buf), "%s at byte %zu", msg, i_);
      err_ = buf;
    }
    return false;
  }

  bool Literal(const char* lit) {
    size_t len = std::strlen(lit);
    if (i_ + len > n_ || std::memcmp(p_ + i_, lit, len) != 0) return Fail("bad literal");
    i_ += len;
    return true;
  }

  bool ParseString(std::string& out) {
    if (i_ >= n_ || p_[i_] != '"') return Fail("expected string");
    ++i_;
    out.clear();
    while (i_ < n_) {
      char c = p_[i_++];
      if (c == '"') return true;
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (i_ >= n_) return Fail("unterminated escape");
      char e = p_[i_++];
      switch (e) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          if (i_ + 4 > n_) return Fail("short \\u escape");
          uint32_t cp = 0;
          for (int k = 0; k < 4; ++k) {
            char h = p_[i_++];
            cp <<= 4;
            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
            else return Fail("bad hex in \\u escape");
          }
          // Tensor names are ASCII in practice; encode non-ASCII as UTF-8 anyway.
          if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
          } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
          } else {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
          }
          break;
        }
        default: return Fail("unknown escape");
      }
    }
    return Fail("unterminated string");
  }

  bool ParseNumber(double& out) {
    size_t start = i_;
    if (i_ < n_ && (p_[i_] == '-' || p_[i_] == '+')) ++i_;
    bool digits = false;
    while (i_ < n_ && ((p_[i_] >= '0' && p_[i_] <= '9') || p_[i_] == '.' || p_[i_] == 'e' ||
                       p_[i_] == 'E' || p_[i_] == '+' || p_[i_] == '-')) {
      if (p_[i_] >= '0' && p_[i_] <= '9') digits = true;
      ++i_;
    }
    if (!digits) return Fail("bad number");
    std::string literal(p_ + start, i_ - start);
    out = std::strtod(literal.c_str(), nullptr);
    return true;
  }

  bool ParseValue(JsonValue& out, int depth) {
    if (depth > kMaxDepth) return Fail("JSON nesting too deep");
    SkipWs();
    if (i_ >= n_) return Fail("unexpected end of JSON");
    char c = p_[i_];
    if (c == '"') {
      out.kind = JsonValue::Kind::Str;
      return ParseString(out.str);
    }
    if (c == '{') {
      out.kind = JsonValue::Kind::Obj;
      ++i_;
      SkipWs();
      if (i_ < n_ && p_[i_] == '}') { ++i_; return true; }
      while (true) {
        SkipWs();
        std::string key;
        if (!ParseString(key)) return false;
        SkipWs();
        if (i_ >= n_ || p_[i_] != ':') return Fail("expected ':'");
        ++i_;
        JsonValue v;
        if (!ParseValue(v, depth + 1)) return false;
        out.obj.emplace_back(std::move(key), std::move(v));
        SkipWs();
        if (i_ < n_ && p_[i_] == ',') { ++i_; continue; }
        if (i_ < n_ && p_[i_] == '}') { ++i_; return true; }
        return Fail("expected ',' or '}'");
      }
    }
    if (c == '[') {
      out.kind = JsonValue::Kind::Arr;
      ++i_;
      SkipWs();
      if (i_ < n_ && p_[i_] == ']') { ++i_; return true; }
      while (true) {
        JsonValue v;
        if (!ParseValue(v, depth + 1)) return false;
        out.arr.push_back(std::move(v));
        SkipWs();
        if (i_ < n_ && p_[i_] == ',') { ++i_; continue; }
        if (i_ < n_ && p_[i_] == ']') { ++i_; return true; }
        return Fail("expected ',' or ']'");
      }
    }
    if (c == 't') { out.kind = JsonValue::Kind::Num; out.num = 1.0; return Literal("true"); }
    if (c == 'f') { out.kind = JsonValue::Kind::Num; out.num = 0.0; return Literal("false"); }
    if (c == 'n') { out.kind = JsonValue::Kind::Null; return Literal("null"); }
    out.kind = JsonValue::Kind::Num;
    return ParseNumber(out.num);
  }

  const char* p_ = nullptr;
  size_t n_ = 0;
  size_t i_ = 0;
  std::string err_;
};

// ---------------------------------------------------------------- BF16 / F16
float HalfToF32(uint16_t h) {
  uint32_t sign = (h >> 15) & 1u;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign << 31;
    } else {
      // subnormal half -> normalize into float
      int e = -1;
      uint32_t m = mant;
      do {
        ++e;
        m <<= 1;
      } while ((m & 0x400u) == 0);
      bits = (sign << 31) | (static_cast<uint32_t>(127 - 15 - e) << 23) | ((m & 0x3FFu) << 13);
    }
  } else if (exp == 0x1F) {
    bits = (sign << 31) | 0x7F800000u | (mant << 13);
  } else {
    bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

}  // namespace

// ---------------------------------------------------------------- StTensor
void StTensor::RowsCols(uint32_t& rows, uint32_t& cols) const {
  if (shape.empty()) { rows = 1; cols = 0; return; }
  if (shape.size() == 1) { rows = 1; cols = static_cast<uint32_t>(shape[0]); return; }
  rows = static_cast<uint32_t>(shape[0]);
  uint64_t rest = 1;
  for (size_t i = 1; i < shape.size(); ++i) rest *= shape[i];
  cols = static_cast<uint32_t>(rest);
}

// ---------------------------------------------------------------- dtype
const char* SafetensorsFile::DtypeName(StDtype d) {
  switch (d) {
    case StDtype::F64: return "F64";
    case StDtype::F32: return "F32";
    case StDtype::F16: return "F16";
    case StDtype::Bf16: return "BF16";
    case StDtype::I64: return "I64";
    case StDtype::I32: return "I32";
    case StDtype::I16: return "I16";
    case StDtype::I8: return "I8";
    case StDtype::U8: return "U8";
    case StDtype::Bool: return "BOOL";
    case StDtype::F8E4M3: return "F8_E4M3";
    case StDtype::F8E5M2: return "F8_E5M2";
    default: return "UNKNOWN";
  }
}

StDtype SafetensorsFile::ParseDtype(const std::string& s) {
  if (s == "F64") return StDtype::F64;
  if (s == "F32") return StDtype::F32;
  if (s == "F16") return StDtype::F16;
  if (s == "BF16") return StDtype::Bf16;
  if (s == "I64") return StDtype::I64;
  if (s == "I32") return StDtype::I32;
  if (s == "I16") return StDtype::I16;
  if (s == "I8") return StDtype::I8;
  if (s == "U8") return StDtype::U8;
  if (s == "BOOL") return StDtype::Bool;
  if (s == "F8_E4M3") return StDtype::F8E4M3;
  if (s == "F8_E5M2") return StDtype::F8E5M2;
  return StDtype::Unknown;
}

size_t SafetensorsFile::DtypeSize(StDtype d) {
  switch (d) {
    case StDtype::F64: return 8;
    case StDtype::F32: return 4;
    case StDtype::F16: return 2;
    case StDtype::Bf16: return 2;
    case StDtype::I64: return 8;
    case StDtype::I32: return 4;
    case StDtype::I16: return 2;
    case StDtype::I8: return 1;
    case StDtype::U8: return 1;
    case StDtype::Bool: return 1;
    case StDtype::F8E4M3: return 1;
    case StDtype::F8E5M2: return 1;
    default: return 0;
  }
}

// ---------------------------------------------------------------- Open
bool SafetensorsFile::Open(const std::string& path, std::string& err) {
  path_ = path;
  tensors_.clear();
  index_.clear();
  header_bytes_ = 0;
  data_start_ = 0;
  file_size_ = 0;

  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) { err = "cannot open " + path; return false; }
  file_size_ = static_cast<uint64_t>(ifs.tellg());
  if (file_size_ < 9) { err = "file too small to be safetensors: " + path; return false; }

  ifs.seekg(0, std::ios::beg);
  uint8_t len_le[8];
  if (!ifs.read(reinterpret_cast<char*>(len_le), 8)) { err = "cannot read header length"; return false; }
  uint64_t hlen = 0;
  for (int i = 7; i >= 0; --i) hlen = (hlen << 8) | len_le[i];
  if (hlen == 0 || hlen + 8 > file_size_) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "implausible header length %llu for %llu-byte file",
                  static_cast<unsigned long long>(hlen),
                  static_cast<unsigned long long>(file_size_));
    err = buf;
    return false;
  }

  std::vector<char> hdr(static_cast<size_t>(hlen));
  if (!ifs.read(hdr.data(), static_cast<std::streamsize>(hlen))) {
    err = "cannot read header JSON";
    return false;
  }

  JsonValue root;
  JsonReader jr(hdr.data(), hdr.size());
  if (!jr.Parse(root, err)) return false;
  if (root.kind != JsonValue::Kind::Obj) { err = "header JSON is not an object"; return false; }

  header_bytes_ = hlen;
  data_start_ = 8 + hlen;
  const uint64_t payload = file_size_ - data_start_;

  for (const auto& kv : root.obj) {
    if (kv.first == "__metadata__") continue;
    const JsonValue& v = kv.second;
    if (v.kind != JsonValue::Kind::Obj) { err = "tensor entry is not an object: " + kv.first; return false; }

    const JsonValue* dt = v.Get("dtype");
    const JsonValue* sh = v.Get("shape");
    const JsonValue* off = v.Get("data_offsets");
    if (!dt || dt->kind != JsonValue::Kind::Str) { err = "missing dtype: " + kv.first; return false; }
    if (!sh || sh->kind != JsonValue::Kind::Arr) { err = "missing shape: " + kv.first; return false; }
    if (!off || off->kind != JsonValue::Kind::Arr || off->arr.size() != 2) {
      err = "bad data_offsets: " + kv.first;
      return false;
    }

    StTensor t;
    t.name = kv.first;
    t.dtype_str = dt->str;
    t.dtype = ParseDtype(dt->str);
    if (t.dtype == StDtype::Unknown) { err = "unsupported dtype '" + dt->str + "' in " + kv.first; return false; }
    for (const auto& d : sh->arr) {
      if (d.kind != JsonValue::Kind::Num || d.num < 0.0) { err = "bad shape dim: " + kv.first; return false; }
      t.shape.push_back(static_cast<uint64_t>(d.num));
    }
    t.begin = static_cast<uint64_t>(off->arr[0].num);
    t.end = static_cast<uint64_t>(off->arr[1].num);
    if (t.end < t.begin || t.end > payload) {
      char buf[160];
      std::snprintf(buf, sizeof(buf), "data_offsets outside payload in %s", kv.first.c_str());
      err = buf;
      return false;
    }
    t.nbytes = t.end - t.begin;
    t.numel = 1;
    for (uint64_t d : t.shape) t.numel *= d;

    const uint64_t implied = t.numel * DtypeSize(t.dtype);
    if (implied != t.nbytes) {
      char buf[200];
      std::snprintf(buf, sizeof(buf), "size mismatch in %s: shape implies %llu bytes, offsets span %llu",
                    kv.first.c_str(), static_cast<unsigned long long>(implied),
                    static_cast<unsigned long long>(t.nbytes));
      err = buf;
      return false;
    }

    index_[t.name] = tensors_.size();
    tensors_.push_back(std::move(t));
  }

  if (tensors_.empty()) { err = "header contains no tensors"; return false; }
  return true;
}

const StTensor* SafetensorsFile::Find(const std::string& name) const {
  auto it = index_.find(name);
  return it == index_.end() ? nullptr : &tensors_[it->second];
}

// ---------------------------------------------------------------- read
bool SafetensorsFile::ReadRaw(const StTensor& t, std::vector<uint8_t>& out, std::string& err) const {
  std::ifstream ifs(path_, std::ios::binary);
  if (!ifs) { err = "cannot open " + path_; return false; }
  ifs.seekg(static_cast<std::streamoff>(data_start_ + t.begin), std::ios::beg);
  if (!ifs) { err = "seek failed for " + t.name; return false; }
  out.resize(static_cast<size_t>(t.nbytes));
  if (t.nbytes && !ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(t.nbytes))) {
    err = "short read for " + t.name;
    return false;
  }
  return true;
}

bool SafetensorsFile::ReadF32(const std::string& name, std::vector<float>& out, std::string& err) const {
  const StTensor* t = Find(name);
  if (!t) { err = "tensor not found: " + name; return false; }
  return ReadTensorF32(*t, out, err);
}

bool SafetensorsFile::ReadTensorF32(const StTensor& t, std::vector<float>& out, std::string& err) const {
  std::vector<uint8_t> raw;
  if (!ReadRaw(t, raw, err)) return false;
  return ConvertToF32(t.dtype, raw.data(), raw.size(), out, err);
}

bool SafetensorsFile::ReadI64(const std::string& name, std::vector<int64_t>& out, std::string& err) const {
  const StTensor* t = Find(name);
  if (!t) { err = "tensor not found: " + name; return false; }
  return ReadTensorI64(*t, out, err);
}

bool SafetensorsFile::ReadTensorI64(const StTensor& t, std::vector<int64_t>& out, std::string& err) const {
  if (t.dtype != StDtype::I64) {
    err = std::string("ReadTensorI64: expected I64 for ") + t.name + ", got " + DtypeName(t.dtype);
    return false;
  }
  std::vector<uint8_t> raw;
  if (!ReadRaw(t, raw, err)) return false;
  if (raw.size() != static_cast<size_t>(t.numel) * sizeof(int64_t)) {
    err = "ReadTensorI64: byte length mismatch for " + t.name;
    return false;
  }
  out.resize(static_cast<size_t>(t.numel));
  if (!out.empty()) std::memcpy(out.data(), raw.data(), raw.size());
  return true;
}

bool SafetensorsFile::ReadRawRange(const StTensor& t, uint64_t byte_offset, uint64_t byte_count,
                                   std::vector<uint8_t>& out, std::string& err) const {
  if (byte_offset > t.nbytes || byte_count > t.nbytes - byte_offset) {
    err = "range outside tensor " + t.name;
    return false;
  }
  std::ifstream ifs(path_, std::ios::binary);
  if (!ifs) { err = "cannot open " + path_; return false; }
  ifs.seekg(static_cast<std::streamoff>(data_start_ + t.begin + byte_offset), std::ios::beg);
  if (!ifs) { err = "seek failed for " + t.name; return false; }
  out.resize(static_cast<size_t>(byte_count));
  if (byte_count &&
      !ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(byte_count))) {
    err = "short range read for " + t.name;
    return false;
  }
  return true;
}

bool SafetensorsFile::ConvertToF32(StDtype dtype, const uint8_t* raw, size_t raw_bytes,
                                   std::vector<float>& out, std::string& err) const {
  const size_t elem = DtypeSize(dtype);
  if (elem == 0 || raw_bytes % elem != 0) {
    err = std::string("ConvertToF32: bad buffer for dtype ") + DtypeName(dtype);
    return false;
  }
  out.resize(raw_bytes / elem);
  const uint8_t* p = raw;
  switch (dtype) {
    case StDtype::Bf16: {
      const uint16_t* s = reinterpret_cast<const uint16_t*>(p);
      for (size_t i = 0; i < out.size(); ++i) out[i] = Bf16ToF32(s[i]);
      break;
    }
    case StDtype::F16: {
      const uint16_t* s = reinterpret_cast<const uint16_t*>(p);
      for (size_t i = 0; i < out.size(); ++i) out[i] = HalfToF32(s[i]);
      break;
    }
    case StDtype::F32: {
      const float* s = reinterpret_cast<const float*>(p);
      std::memcpy(out.data(), s, out.size() * sizeof(float));
      break;
    }
    case StDtype::F64: {
      const double* s = reinterpret_cast<const double*>(p);
      for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<float>(s[i]);
      break;
    }
    case StDtype::I64: {
      err = "ConvertToF32 refuses I64 (lossy); use ReadTensorI64";
      return false;
    }
    case StDtype::I32: {
      const int32_t* s = reinterpret_cast<const int32_t*>(p);
      for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<float>(s[i]);
      break;
    }
    default:
      err = std::string("ConvertToF32: unsupported dtype ") + DtypeName(dtype);
      return false;
  }
  return true;
}

}  // namespace tmade
