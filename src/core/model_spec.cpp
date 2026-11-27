#include "core/model_spec.h"

#include <windows.h>
#include <bcrypt.h>

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <variant>

namespace tmade {

namespace {

struct JsonVal;
using JsonArr = std::vector<JsonVal>;
using JsonObj = std::map<std::string, JsonVal>;
struct JsonVal {
  std::variant<std::nullptr_t, bool, double, std::string, JsonArr, JsonObj> v;
  bool is_obj() const { return std::holds_alternative<JsonObj>(v); }
  bool is_arr() const { return std::holds_alternative<JsonArr>(v); }
  bool is_str() const { return std::holds_alternative<std::string>(v); }
  bool is_num() const { return std::holds_alternative<double>(v); }
  bool is_bool() const { return std::holds_alternative<bool>(v); }
  const JsonObj& obj() const { return std::get<JsonObj>(v); }
  const JsonArr& arr() const { return std::get<JsonArr>(v); }
  const std::string& str() const { return std::get<std::string>(v); }
  double num() const { return std::get<double>(v); }
  bool b() const { return std::get<bool>(v); }
};

class JsonParser {
 public:
  explicit JsonParser(const std::string& s) : s_(s) {}
  bool Parse(JsonVal& out, std::string& err) {
    SkipWs();
    if (!ParseVal(out, err)) return false;
    SkipWs();
    if (pos_ != s_.size()) { err = "Trailing bytes in JSON"; return false; }
    return true;
  }

 private:
  const std::string& s_;
  size_t pos_ = 0;

  void SkipWs() {
    while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
  }
  bool ParseVal(JsonVal& out, std::string& err) {
    SkipWs();
    if (pos_ >= s_.size()) { err = "Unexpected EOF"; return false; }
    char c = s_[pos_];
    if (c == '{') return ParseObj(out, err);
    if (c == '[') return ParseArr(out, err);
    if (c == '"') { std::string str; if (!ParseStr(str, err)) return false; out.v = std::move(str); return true; }
    if (c == 't' && s_.compare(pos_, 4, "true") == 0) { pos_ += 4; out.v = true; return true; }
    if (c == 'f' && s_.compare(pos_, 5, "false") == 0) { pos_ += 5; out.v = false; return true; }
    if (c == 'n' && s_.compare(pos_, 4, "null") == 0) { pos_ += 4; out.v = nullptr; return true; }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return ParseNum(out, err);
    err = std::string("Unexpected char at ") + std::to_string(pos_);
    return false;
  }
  bool ParseStr(std::string& out, std::string& err) {
    if (s_[pos_] != '"') { err = "Expected '\"'"; return false; }
    ++pos_;
    out.clear();
    while (pos_ < s_.size()) {
      char c = s_[pos_++];
      if (c == '"') return true;
      if (c == '\\') {
        if (pos_ >= s_.size()) { err = "Bad escape"; return false; }
        char e = s_[pos_++];
        switch (e) {
          case '"': out += '"'; break;
          case '\\': out += '\\'; break;
          case '/': out += '/'; break;
          case 'n': out += '\n'; break;
          case 'r': out += '\r'; break;
          case 't': out += '\t'; break;
          default: out += e; break;
        }
      } else {
        out += c;
      }
    }
    err = "Unterminated string";
    return false;
  }
  bool ParseNum(JsonVal& out, std::string& err) {
    const char* start = s_.c_str() + pos_;
    char* end = nullptr;
    double val = std::strtod(start, &end);
    if (end == start) { err = "Bad number"; return false; }
    pos_ = static_cast<size_t>(end - s_.c_str());
    out.v = val;
    return true;
  }
  bool ParseArr(JsonVal& out, std::string& err) {
    ++pos_;
    JsonArr arr;
    SkipWs();
    if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; out.v = std::move(arr); return true; }
    while (true) {
      JsonVal elem;
      if (!ParseVal(elem, err)) return false;
      arr.push_back(std::move(elem));
      SkipWs();
      if (pos_ >= s_.size()) { err = "Unterminated array"; return false; }
      if (s_[pos_] == ']') { ++pos_; break; }
      if (s_[pos_] != ',') { err = "Expected ',' in array"; return false; }
      ++pos_;
    }
    out.v = std::move(arr);
    return true;
  }
  bool ParseObj(JsonVal& out, std::string& err) {
    ++pos_;
    JsonObj obj;
    SkipWs();
    if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; out.v = std::move(obj); return true; }
    while (true) {
      SkipWs();
      std::string key;
      if (!ParseStr(key, err)) return false;
      SkipWs();
      if (pos_ >= s_.size() || s_[pos_] != ':') { err = "Expected ':'"; return false; }
      ++pos_;
      JsonVal val;
      if (!ParseVal(val, err)) return false;
      obj.emplace(std::move(key), std::move(val));
      SkipWs();
      if (pos_ >= s_.size()) { err = "Unterminated object"; return false; }
      if (s_[pos_] == '}') { ++pos_; break; }
      if (s_[pos_] != ',') { err = "Expected ',' in object"; return false; }
      ++pos_;
    }
    out.v = std::move(obj);
    return true;
  }
};

bool ReqU32(const JsonObj& o, const char* k, uint32_t& out, std::string& err) {
  auto it = o.find(k);
  if (it == o.end() || !it->second.is_num()) { err = std::string("Missing/invalid u32: ") + k; return false; }
  out = static_cast<uint32_t>(it->second.num());
  return true;
}
bool ReqDbl(const JsonObj& o, const char* k, double& out, std::string& err) {
  auto it = o.find(k);
  if (it == o.end() || !it->second.is_num()) { err = std::string("Missing/invalid num: ") + k; return false; }
  out = it->second.num();
  return true;
}
bool ReqStr(const JsonObj& o, const char* k, std::string& out, std::string& err) {
  auto it = o.find(k);
  if (it == o.end() || !it->second.is_str()) { err = std::string("Missing/invalid str: ") + k; return false; }
  out = it->second.str();
  return true;
}

}  // namespace

std::string ComputeSha256Hex(const void* data, size_t size) {
  BCRYPT_ALG_HANDLE alg = nullptr;
  BCRYPT_HASH_HANDLE hash = nullptr;
  uint8_t digest[32]{};
  if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) == 0) {
    if (BCryptCreateHash(alg, &hash, nullptr, 0, nullptr, 0, 0) == 0) {
      BCryptHashData(hash, static_cast<PUCHAR>(const_cast<void*>(data)), static_cast<ULONG>(size), 0);
      BCryptFinishHash(hash, digest, sizeof digest, 0);
      BCryptDestroyHash(hash);
    }
    BCryptCloseAlgorithmProvider(alg, 0);
  }
  char hex[65]{};
  for (int i = 0; i < 32; ++i) snprintf(hex + i * 2, 3, "%02x", digest[i]);
  return std::string(hex);
}

QuantType ParseQuantType(const std::string& name) {
  if (name == "Q8_G32") return QuantType::Q8_G32;
  if (name == "Q4_G32") return QuantType::Q4_G32;
  if (name == "Q3_G32") return QuantType::Q3_G32;
  if (name == "I64") return QuantType::I64;
  return QuantType::F32;
}

const char* QuantTypeName(QuantType q) {
  switch (q) {
    case QuantType::F32: return "F32";
    case QuantType::Q8_G32: return "Q8_G32";
    case QuantType::Q4_G32: return "Q4_G32";
    case QuantType::Q3_G32: return "Q3_G32";
    case QuantType::I64: return "I64";
  }
  return "UNKNOWN";
}

bool LoadModelSpec(const std::string& path, ModelSpec& out, std::string& err) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) { err = "Failed to open ModelSpec: " + path; return false; }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  std::string raw = oss.str();

  JsonVal root;
  JsonParser parser(raw);
  if (!parser.Parse(root, err) || !root.is_obj()) {
    if (err.empty()) err = "ModelSpec root must be JSON object";
    return false;
  }
  const JsonObj& o = root.obj();
  out = ModelSpec{};
  out.spec_sha256 = ComputeSha256Hex(raw.data(), raw.size());

  double eps = 1e-6;
  if (!ReqStr(o, "model_name", out.model_name, err)) return false;
  if (!ReqStr(o, "model_type", out.model_type, err)) return false;
  if (!ReqU32(o, "hidden_size", out.hidden_size, err)) return false;
  if (!ReqU32(o, "num_hidden_layers", out.num_hidden_layers, err)) return false;
  if (!ReqU32(o, "hc_count", out.hc_count, err)) return false;
  if (!ReqU32(o, "hc_lowrank", out.hc_lowrank, err)) return false;
  if (!ReqDbl(o, "rms_norm_eps", eps, err)) return false;
  out.rms_norm_eps = static_cast<float>(eps);
  if (!ReqU32(o, "vocab_size", out.vocab_size, err)) return false;

  if (!ReqU32(o, "linear_conv_kernel_dim", out.linear_conv_kernel_dim, err)) return false;
  if (!ReqU32(o, "linear_key_head_dim", out.linear_key_head_dim, err)) return false;
  if (!ReqU32(o, "linear_num_key_heads", out.linear_num_key_heads, err)) return false;
  if (!ReqU32(o, "linear_num_value_heads", out.linear_num_value_heads, err)) return false;
  if (!ReqU32(o, "linear_value_head_dim", out.linear_value_head_dim, err)) return false;
  if (!ReqStr(o, "hidden_act", out.hidden_act, err)) return false;
  if (!ReqStr(o, "output_gate_type", out.output_gate_type, err)) return false;

  if (!ReqU32(o, "num_attention_heads", out.num_attention_heads, err)) return false;
  if (!ReqU32(o, "num_key_value_heads", out.num_key_value_heads, err)) return false;
  if (!ReqU32(o, "head_dim", out.head_dim, err)) return false;
  if (!ReqDbl(o, "rope_theta", out.rope_theta, err)) return false;
  if (!ReqDbl(o, "partial_rotary_factor", out.partial_rotary_factor, err)) return false;
  if (!ReqU32(o, "indexer_n_heads", out.indexer_n_heads, err)) return false;
  if (!ReqU32(o, "indexer_kv_heads", out.indexer_kv_heads, err)) return false;
  if (!ReqU32(o, "indexer_head_dim", out.indexer_head_dim, err)) return false;
  if (!ReqU32(o, "indexer_budget", out.indexer_budget, err)) return false;
  if (!ReqU32(o, "indexer_compress_ratio", out.indexer_compress_ratio, err)) return false;

  if (!ReqU32(o, "num_experts", out.num_experts, err)) return false;
  if (!ReqU32(o, "num_experts_per_tok", out.num_experts_per_tok, err)) return false;
  if (!ReqU32(o, "moe_intermediate_size", out.moe_intermediate_size, err)) return false;
  if (!ReqU32(o, "shared_expert_intermediate_size", out.shared_expert_intermediate_size, err)) return false;

  auto it_norm = o.find("norm_topk_prob");
  if (it_norm != o.end() && it_norm->second.is_bool()) out.norm_topk_prob = it_norm->second.b();

  auto it_lt = o.find("layer_types");
  if (it_lt == o.end() || !it_lt->second.is_arr()) { err = "Missing layer_types array"; return false; }
  for (const auto& el : it_lt->second.arr()) {
    if (!el.is_str()) { err = "layer_types element not string"; return false; }
    if (el.str() == "linear_attention") out.layer_types.push_back(LayerType::LinearAttention);
    else out.layer_types.push_back(LayerType::IndexedAttention);
  }
  if (out.layer_types.size() != out.num_hidden_layers) {
    err = "layer_types length != num_hidden_layers";
    return false;
  }

  auto it_ple = o.find("ple_layer_ids");
  if (it_ple != o.end() && it_ple->second.is_arr()) {
    for (const auto& el : it_ple->second.arr()) {
      if (el.is_num()) out.ple_layer_ids.push_back(static_cast<uint32_t>(el.num()));
    }
  }

  auto it_eos = o.find("eos_token_id");
  if (it_eos != o.end() && it_eos->second.is_num()) {
    out.eos_token_id = static_cast<uint32_t>(it_eos->second.num());
  }

  auto it_qp = o.find("quant_policy");
  if (it_qp != o.end() && it_qp->second.is_obj()) {
    const auto& qp = it_qp->second.obj();
    std::string s;
    if (ReqStr(qp, "dense_quant", s, err)) out.quant_policy.dense_quant = ParseQuantType(s);
    if (ReqStr(qp, "hot_expert_quant", s, err)) out.quant_policy.hot_expert_quant = ParseQuantType(s);
    if (ReqStr(qp, "cold_expert_quant", s, err)) out.quant_policy.cold_expert_quant = ParseQuantType(s);
    if (ReqStr(qp, "router_gate_quant", s, err)) out.quant_policy.router_gate_quant = ParseQuantType(s);
    if (ReqStr(qp, "norm_quant", s, err)) out.quant_policy.norm_quant = ParseQuantType(s);
    err.clear();
  }

  return true;
}

}  // namespace tmade
