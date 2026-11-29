// Taylormade n22_serve - OpenAI-compatible endpoint for the engine (SPEC-002 Gate 2).
//
// Routes:
//   GET  /health
//   GET  /v1/models
//   POST /v1/chat/completions   (stream=true => SSE, else single JSON)
//
// The model behind the seam is currently a StubModel: no weights exist until M4, so
// this validates tokenizer -> chat template -> sampler -> SSE framing only. The
// response `model` field says so.
//
//   n22_serve.exe [port] [--max-tokens N]

#include "core/sampler.h"
#include "core/tokenizer.h"
#include "serve/graph_model.h"
#include "serve/model.h"

#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#pragma comment(lib, "ws2_32.lib")

namespace {

using tmade::IModel;
using tmade::Sampler;
using tmade::SamplerConfig;
using tmade::Tokenizer;

std::string JsonEscape(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          snprintf(buf, sizeof buf, "\\u%04x", c);
          o += buf;
        } else {
          o += static_cast<char>(c);
        }
    }
  }
  return o;
}

// Minimal JSON string field extractor: finds "key" then the following JSON string.
bool JsonString(const std::string& body, const std::string& key, size_t from, std::string& out,
                size_t* after = nullptr) {
  std::string pat = "\"" + key + "\"";
  size_t k = body.find(pat, from);
  if (k == std::string::npos) return false;
  size_t colon = body.find(':', k + pat.size());
  if (colon == std::string::npos) return false;
  size_t q = body.find('"', colon);
  if (q == std::string::npos) return false;
  std::string s;
  for (size_t i = q + 1; i < body.size(); ++i) {
    char c = body[i];
    if (c == '\\' && i + 1 < body.size()) {
      char n = body[++i];
      switch (n) {
        case 'n': s += '\n'; break;
        case 'r': s += '\r'; break;
        case 't': s += '\t'; break;
        case '"': s += '"'; break;
        case '\\': s += '\\'; break;
        case '/': s += '/'; break;
        case 'u': {
          if (i + 4 < body.size()) {
            unsigned cp = std::stoul(body.substr(i + 1, 4), nullptr, 16);
            i += 4;
            if (cp < 0x80) {
              s += static_cast<char>(cp);
            } else if (cp < 0x800) {
              s += static_cast<char>(0xC0 | (cp >> 6));
              s += static_cast<char>(0x80 | (cp & 0x3F));
            } else {
              s += static_cast<char>(0xE0 | (cp >> 12));
              s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
              s += static_cast<char>(0x80 | (cp & 0x3F));
            }
          }
          break;
        }
        default: s += n;
      }
    } else if (c == '"') {
      if (after) *after = i + 1;
      out = s;
      return true;
    } else {
      s += c;
    }
  }
  return false;
}

// OpenAI-compatible clients send message content either as a JSON string or as
// an array of parts. Pi 1.6.0 uses the array form for user turns, for example
// [{"type":"text","text":"What is the name of this computer?"}]. The plain
// JsonString() call below picked up "type" instead of the question. Concatenate
// every "text" part when the value is an array.
bool JsonContentText(const std::string& body, std::string& out) {
  const std::string pat = "\"content\"";
  const size_t k = body.find(pat);
  if (k == std::string::npos) return false;
  const size_t colon = body.find(':', k + pat.size());
  if (colon == std::string::npos) return false;
  size_t v = colon + 1;
  while (v < body.size() && (body[v] == ' ' || body[v] == '\t' || body[v] == '\r' || body[v] == '\n'))
    ++v;
  if (v >= body.size()) return false;

  if (body[v] == '"') return JsonString(body, "content", 0, out, nullptr);
  if (body[v] != '[') return false;

  size_t end = v + 1;
  bool in_str = false;
  for (; end < body.size(); ++end) {
    const char c = body[end];
    if (in_str) {
      if (c == '\\' && end + 1 < body.size()) {
        ++end;
      } else if (c == '"') {
        in_str = false;
      }
    } else if (c == '"') {
      in_str = true;
    } else if (c == ']') {
      break;
    }
  }
  if (end >= body.size()) return false;

  const std::string parts = body.substr(v + 1, end - v - 1);
  out.clear();
  size_t pos = 0;
  while (pos < parts.size()) {
    std::string text;
    size_t after = 0;
    if (!JsonString(parts, "text", pos, text, &after)) break;
    if (!out.empty()) out += "\n";
    out += text;
    pos = after;
  }
  return !out.empty();
}

bool JsonNumber(const std::string& body, const std::string& key, double& out) {
  std::string pat = "\"" + key + "\"";
  size_t k = body.find(pat);
  if (k == std::string::npos) return false;
  size_t colon = body.find(':', k + pat.size());
  if (colon == std::string::npos) return false;
  size_t i = colon + 1;
  while (i < body.size() && (body[i] == ' ' || body[i] == '\t')) ++i;
  size_t start = i;
  while (i < body.size() && (std::isdigit(static_cast<unsigned char>(body[i])) || body[i] == '.' ||
                             body[i] == '-' || body[i] == '+' || body[i] == 'e' || body[i] == 'E'))
    ++i;
  if (i == start) return false;
  out = std::atof(body.substr(start, i - start).c_str());
  return true;
}

bool JsonBool(const std::string& body, const std::string& key, bool& out) {
  std::string pat = "\"" + key + "\"";
  size_t k = body.find(pat);
  if (k == std::string::npos) return false;
  size_t true_pos = body.find("true", k);
  size_t false_pos = body.find("false", k);
  if (true_pos == std::string::npos && false_pos == std::string::npos) return false;
  out = (true_pos != std::string::npos) && (false_pos == std::string::npos || true_pos < false_pos);
  return true;
}

struct ChatMsg {
  std::string role;
  std::string content;
};

// Returns the index just past the object that starts at `start` ('{'), respecting
// strings/escapes and nested arrays. Pi serialises user content as an array of
// objects, so stopping at the first '}' cut the message off before its ']'.
size_t JsonObjectEnd(const std::string& s, size_t start) {
  bool in_str = false;
  int depth = 0;
  for (size_t i = start; i < s.size(); ++i) {
    const char c = s[i];
    if (in_str) {
      if (c == '\\' && i + 1 < s.size()) {
        ++i;
      } else if (c == '"') {
        in_str = false;
      }
    } else if (c == '"') {
      in_str = true;
    } else if (c == '{' || c == '[') {
      ++depth;
    } else if (c == '}' || c == ']') {
      if (--depth == 0) return i + 1;
    }
  }
  return std::string::npos;
}

// The model sometimes continues past the answer with literal ChatML markers.
// Keep the visible assistant text to the answer itself (Test #1 requires a
// single hostname line). Applied only to tool-enabled turns.
std::string CleanToolAnswer(std::string s) {
  const size_t cut = s.find("<|im_end|>");
  if (cut != std::string::npos) s = s.substr(0, cut);
  while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
  return s;
}

// pi sends an OpenAI "tools" array. The server does not execute tools: pi does.
// We only need the names so the model can be shown the call syntax. The tool
// result comes back later as a role=tool message.
std::vector<std::string> ParseToolNames(const std::string& body) {
  std::vector<std::string> names;
  size_t key = body.find("\"tools\"");
  if (key == std::string::npos) return names;
  size_t arr = body.find('[', key + 6);
  if (arr == std::string::npos) return names;
  size_t i = arr + 1;
  while (i < body.size()) {
    const size_t obj = body.find('{', i);
    if (obj == std::string::npos) break;
    const size_t close_bracket = body.find(']', i);
    if (close_bracket != std::string::npos && close_bracket < obj) break;
    const size_t end = JsonObjectEnd(body, obj);
    if (end == std::string::npos) break;
    std::string name;
    if (JsonString(body.substr(obj, end - obj), "name", 0, name) && !name.empty()) {
      if (std::find(names.begin(), names.end(), name) == names.end()) names.push_back(name);
    }
    i = end;
  }
  return names;
}

struct ToolCall {
  std::string name;
  std::string arguments;
};

std::string TrimWs(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

// Two Qwen tool formats are in the wild:
//   <tool_call>{"name":"powershell","arguments":{...}}</tool_call>
//   <tool_call><function=powershell><parameter=command>hostname</parameter></function></tool_call>
// Accept both and normalise to the OpenAI tool_calls payload pi expects.
bool ParseToolCall(const std::string& text, ToolCall& out) {
  const std::string open = "<tool_call>";
  const std::string close = "</tool_call>";
  const size_t a = text.find(open);
  if (a == std::string::npos) return false;
  const size_t b = text.find(close, a + open.size());
  if (b == std::string::npos) return false;
  const std::string inner = text.substr(a + open.size(), b - a - open.size());

  if (JsonString(inner, "name", 0, out.name) && !out.name.empty()) {
    out.arguments = "{}";
    const size_t k = inner.find("\"arguments\"");
    if (k != std::string::npos) {
      const size_t brace = inner.find('{', k + 11);
      if (brace != std::string::npos) {
        const size_t end = JsonObjectEnd(inner, brace);
        if (end != std::string::npos) out.arguments = inner.substr(brace, end - brace);
      }
    }
    return true;
  }

  const std::string fn = "<function=";
  const size_t f = inner.find(fn);
  if (f == std::string::npos) return false;
  const size_t gt = inner.find('>', f + fn.size());
  if (gt == std::string::npos) return false;
  out.name = TrimWs(inner.substr(f + fn.size(), gt - f - fn.size()));
  if (out.name.empty()) return false;

  std::string args = "{";
  size_t pos = gt + 1;
  const std::string ptag = "<parameter=";
  while (true) {
    const size_t p = inner.find(ptag, pos);
    if (p == std::string::npos) break;
    const size_t pgt = inner.find('>', p + ptag.size());
    if (pgt == std::string::npos) break;
    const size_t pend = inner.find("</parameter>", pgt + 1);
    if (pend == std::string::npos) break;
    const std::string key = TrimWs(inner.substr(p + ptag.size(), pgt - p - ptag.size()));
    const std::string val = TrimWs(inner.substr(pgt + 1, pend - pgt - 1));
    if (!key.empty()) args += "\"" + JsonEscape(key) + "\":\"" + JsonEscape(val) + "\",";
    pos = pend + 12;  // strlen("</parameter>")
  }
  if (args.size() > 1) args.pop_back();
  out.arguments = args + "}";
  return true;
}

// Order-agnostic message parsing: clients reorder keys (PowerShell emits content
// before role), so scan each object in the "messages" array independently.
std::vector<ChatMsg> ParseMessages(const std::string& body) {
  std::vector<ChatMsg> msgs;
  size_t key = body.find("\"messages\"");
  if (key == std::string::npos) return msgs;
  size_t arr = body.find('[', key);
  if (arr == std::string::npos) return msgs;

  size_t i = arr + 1;
  while (i < body.size()) {
    const size_t obj = body.find('{', i);
    if (obj == std::string::npos) break;
    const size_t close_bracket = body.find(']', i);
    if (close_bracket != std::string::npos && close_bracket < obj) break;
    const size_t end = JsonObjectEnd(body, obj);
    if (end == std::string::npos) break;
    const std::string seg = body.substr(obj, end - obj);
    std::string role, content;
    (void)JsonString(seg, "role", 0, role, nullptr);
    (void)JsonContentText(seg, content);
    if (!role.empty() || !content.empty()) msgs.push_back({role, content});
    i = end;
  }
  return msgs;
}

std::string BuildChatPrompt(const std::vector<ChatMsg>& msgs, bool no_think,
                            const std::vector<std::string>& tool_names) {
  std::vector<ChatMsg> prepared = msgs;
  if (!tool_names.empty()) {
    std::string instr = "\n\n<tool_calling>\nAvailable tools: ";
    for (size_t i = 0; i < tool_names.size(); ++i) {
      if (i) instr += ", ";
      instr += tool_names[i];
    }
    instr += ".\nWhen you need current machine state or file contents, call a tool; never guess.\n"
             "To call one, reply with ONLY this form (no prose before or after):\n"
             "<tool_call>\n{\"name\":\"powershell\",\"arguments\":{\"command\":\"hostname\"}}\n</tool_call>\n"
             "Replace the name and arguments with the tool you need.\n</tool_calling>";
    bool appended = false;
    for (auto& m : prepared) {
      if (m.role == "system") {
        m.content += instr;
        appended = true;
        break;
      }
    }
    if (!appended) prepared.insert(prepared.begin(), {"system", instr.substr(2)});
  }

  std::string p;
  for (const auto& m : prepared) {
    if (m.role == "tool") {
      const std::string content =
          m.content.find("<tool_response>") != std::string::npos
              ? m.content
              : "<tool_response>\n" + m.content + "\n</tool_response>";
      p += "<|im_start|>tool\n" + content + "<|im_end|>\n";
    } else {
      p += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
    }
  }
  p += "<|im_start|>assistant\n";
  if (no_think) {
    // Qwen3-style empty reasoning block: the model answers instead of spending
    // the token budget inside <think.
    p += "<think>\n\n</think>\n\n";
  }
  return p;
}

// Longest prefix of `s` that ends on a UTF-8 character boundary. Streaming deltas must
// never split a multi-byte sequence, or the JSON payload carries invalid UTF-8.
size_t Utf8CompleteLength(const std::string& s) {
  size_t i = 0;
  while (i < s.size()) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    size_t len = 1;
    if ((c & 0xE0) == 0xC0) len = 2;
    else if ((c & 0xF0) == 0xE0) len = 3;
    else if ((c & 0xF8) == 0xF0) len = 4;
    if (i + len > s.size()) break;
    i += len;
  }
  return i;
}

// Decodes an HTTP/1.1 chunked body into `out`. Returns false on malformed input;
// `complete` is true once the terminating zero chunk is present. PowerShell's
// Invoke-RestMethod posts chunked, which the Content-Length-only path dropped.
bool DecodeChunked(const std::string& in, std::string& out, bool& complete) {
  out.clear();
  complete = false;
  size_t i = 0;
  while (true) {
    const size_t eol = in.find("\r\n", i);
    if (eol == std::string::npos) return true;  // need more bytes
    const unsigned long n = std::strtoul(in.c_str() + i, nullptr, 16);
    if (n == 0) {
      complete = in.size() >= eol + 4;  // "0\r\n\r\n"
      return true;
    }
    if (in.size() < eol + 2 + n) return true;  // chunk not fully received
    out.append(in, eol + 2, n);
    i = eol + 2 + n + 2;
    if (i > in.size()) {
      complete = false;
      return true;
    }
  }
}

bool SendAll(SOCKET s, const std::string& data) {
  size_t sent = 0;
  while (sent < data.size()) {
    int n = send(s, data.data() + sent, static_cast<int>(data.size() - sent), 0);
    if (n <= 0) return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

// Monotonic milliseconds, for phase timing that survives a wall-clock jump.
double NowMs() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

void SendHeaders(SOCKET s, const char* status, const char* ctype) {
  std::string h = std::string("HTTP/1.1 ") + status + "\r\nContent-Type: " + ctype +
                  "\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n";
  SendAll(s, h);
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);  // redirected logs must survive a hard stop
  int port = 8199;
  int max_tokens_cap = 256;
  bool use_graph = false;
  bool speculate = false;
  bool no_think = false;
  tmade::GraphModel::Config gc;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
      max_tokens_cap = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--graph") == 0) {
      use_graph = true;
    } else if (std::strcmp(argv[i], "--store-dir") == 0 && i + 1 < argc) {
      gc.store_dir = argv[++i];
      use_graph = true;
    } else if (std::strcmp(argv[i], "--stripe-dir") == 0 && i + 1 < argc) {
      gc.stripe_dir = argv[++i];
    } else if (std::strcmp(argv[i], "--spec") == 0 && i + 1 < argc) {
      gc.spec_path = argv[++i];
    } else if (std::strcmp(argv[i], "--ple") == 0 && i + 1 < argc) {
      gc.ple_path = argv[++i];
    } else if (std::strcmp(argv[i], "--max-layers") == 0 && i + 1 < argc) {
      gc.max_layers = static_cast<uint32_t>(std::atoi(argv[++i]));
    } else if (std::strcmp(argv[i], "--hot-experts") == 0 && i + 1 < argc) {
      gc.hot_experts_per_layer = static_cast<uint32_t>(std::atoi(argv[++i]));
    } else if (std::strcmp(argv[i], "--hot-file") == 0 && i + 1 < argc) {
      // Ranked per-layer hot set from n22_routing_hist; the first
      // --hot-experts present ids on each line go to VRAM instead of the
      // lowest-numbered experts.
      gc.hot_set_file = argv[++i];
    } else if (std::strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) {
      // Sized the KV/vis buffers. Without this the server was pinned at the 512 default
      // and a longer conversation wrote past the allocation.
      gc.max_seq = static_cast<uint32_t>(std::atoi(argv[++i]));
    } else if (std::strcmp(argv[i], "--allow-partial") == 0) {
      gc.require_complete = false;
    } else if (std::strcmp(argv[i], "--mtp") == 0 || std::strcmp(argv[i], "--speculative") == 0) {
      gc.enable_mtp = true;
    } else if (std::strcmp(argv[i], "--no-think") == 0) {
      no_think = true;  // force an empty reasoning block (fast answers)
    } else if (std::strcmp(argv[i], "--speculate") == 0) {
      // Experimental: verify each draft and emit it on accept. Greedy only
      // (temperature <= 0). Slower than plain decode until the verify forward
      // is batched; see reports/MTP_SPEC_2026-11-27.md.
      gc.enable_mtp = true;
      speculate = true;
    } else {
      port = std::atoi(argv[i]);
    }
  }
  if (!gc.store_dir.empty() && gc.name == "taylormade-synthetic-graph") {
    gc.name = "taylormade-qwen38-flash-next";
  }

  Tokenizer tok;
  std::string err;
  if (!tok.Load("tokenizer", err)) {
    fprintf(stderr, "tokenizer: %s\n", err.c_str());
    return 1;
  }
  // Chat turns end with <|im_end|>; <|endoftext|> (spec eos) is the true stop but
  // the model emits im_end first, so both must terminate the stream.
  const uint32_t im_end_id = tok.special_id("<|im_end|>");

  // Plumbing pattern: a deterministic phrase the stub cycles through.
  const std::string phrase = "Taylormade plumbing OK.";
  std::vector<uint32_t> pattern = tok.Encode(phrase);
  if (pattern.empty()) {
    fprintf(stderr, "stub pattern tokenised to nothing\n");
    return 1;
  }
  std::unique_ptr<tmade::GraphModel> graph_model;
  std::unique_ptr<tmade::StubModel> stub_model;
  tmade::IModel* model = nullptr;
  if (use_graph) {
    graph_model = std::make_unique<tmade::GraphModel>();
    if (!graph_model->Init(gc, err)) {
      fprintf(stderr, "graph model init failed: %s\n", err.c_str());
      return 1;
    }
    model = graph_model.get();
    if (graph_model->HasMtp()) {
      std::printf("[serve] MTP Draft Head loaded (%s)\n",
                  speculate ? "speculative verify on" : "draft monitoring only");
    }
  } else {
    stub_model = std::make_unique<tmade::StubModel>(pattern, tok.vocab_size(), 248044u,
                                                    "taylormade-stub-plumbing");
    model = stub_model.get();
  }
  Sampler sampler;
  sampler.Seed(6700);

  WSADATA wsa{};
  if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
    fprintf(stderr, "WSAStartup failed\n");
    return 1;
  }
  SOCKET srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (srv == INVALID_SOCKET) return 1;
  int yes = 1;
  setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof yes);

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<u_short>(port));
  inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0) {
    fprintf(stderr, "bind 127.0.0.1:%d failed (%d)\n", port, WSAGetLastError());
    return 1;
  }
  if (listen(srv, 8) != 0) return 1;

  printf("[serve] http://127.0.0.1:%d  model=%s  vocab=%u  seed=6700\n", port,
         model->Name().c_str(), tok.vocab_size());
  fflush(stdout);

  const std::string model_name = model->Name();
  std::mutex infer_mtx;
  std::atomic<bool> infer_busy{false};
  std::atomic<uint64_t> mtp_drafts_total{0};
  std::atomic<uint64_t> mtp_drafts_accepted{0};
  // Speculation gate visibility (Afterburner/Strata lesson: sampling fields silently
  // disable drafting). 0 = unknown, 1 = on (greedy), 2 = off (temperature > 0),
  // 3 = off (no MTP head).
  std::atomic<int> spec_mode{0};
  std::atomic<float> spec_last_temp{-1.0f};

  struct BusyGuard {
    std::atomic<bool>& b;
    explicit BusyGuard(std::atomic<bool>& x) : b(x) {
      b.store(true, std::memory_order_relaxed);
    }
    ~BusyGuard() { b.store(false, std::memory_order_relaxed); }
  };

  for (;;) {
    SOCKET c = accept(srv, nullptr, nullptr);
    if (c == INVALID_SOCKET) continue;

    std::thread([&, c]() {
      DWORD rcv_ms = 5000;
      setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rcv_ms),
                 sizeof(rcv_ms));

      std::string req;
      char buf[8192];
      int n = 0;
      size_t header_end = std::string::npos;
      long content_length = 0;
      bool chunked = false;
      bool body_complete = false;
      std::string chunk_body;
      while ((n = recv(c, buf, sizeof buf, 0)) > 0) {
        req.append(buf, static_cast<size_t>(n));
        if (header_end == std::string::npos) {
          header_end = req.find("\r\n\r\n");
          if (header_end != std::string::npos) {
            std::string hdrs = req.substr(0, header_end);
            std::transform(hdrs.begin(), hdrs.end(), hdrs.begin(),
                           [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
            const size_t cl = hdrs.find("content-length:");
            if (cl != std::string::npos) content_length = std::atol(req.c_str() + cl + 15);
            chunked = hdrs.find("transfer-encoding:") != std::string::npos &&
                      hdrs.find("chunked") != std::string::npos;
          }
        }
        if (header_end != std::string::npos) {
          if (chunked) {
            (void)DecodeChunked(req.substr(header_end + 4), chunk_body, body_complete);
            if (body_complete) break;
          } else if (req.size() >= header_end + 4 + static_cast<size_t>(content_length)) {
            break;
          }
        }
      }
      if (n <= 0) { closesocket(c); return; }

      size_t sp1 = req.find(' ');
      size_t sp2 = (sp1 != std::string::npos) ? req.find(' ', sp1 + 1) : std::string::npos;
      if (sp1 == std::string::npos || sp2 == std::string::npos) {
        closesocket(c);
        return;
      }
      std::string method = req.substr(0, sp1);
      std::string path = req.substr(sp1 + 1, sp2 - sp1 - 1);
      std::string body = chunked
                             ? chunk_body
                             : ((header_end != std::string::npos) ? req.substr(header_end + 4) : "");
      std::printf("[serve] req_bytes=%zu header_end=%zu content_length=%ld chunked=%d body_bytes=%zu\n",
                  req.size(), header_end, content_length, chunked ? 1 : 0, body.size());
      if (body.empty() && method == "POST" && header_end != std::string::npos) {
        std::printf("[serve] empty-body POST headers:\n%.*s\n", static_cast<int>(header_end),
                    req.c_str());
      }

      if (method == "GET" && path.rfind("/health", 0) == 0) {
        const bool busy = infer_busy.load(std::memory_order_relaxed);
        const bool has_mtp = graph_model && graph_model->HasMtp();
        SendHeaders(c, "200 OK", "application/json");
        std::string hresp = "{\"status\":\"ok\",\"busy\":" + std::string(busy ? "true" : "false") +
                            ",\"model\":\"" + model_name + "\",\"engine\":\"taylormade\"" +
                            ",\"mtp\":" + (has_mtp ? "true" : "false");
        if (has_mtp) {
          uint64_t total = mtp_drafts_total.load(std::memory_order_relaxed);
          uint64_t acc = mtp_drafts_accepted.load(std::memory_order_relaxed);
          double rate = total > 0 ? (100.0 * acc / total) : 0.0;
          hresp += ",\"mtp_drafts\":" + std::to_string(total) +
                   ",\"mtp_accepted\":" + std::to_string(acc) +
                   ",\"mtp_rate_pct\":" + std::to_string(rate);
        }
        hresp += "}";
        // Splice speculation state before the closing brace.
        {
          std::string spec_state = "off";
          std::string spec_reason = "flag-not-set";
          if (speculate) {
            if (!has_mtp) {
              spec_reason = "no-mtp";
            } else {
              const int m = spec_mode.load(std::memory_order_relaxed);
              if (m == 2) {
                spec_reason = "temperature>0";
              } else if (m == 1) {
                spec_state = "on";
                spec_reason = "last-request-greedy";
              } else {
                spec_reason = "idle";
              }
            }
          }
          const std::string extra = ",\"speculation\":\"" + spec_state + "\",\"spec_reason\":\"" +
                                    spec_reason + "\",\"last_temperature\":" +
                                    std::to_string(spec_last_temp.load(std::memory_order_relaxed));
          hresp.insert(hresp.size() - 1, extra);
        }
        SendAll(c, hresp);
      } else if (method == "GET" && path.rfind("/v1/models", 0) == 0) {
        SendHeaders(c, "200 OK", "application/json");
        SendAll(c, "{\"object\":\"list\",\"data\":[{\"id\":\"" + model_name +
                       "\",\"object\":\"model\",\"owned_by\":\"6700XT\"}]}");
      } else if (method == "POST" && path.rfind("/v1/chat/completions", 0) == 0) {
        std::lock_guard<std::mutex> lk(infer_mtx);
        BusyGuard guard(infer_busy);
        auto msgs = ParseMessages(body);
        const auto tool_names = ParseToolNames(body);
        const bool tools_enabled = !tool_names.empty();
        if (tools_enabled) {
          std::string names;
          for (size_t i = 0; i < tool_names.size(); ++i) {
            if (i) names += ",";
            names += tool_names[i];
          }
          std::printf("[serve] tools=%zu names=%s\n", tool_names.size(), names.c_str());
        }
        std::string prompt = BuildChatPrompt(msgs, no_think, tool_names);
        auto ids = tok.Encode(prompt);
        std::printf("[serve] msgs=%zu prompt_bytes=%zu prompt_head=%.60s tokens=%zu\n",
                    msgs.size(), prompt.size(), prompt.c_str(), ids.size());
        bool stream = false;
        JsonBool(body, "stream", stream);
        double temp = 0.0, mt = 64.0;
        JsonNumber(body, "temperature", temp);
        JsonNumber(body, "max_tokens", mt);
        int n_gen = std::min(static_cast<int>(mt), max_tokens_cap);
        std::printf("[serve] stream=%d temperature=%.3f\n", stream ? 1 : 0, temp);

        // Graceful context guard: the QSA buffers are sized by --max-seq, so a
        // longer request would hit the kernel limit. Fail with a clear 400
        // (openai-style) instead of exiting the process mid-prefill.
        {
          const uint32_t need = static_cast<uint32_t>(ids.size()) +
                                static_cast<uint32_t>(n_gen) + 2u;  // +2 burst margin
          if (need > gc.max_seq) {
            std::printf("[serve] context_length_exceeded prompt=%zu max_tokens=%d max_seq=%u\n",
                        ids.size(), n_gen, gc.max_seq);
            SendHeaders(c, "400 Bad Request", "application/json");
            SendAll(c, "{\"error\":{\"type\":\"context_length_exceeded\",\"message\":\"prompt + "
                       "max_tokens exceeds the server context window\",\"prompt_tokens\":" +
                           std::to_string(ids.size()) + ",\"max_tokens\":" +
                           std::to_string(n_gen) + ",\"max_seq\":" +
                           std::to_string(gc.max_seq) + "}}");
            closesocket(c);
            return;
          }
        }

        std::string id = "chatcmpl-6700";
        int64_t created = static_cast<int64_t>(time(nullptr));
        uint32_t req_mtp_drafts = 0;
        uint32_t req_mtp_accepted = 0;

        const bool spec_on = speculate && temp <= 0.0 && graph_model && graph_model->HasMtp();
        if (speculate) {
          spec_last_temp.store(static_cast<float>(temp));
          if (!graph_model || !graph_model->HasMtp()) {
            spec_mode.store(3);
          } else if (temp > 0.0) {
            spec_mode.store(2);
            std::printf("[serve] speculation skipped: temperature=%.3f (greedy only)\n", temp);
          } else {
            spec_mode.store(1);
          }
        }
        SamplerConfig cfg;
        cfg.temperature = static_cast<float>(temp > 0.0 ? temp : 0.0);
        cfg.seed = 6700;
        SamplerConfig greedy;
        greedy.temperature = 0.0f;
        greedy.seed = 6700;

        // Prefill with SSE keepalive/progress while streaming. Keepalives help
        // generic SSE clients; note that pi caps a request at httpIdleTimeoutMs
        // (300 s default), which no heartbeat can extend.
        const double t_req = NowMs();
        auto prefill_ids = [&](const std::vector<uint32_t>& v) -> std::vector<float> {
          const double t0 = NowMs();
          std::vector<float> r;
          if (!graph_model) {
            r = model->Logits(v);
          } else {
            auto t_last = std::chrono::steady_clock::now();
            r = graph_model->PrefillBatched(
                v, tmade::GraphModel::kPrefillChunk,
                [&](uint32_t done, uint32_t total) {
                  if (!stream) return;
                  const auto now = std::chrono::steady_clock::now();
                  if (std::chrono::duration_cast<std::chrono::milliseconds>(now - t_last).count() <
                      1000) {
                    return;
                  }
                  t_last = now;
                  SendAll(c, ": prefill " + std::to_string(done) + "/" + std::to_string(total) +
                                 "\n\n");
                });
          }
          const double ms = NowMs() - t0;
          if (!r.empty()) {
            std::printf("[serve] prefill_ms=%.0f prompt=%zu tok_s=%.2f\n", ms, v.size(),
                        ms > 0.0 ? v.size() / (ms / 1000.0) : 0.0);
          }
          return r;
        };

        if (stream) {
          SendHeaders(c, "200 OK", "text/event-stream; charset=utf-8");
          std::vector<uint32_t> gen_ids;
          std::string decoded_so_far;
          uint32_t gen = 0;
          bool client_gone = false;
          double ttft_ms = -1.0;
          // OpenAI clients expect a first delta; it also proves the stream is live
          // before the long prefill starts.
          client_gone = !SendAll(c, "data: {\"id\":\"" + id +
                                         "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                                         std::to_string(created) + ",\"model\":\"" + model_name +
                                         "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":"
                                         "\"assistant\"},\"finish_reason\":null}]}\n\n");
          auto emit_delta = [&]() {
            // Tool-enabled turns emit one final delta: either a tool_calls
            // payload or the answer. Streaming raw <tool_call> markup as
            // "content" makes pi display it instead of executing the tool.
            if (tools_enabled) return;
            std::string full = tok.Decode(gen_ids);
            size_t boundary = Utf8CompleteLength(full);
            std::string delta;
            if (boundary > decoded_so_far.size()) {
              delta = full.substr(decoded_so_far.size(), boundary - decoded_so_far.size());
              decoded_so_far = full.substr(0, boundary);
            }
            std::string chunk =
                "data: {\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + model_name +
                "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + JsonEscape(delta) +
                "\"},\"finish_reason\":null}]}\n\n";
            if (!SendAll(c, chunk)) client_gone = true;
            if (ttft_ms < 0.0 && !decoded_so_far.empty()) {
              ttft_ms = NowMs() - t_req;
              std::printf("[serve] ttft_ms=%.0f prompt=%zu\n", ttft_ms, ids.size());
            }
          };

          if (spec_on) {
            // Wavefront speculative decode: t at layer l, draft d at layer l-1 in
            // one overlapped pass; accepted d is emitted, rejected d is dropped via
            // the mid-pair checkpoint (no reprocessing of t).
            std::vector<float> logits = prefill_ids(ids);
            if (logits.empty()) logits = model->Logits(ids);
            while (gen < static_cast<uint32_t>(n_gen)) {
              uint32_t t = sampler.Pick(logits, cfg);
              if (t == model->EosId() || t == im_end_id) break;
              const uint32_t pos = static_cast<uint32_t>(ids.size());
              uint32_t d = 0;
              bool have_draft = false;
              if (gen + 1 < static_cast<uint32_t>(n_gen)) {
                const auto& last_h = graph_model->LastHstate();
                if (!last_h.empty()) {
                  d = graph_model->DraftToken(last_h, t, pos);
                  have_draft = true;
                }
              }

              std::vector<float> l1, l2;
              bool paired = false;
              if (have_draft) {
                paired = graph_model->LogitsPair(ids, t, d, l1, l2, /*checkpoint=*/true);
                if (paired) {
                  ++req_mtp_drafts;
                  mtp_drafts_total.fetch_add(1, std::memory_order_relaxed);
                }
              }

              ids.push_back(t);
              gen_ids.push_back(t);
              ++gen;
              emit_delta();
              if (client_gone) break;
              if (gen >= static_cast<uint32_t>(n_gen)) {
                if (paired) graph_model->RollbackPair();  // d was processed but is not used
                break;
              }

              if (!paired) {
                logits = model->Logits(ids);
                continue;
              }

              if (sampler.Pick(l1, greedy) == d) {
                ++req_mtp_accepted;
                mtp_drafts_accepted.fetch_add(1, std::memory_order_relaxed);
                ids.push_back(d);
                gen_ids.push_back(d);
                ++gen;
                emit_delta();
                if (client_gone) break;
                logits = l2;
              } else {
                graph_model->RollbackPair();
                logits = l1;
              }
            }
          } else {
            // Monitoring only: draft the token after the one just sampled; score it
            // against the main model's next token (true 1-step accept).
            uint32_t mtp_pending = 0;
            uint32_t mtp_pending_pos = 0;
            bool mtp_have_pending = false;
            bool first_tok = true;
            for (; gen < static_cast<uint32_t>(n_gen); ++gen) {
              auto logits = first_tok ? prefill_ids(ids) : model->Logits(ids);
              if (logits.empty()) logits = model->Logits(ids);
              first_tok = false;
              uint32_t t = sampler.Pick(logits, cfg);
              if (t == model->EosId() || t == im_end_id) break;

              if (graph_model && graph_model->HasMtp() && mtp_have_pending &&
                  ids.size() == mtp_pending_pos) {
                ++req_mtp_drafts;
                mtp_drafts_total.fetch_add(1, std::memory_order_relaxed);
                if (mtp_pending == t) {
                  ++req_mtp_accepted;
                  mtp_drafts_accepted.fetch_add(1, std::memory_order_relaxed);
                }
                mtp_have_pending = false;
              }

              ids.push_back(t);
              gen_ids.push_back(t);

              if (graph_model && graph_model->HasMtp()) {
                const auto& last_h = graph_model->LastHstate();
                if (!last_h.empty()) {
                  const uint32_t dpos = static_cast<uint32_t>(ids.size()) - 1;
                  mtp_pending = graph_model->DraftToken(last_h, t, dpos);
                  mtp_pending_pos = static_cast<uint32_t>(ids.size());
                  mtp_have_pending = true;
                }
              }
              emit_delta();
              if (client_gone) break;
            }
          }
          ToolCall tc;
          const bool have_tool_call = tools_enabled && ParseToolCall(tok.Decode(gen_ids), tc);
          if (have_tool_call) {
            std::printf("[serve] tool_call name=%s args_bytes=%zu gen=%u\n", tc.name.c_str(),
                        tc.arguments.size(), gen);
            const std::string tool_delta =
                "data: {\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + model_name +
                "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,"
                "\"id\":\"call_6700_1\",\"type\":\"function\",\"function\":{\"name\":\"" +
                JsonEscape(tc.name) + "\",\"arguments\":\"" + JsonEscape(tc.arguments) +
                "\"}}]},\"finish_reason\":null}]}\n\n";
            if (!client_gone && !SendAll(c, tool_delta)) client_gone = true;
          } else {
            std::string full = tok.Decode(gen_ids);
            if (tools_enabled) full = CleanToolAnswer(full);
            if (!client_gone && full.size() > decoded_so_far.size()) {
              std::string tail = full.substr(decoded_so_far.size());
              std::string chunk =
                  "data: {\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                  std::to_string(created) + ",\"model\":\"" + model_name +
                  "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + JsonEscape(tail) +
                  "\"},\"finish_reason\":null}]}\n\n";
              if (!SendAll(c, chunk)) client_gone = true;
              decoded_so_far = full;
            }
          }
          const char* finish = have_tool_call ? "tool_calls" : "stop";
          std::string done =
              "data: {\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
              std::to_string(created) + ",\"model\":\"" + model_name +
              "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + finish +
              "\"}]}\n\ndata: [DONE]\n\n";
          if (!client_gone) SendAll(c, done);
          const double total_ms = NowMs() - t_req;
          std::printf("[serve] stream_done gen=%u client_gone=%d total_ms=%.0f decode_tok_s=%.2f\n",
                      gen, client_gone ? 1 : 0, total_ms,
                      (ttft_ms > 0.0 && gen > 0 && total_ms > ttft_ms)
                          ? gen / ((total_ms - ttft_ms) / 1000.0)
                          : 0.0);
        } else {
          std::vector<uint32_t> gen_ids;
          const size_t prompt_len = ids.size();
          uint32_t gen = 0;

          if (spec_on) {
            // Wavefront speculative decode (same state machine as the stream path).
            std::vector<float> logits = prefill_ids(ids);
            if (logits.empty()) logits = model->Logits(ids);
            while (gen < static_cast<uint32_t>(n_gen)) {
              uint32_t t = sampler.Pick(logits, cfg);
              if (t == model->EosId() || t == im_end_id) break;
              const uint32_t pos = static_cast<uint32_t>(ids.size());
              uint32_t d = 0;
              bool have_draft = false;
              if (gen + 1 < static_cast<uint32_t>(n_gen)) {
                const auto& last_h = graph_model->LastHstate();
                if (!last_h.empty()) {
                  d = graph_model->DraftToken(last_h, t, pos);
                  have_draft = true;
                }
              }

              std::vector<float> l1, l2;
              bool paired = false;
              if (have_draft) {
                paired = graph_model->LogitsPair(ids, t, d, l1, l2, /*checkpoint=*/true);
                if (paired) {
                  ++req_mtp_drafts;
                  mtp_drafts_total.fetch_add(1, std::memory_order_relaxed);
                }
              }

              ids.push_back(t);
              gen_ids.push_back(t);
              ++gen;
              if (gen >= static_cast<uint32_t>(n_gen)) {
                if (paired) graph_model->RollbackPair();
                break;
              }

              if (!paired) {
                logits = model->Logits(ids);
                continue;
              }

              if (sampler.Pick(l1, greedy) == d) {
                ++req_mtp_accepted;
                mtp_drafts_accepted.fetch_add(1, std::memory_order_relaxed);
                ids.push_back(d);
                gen_ids.push_back(d);
                ++gen;
                logits = l2;
              } else {
                graph_model->RollbackPair();
                logits = l1;
              }
            }
          } else {
            uint32_t mtp_pending = 0;
            uint32_t mtp_pending_pos = 0;
            bool mtp_have_pending = false;
            bool first_tok = true;
            for (; gen < static_cast<uint32_t>(n_gen); ++gen) {
              auto logits = first_tok ? prefill_ids(ids) : model->Logits(ids);
              if (logits.empty()) logits = model->Logits(ids);
              first_tok = false;
              uint32_t t = sampler.Pick(logits, cfg);
              if (t == model->EosId() || t == im_end_id) break;

              if (graph_model && graph_model->HasMtp() && mtp_have_pending &&
                  ids.size() == mtp_pending_pos) {
                ++req_mtp_drafts;
                mtp_drafts_total.fetch_add(1, std::memory_order_relaxed);
                if (mtp_pending == t) {
                  ++req_mtp_accepted;
                  mtp_drafts_accepted.fetch_add(1, std::memory_order_relaxed);
                }
                mtp_have_pending = false;
              }

              ids.push_back(t);
              gen_ids.push_back(t);

              if (graph_model && graph_model->HasMtp()) {
                const auto& last_h = graph_model->LastHstate();
                if (!last_h.empty()) {
                  const uint32_t dpos = static_cast<uint32_t>(ids.size()) - 1;
                  mtp_pending = graph_model->DraftToken(last_h, t, dpos);
                  mtp_pending_pos = static_cast<uint32_t>(ids.size());
                  mtp_have_pending = true;
                }
              }
            }
          }
          std::string text = tok.Decode(gen_ids);
          if (tools_enabled) text = CleanToolAnswer(text);
          ToolCall tc;
          const bool have_tool_call = tools_enabled && ParseToolCall(text, tc);
          if (have_tool_call) {
            std::printf("[serve] tool_call name=%s args_bytes=%zu gen=%u\n", tc.name.c_str(),
                        tc.arguments.size(), gen);
          }
          std::string message =
              "{\"role\":\"assistant\",\"content\":\"" +
              JsonEscape(have_tool_call ? std::string() : text) + "\"";
          if (have_tool_call) {
            message += ",\"tool_calls\":[{\"id\":\"call_6700_1\",\"type\":\"function\","
                       "\"function\":{\"name\":\"" +
                       JsonEscape(tc.name) + "\",\"arguments\":\"" + JsonEscape(tc.arguments) +
                       "\"}}]";
          }
          message += "}";
          const char* finish = have_tool_call ? "tool_calls" : "stop";
          std::string resp =
              "{\"id\":\"" + id + "\",\"object\":\"chat.completion\",\"created\":" +
              std::to_string(created) + ",\"model\":\"" + model_name +
              "\",\"choices\":[{\"index\":0,\"message\":" + message + ",\"finish_reason\":\"" +
              finish + "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_len) +
              ",\"completion_tokens\":" + std::to_string(gen) + ",\"total_tokens\":" +
              std::to_string(gen);
          if (req_mtp_drafts > 0) {
            double r = 100.0 * req_mtp_accepted / req_mtp_drafts;
            resp += ",\"mtp_drafts\":" + std::to_string(req_mtp_drafts) +
                    ",\"mtp_accepted\":" + std::to_string(req_mtp_accepted) +
                    ",\"mtp_accuracy_pct\":" + std::to_string(r);
          }
          resp += "}}";
          const double total_ms = NowMs() - t_req;
          std::printf("[serve] done gen=%u prompt=%zu total_ms=%.0f\n", gen, prompt_len, total_ms);
          SendHeaders(c, "200 OK", "application/json");
          SendAll(c, resp);
        }
      } else {
        SendHeaders(c, "404 Not Found", "application/json");
        SendAll(c, "{\"error\":\"not found\"}");
      }
      closesocket(c);
    }).detach();
  }

  closesocket(srv);
  WSACleanup();
  return 0;
}
