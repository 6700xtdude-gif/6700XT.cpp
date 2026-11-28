// Taylormade M3.10 - synthetic graph orchestration canary.
//
// Thin harness around GraphModel (src/serve/graph_model.cpp), which is the same graph
// n22_serve --graph serves. Tokenize -> graph -> sample -> detokenize, twice, and the
// two runs must agree bit for bit (invariant I7).

#include "core/sampler.h"
#include "core/tokenizer.h"
#include "serve/graph_model.h"

#include <windows.h>

#include <cstdio>
#include <ctime>
#include <fstream>
#include <string>
#include <vector>

namespace tmade {
namespace {

double NowMs() {
  static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }();
  LARGE_INTEGER c;
  QueryPerformanceCounter(&c);
  return 1000.0 * static_cast<double>(c.QuadPart) / static_cast<double>(f.QuadPart);
}

}  // namespace
}  // namespace tmade

int wmain(int argc, wchar_t** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  using namespace tmade;

  std::string out_path = "reports/m3_10_graph.json";
  uint32_t n_gen = 8;
  if (argc > 1) {
    int n = WideCharToMultiByte(CP_UTF8, 0, argv[1], -1, nullptr, 0, nullptr, nullptr);
    out_path.assign(n > 1 ? n - 1 : 0, '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, argv[1], -1, out_path.data(), n, nullptr, nullptr);
  }
  if (argc > 2) n_gen = static_cast<uint32_t>(_wtoi(argv[2]));

  Tokenizer tok;
  std::string err;
  if (!tok.Load("tokenizer", err)) {
    fprintf(stderr, "tokenizer: %s\n", err.c_str());
    return 1;
  }

  GraphModel model;
  GraphModel::Config cfg;
  // Optional: --max-seq N sizes the KV/vis buffers, so a token past N aborts instead of
  // writing outside them. Used by the overflow test.
  for (int i = 3; i + 1 < argc; ++i) {
    int n = WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, nullptr, 0, nullptr, nullptr);
    std::string flag(n > 1 ? n - 1 : 0, '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, flag.data(), n, nullptr, nullptr);
    if (flag == "--max-seq") cfg.max_seq = static_cast<uint32_t>(_wtoi(argv[i + 1]));
  }
  if (!model.Init(cfg, err)) {
    fprintf(stderr, "graph init: %s\n", err.c_str());
    return 1;
  }

  const std::string prompt = "Hello, world!";
  auto prompt_ids = tok.Encode(prompt);

  auto generate = [&](std::vector<uint32_t>& ids) {
    Sampler sampler;
    sampler.Seed(6700);
    SamplerConfig sc;
    sc.temperature = 0.0f;
    for (uint32_t i = 0; i < n_gen; ++i) {
      auto logits = model.Logits(ids);
      ids.push_back(sampler.Pick(logits, sc));
    }
  };

  double t0 = NowMs();
  std::vector<uint32_t> a = prompt_ids;
  generate(a);
  double ms = NowMs() - t0;

  std::vector<uint32_t> b = prompt_ids;
  generate(b);
  const bool deterministic = (a == b);

  std::vector<uint32_t> gen(a.begin() + prompt_ids.size(), a.end());
  std::string text = tok.Decode(gen);

  printf("[M3.10] synthetic graph: %u layers, hidden %u, vocab %u\n", model.spec().num_hidden_layers,
         model.spec().hidden_size, model.VocabSize());
  printf("  prompt  : \"%s\" -> %zu ids\n", prompt.c_str(), prompt_ids.size());
  printf("  generated ids:");
  for (uint32_t id : gen) printf(" %u", id);
  printf("\n  text    : \"%s\"\n", text.c_str());
  printf("  %.1f ms for %u tokens | deterministic: %s\n", ms, n_gen,
         deterministic ? "BIT-IDENTICAL" : "MISMATCH");

  time_t now = time(nullptr);
  char ts[32]; tm lt{}; localtime_s(&lt, &now); strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%S", &lt);
  std::ofstream jf(out_path, std::ios::binary);
  jf << "{\n  \"tool\": \"Taylormade n22_graph_canary\",\n"
     << "  \"timestamp_local\": \"" << ts << "\",\n"
     << "  \"spec_sha256\": \"" << model.spec().spec_sha256 << "\",\n"
     << "  \"config\": {\"layers\": " << model.spec().num_hidden_layers
     << ", \"hidden\": " << model.spec().hidden_size << ", \"vocab\": " << model.VocabSize()
     << ", \"tokens\": " << n_gen << ", \"seed\": 6700},\n"
     << "  \"prompt\": \"" << prompt << "\",\n  \"generated_ids\": [";
  for (size_t i = 0; i < gen.size(); ++i) jf << gen[i] << (i + 1 < gen.size() ? ", " : "");
  jf << "],\n  \"generated_text\": \"" << text << "\",\n  \"ms\": " << ms
     << ",\n  \"deterministic\": " << (deterministic ? "true" : "false") << "\n}\n";

  return deterministic ? 0 : 4;
}
