// Taylormade — .n22 header/TOC guard test.
//
// LoadN22File used to memcpy the TOC straight from the blob with no bounds check and no
// agreement check between `num_records` and `toc_bytes`. A corrupt or truncated store
// therefore read past the allocation, or sized an entries vector from an arbitrary count,
// before anything downstream could notice. The stream reader had a partial check but the
// same resize-before-validate order.
//
// Every case below must be rejected by BOTH readers. The valid store is written here, so
// the test needs no model data and no shards.
//
// Usage: n22_toc_guard_test [workdir] [--large]

#include "pack/n22_pack.h"
#include "pack/n22_stream.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace fs = std::filesystem;
using namespace tmade;

namespace {

std::string NarrowStr(const wchar_t* w) {
  int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
  std::string s(static_cast<size_t>(n > 1 ? n - 1 : 0), '\0');
  if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
  return s;
}

std::vector<uint8_t> ReadAll(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) return {};
  const size_t n = static_cast<size_t>(ifs.tellg());
  std::vector<uint8_t> buf(n);
  ifs.seekg(0);
  ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n));
  return buf;
}

bool WriteAll(const std::string& path, const std::vector<uint8_t>& buf) {
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs) return false;
  ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
  return ofs.good();
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  std::string workdir = "test_data/verify";
  for (int i = 1; i < argc; ++i) workdir = NarrowStr(argv[i]);
  fs::create_directories(workdir);

  int pass = 0, total = 0;
  auto check = [&](bool c, const char* what) {
    ++total;
    if (c) ++pass;
    std::printf("[toc] %s: %s\n", c ? "ok  " : "FAIL", what);
    return c;
  };
  bool ok = true;

  const std::string good = workdir + "/toc_guard_good.n22";

  // ---------------------------------------------------------------- build a valid store
  {
    N22StreamWriter w;
    std::string err;
    if (!w.Open(good, "", kN22DefaultTocReserve, err, kN22FlagComplete)) {
      std::printf("[toc] FAIL: open: %s\n", err.c_str());
      return 1;
    }
    std::vector<float> data(64);
    for (int i = 0; i < 3; ++i) {
      for (size_t k = 0; k < data.size(); ++k) data[k] = static_cast<float>((i + 1) * (k % 7) - 3);
      QuantizedTensor qt = QuantizeMatrix("m" + std::to_string(i), data.data(), 4, 16,
                                          QuantType::Q8_G32);
      if (!w.Append(qt, err)) {
        std::printf("[toc] FAIL: append: %s\n", err.c_str());
        return 1;
      }
    }
    if (!w.Close(err)) {
      std::printf("[toc] FAIL: close: %s\n", err.c_str());
      return 1;
    }
  }

  const std::vector<uint8_t> base = ReadAll(good);
  if (base.size() < sizeof(N22FileHeader)) {
    std::printf("[toc] FAIL: fixture too small\n");
    return 1;
  }

  auto header_of = [](const std::vector<uint8_t>& b) {
    N22FileHeader h{};
    std::memcpy(&h, b.data(), sizeof(h));
    return h;
  };
  auto with_header = [&](const N22FileHeader& h) {
    std::vector<uint8_t> b = base;
    std::memcpy(b.data(), &h, sizeof(h));
    return b;
  };

  // ---------------------------------------------------------------- valid store loads
  {
    N22LoadedFile f;
    std::string err;
    ok &= check(LoadN22File(good, f, err, 1ull << 30, true), "valid store loads with LoadN22File");
    N22FileReader r;
    std::string err2;
    ok &= check(r.Open(good, err2, true) && r.Entries().size() == 3,
                "valid store opens with N22FileReader (3 records)");
  }

  const N22FileHeader good_hdr = header_of(base);

  // ---------------------------------------------------------------- each corruption
  struct Case {
    const char* name;
    N22FileHeader h;
    bool truncate;
  };
  std::vector<Case> cases;

  {  // TOC size disagrees with the record count
    N22FileHeader h = good_hdr;
    h.toc_bytes += sizeof(N22RecordEntry);
    cases.push_back({"toc_bytes does not match num_records", h, false});
  }
  {  // record count is absurd but TOC size unchanged
    N22FileHeader h = good_hdr;
    h.num_records = 0xFFFFFFFFu;
    cases.push_back({"num_records is absurd", h, false});
  }
  {  // TOC points past the end of the file
    N22FileHeader h = good_hdr;
    h.toc_offset = base.size() - 8;
    cases.push_back({"toc_offset points past EOF", h, false});
  }
  {  // TOC offset wraps if added naively
    N22FileHeader h = good_hdr;
    h.toc_offset = 0xFFFFFFFFFFFFFF00ull;
    h.toc_bytes = 0x400;
    cases.push_back({"toc_offset near 2^64", h, false});
  }

  for (const auto& c : cases) {
    const std::string path = workdir + "/toc_guard_bad.n22";
    std::vector<uint8_t> b = with_header(c.h);
    if (!WriteAll(path, b)) {
      std::printf("[toc] FAIL: cannot write corrupt fixture\n");
      return 1;
    }
    N22LoadedFile f;
    std::string err;
    const bool rejected = !LoadN22File(path, f, err, 1ull << 30, false);
    N22FileReader r;
    std::string err2;
    const bool rejected_stream = !r.Open(path, err2, false);
    ok &= check(rejected && rejected_stream, c.name);
    if (!rejected) std::printf("[toc]   LoadN22File accepted it\n");
    if (!rejected_stream) std::printf("[toc]   N22FileReader accepted it\n");
  }

  // ---------------------------------------------------------------- truncated file
  {
    const std::string path = workdir + "/toc_guard_trunc.n22";
    std::vector<uint8_t> b(base.begin(), base.end() - 64);
    WriteAll(path, b);
    N22LoadedFile f;
    std::string err;
    const bool rejected = !LoadN22File(path, f, err, 1ull << 30, false);
    N22FileReader r;
    std::string err2;
    ok &= check(rejected && !r.Open(path, err2, false), "truncated file is rejected by both readers");
  }

  // ---------------------------------------------------------------- completeness flag
  {
    N22FileHeader h = good_hdr;
    h.reserved0 = 0u;  // clear kN22FlagComplete
    const std::string path = workdir + "/toc_guard_partial.n22";
    WriteAll(path, with_header(h));
    N22LoadedFile f;
    std::string err;
    const bool refused = !LoadN22File(path, f, err, 1ull << 30, true);
    N22LoadedFile f2;
    std::string err2;
    const bool allowed = LoadN22File(path, f2, err2, 1ull << 30, false);
    ok &= check(refused && allowed,
                "partial store refused when require_complete, accepted when not");
  }

  for (const char* p : {"toc_guard_good.n22", "toc_guard_bad.n22", "toc_guard_trunc.n22",
                        "toc_guard_partial.n22"}) {
    std::error_code ec;
    fs::remove(workdir + "/" + p, ec);
  }

  std::printf("\n[toc] %d/%d checks\n", pass, total);
  std::printf("[toc] %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
