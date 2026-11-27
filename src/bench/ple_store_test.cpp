// Taylormade — PLE row store verification.
//
// The store is addressed by row index, so the failure that matters is silent: a
// wrong row returns a plausible 320-byte embedding and the model degrades without
// erroring. This checks byte-exact round trips, the gather path the runtime uses,
// boundary rows, and rejects malformed files.
//
// Usage: n22_ple_store_test <workdir>

#include "pack/ple_store.h"

#include <algorithm>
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

uint16_t RowByteAt(uint64_t row, uint32_t dim) {
  // Deterministic per-row pattern so a wrong row is detectable.
  return static_cast<uint16_t>((row * 2654435761ull + dim * 40503ull) & 0xFFFFull);
}

std::string NarrowStr(const wchar_t* w) {
  int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
  std::string s(static_cast<size_t>(n > 1 ? n - 1 : 0), '\0');
  if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
  return s;
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  std::string workdir = "test_data/verify";
  bool large = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = NarrowStr(argv[i]);
    if (a == "--large") {
      large = true;
      continue;
    }
    workdir = a;
  }
  fs::create_directories(workdir);
  const std::string path = workdir + "/ple_rows_test.pler";

  const uint32_t dim = 160;
  const uint64_t kRows = 50000;

  int pass = 0, total = 0;
  auto check = [&](bool c, const char* what) {
    ++total;
    if (c) ++pass;
    std::printf("[pler] %s: %s\n", c ? "ok  " : "FAIL", what);
    return c;
  };
  bool ok = true;

  // ---------------------------------------------------------------- write
  PleStoreWriter w;
  std::string err;
  if (!w.Open(path, dim, kPleDtypeBf16, err)) {
    std::printf("[pler] FAIL: %s\n", err.c_str());
    return 1;
  }
  {
    // Append in uneven chunks, so chunking cannot hide an offset bug.
    uint64_t row = 0;
    const uint64_t chunks[] = {1, 999, 40000, 5000, 4000};
    std::vector<uint16_t> buf;
    for (uint64_t c : chunks) {
      if (row >= kRows) break;
      const uint64_t n = (row + c > kRows) ? (kRows - row) : c;
      buf.assign(static_cast<size_t>(n * dim), 0);
      for (uint64_t r = 0; r < n; ++r) {
        for (uint32_t d = 0; d < dim; ++d) buf[static_cast<size_t>(r * dim + d)] = RowByteAt(row + r, d);
      }
      if (!w.AppendRows(buf.data(), n, err)) {
        std::printf("[pler] FAIL: append: %s\n", err.c_str());
        return 1;
      }
      row += n;
    }
    if (row != kRows) { std::printf("[pler] FAIL: wrote %llu rows\n", (unsigned long long)row); return 1; }
  }
  if (!w.Close(err)) { std::printf("[pler] FAIL: %s\n", err.c_str()); return 1; }

  // ---------------------------------------------------------------- read back
  PleStoreReader r;
  if (!r.Open(path, err)) { std::printf("[pler] FAIL: open: %s\n", err.c_str()); return 1; }
  ok &= check(r.Header().rows == kRows, "row count round-trips");
  ok &= check(r.Header().dim == dim, "dim round-trips");
  ok &= check(r.RowBytes() == dim * 2ull, "row is dim * 2 bytes");
  ok &= check(r.Header().data_offset % 4096ull == 0, "data offset is page aligned");

  std::vector<uint16_t> all(static_cast<size_t>(kRows * dim), 0);
  ok &= check(r.ReadRows(0, kRows, all.data(), err), "full read succeeds");
  uint64_t mismatches = 0, first_bad = 0;
  for (uint64_t row = 0; row < kRows; ++row) {
    for (uint32_t d = 0; d < dim; ++d) {
      if (all[static_cast<size_t>(row * dim + d)] != RowByteAt(row, d)) {
        if (mismatches == 0) first_bad = row;
        ++mismatches;
      }
    }
  }
  ok &= check(mismatches == 0, "every row reads back byte-exact");
  if (mismatches) std::printf("[pler]   %llu bad values, first bad row %llu\n",
                              (unsigned long long)mismatches, (unsigned long long)first_bad);

  // ---------------------------------------------------------------- boundaries
  {
    std::vector<uint16_t> row(static_cast<size_t>(dim), 0);
    bool bounds_ok = true;
    bounds_ok = bounds_ok && r.ReadRow(0, row.data(), err);
    bounds_ok = bounds_ok && (row[0] == RowByteAt(0, 0));
    bounds_ok = bounds_ok && r.ReadRow(kRows - 1, row.data(), err);
    bounds_ok = bounds_ok && (row[dim - 1] == RowByteAt(kRows - 1, dim - 1));
    std::string e2;
    const bool rejects_past_end = !r.ReadRow(kRows, row.data(), e2);
    ok &= check(bounds_ok, "first and last rows are exact");
    ok &= check(rejects_past_end, "reading past the end is rejected, not clamped");
  }

  // ---------------------------------------------------------------- gather
  {
    const uint64_t idx[16] = {0, 1, 2, 4095, 4096, 12345, 24999, 25000,
                              25001, 33333, 49998, 49999, 7, 123456ull % kRows,
                              (kRows * 3) / 4, 42};
    std::vector<uint16_t> got(16 * dim, 0);
    bool g = r.Gather(idx, 16, got.data(), err);
    for (int i = 0; g && i < 16; ++i) {
      for (uint32_t d = 0; d < dim; ++d) {
        if (got[static_cast<size_t>(i) * dim + d] != RowByteAt(idx[i], d)) { g = false; break; }
      }
    }
    ok &= check(g, "16-index gather matches per-row reads (the runtime access pattern)");
  }

  // ---------------------------------------------------------------- large file
  // std::fseek takes a 32-bit long, so every read past 2 GB failed until the store
  // was moved to 64-bit seeks. Nothing else in this test can catch that: the file has
  // to actually cross the boundary.
  if (large) {
    const std::string lpath = workdir + "/ple_rows_large.pler";
    const uint64_t lrows = 8000000;  // 2.56 GB at 320 bytes/row
    const uint64_t chunk_rows = 65536;

    PleStoreWriter lw;
    std::string le;
    bool lok = lw.Open(lpath, dim, kPleDtypeBf16, le);
    ok &= check(lok, "large store opens for writing");
    if (lok) {
      std::vector<uint16_t> buf(static_cast<size_t>(chunk_rows * dim), 0);
      for (uint64_t r = 0; r < lrows; r += chunk_rows) {
        const uint64_t n = std::min<uint64_t>(chunk_rows, lrows - r);
        for (uint64_t i = 0; i < n; ++i)
          for (uint32_t d = 0; d < dim; ++d)
            buf[static_cast<size_t>(i * dim + d)] = RowByteAt(r + i, d);
        if (!lw.AppendRows(buf.data(), n, le)) {
          lok = false;
          break;
        }
      }
      lok = lok && lw.Close(le);
    }
    ok &= check(lok, "large store written past 2 GB");

    if (lok) {
      PleStoreReader lr;
      std::string le2;
      const bool lopen = lr.Open(lpath, le2);
      ok &= check(lopen, "large store reopens (64-bit size probe)");
      if (lopen) {
        // 2^31 / 320 = 6710886.4, so this straddles the 32-bit seek limit.
        const uint64_t probes[] = {0, 6710885, 6710886, 6710887, lrows - 1};
        bool pok = true;
        std::vector<uint16_t> row(static_cast<size_t>(dim), 0);
        for (uint64_t p : probes) {
          if (!lr.ReadRow(p, row.data(), le2)) {
            pok = false;
            break;
          }
          for (uint32_t d = 0; d < dim; ++d) {
            if (row[d] != RowByteAt(p, d)) {
              pok = false;
              break;
            }
          }
          if (!pok) break;
        }
        ok &= check(pok, "rows either side of the 2 GB boundary are exact");
      }
    }
    std::error_code lec;
    fs::remove(lpath, lec);
  }

  // ---------------------------------------------------------------- negatives
  {
    const std::string junk = workdir + "/ple_rows_junk.pler";
    { std::ofstream o(junk, std::ios::binary); const char t[64] = {1,2,3}; o.write(t, 64); }
    PleStoreReader nr;
    std::string e;
    ok &= check(!nr.Open(junk, e), "garbage file is rejected");

    const std::string trunc = workdir + "/ple_rows_trunc.pler";
    { std::ifstream in(path, std::ios::binary); std::vector<char> head(8192);
      in.read(head.data(), 8192);
      std::ofstream o(trunc, std::ios::binary); o.write(head.data(), in.gcount()); }
    PleStoreReader tr;
    std::string e2;
    ok &= check(!tr.Open(trunc, e2), "truncated payload is rejected, not read as short rows");
    std::error_code ec;
    fs::remove(junk, ec);
    fs::remove(trunc, ec);
  }

  std::printf("\n[pler] %d/%d checks\n", pass, total);
  std::printf("[pler] file %.3f MB for %llu rows x %u dims\n",
              static_cast<double>(fs::file_size(path)) / 1e6,
              static_cast<unsigned long long>(kRows), dim);
  std::printf("[pler] %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
