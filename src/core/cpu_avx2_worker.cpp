#include "core/cpu_avx2_worker.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace tmade {

namespace {

inline float CvtF16(uint16_t h) {
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline float Hsum256(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(s);
  __m128 sums = _mm_add_ps(s, shuf);
  shuf = _mm_movehl_ps(shuf, sums);
  sums = _mm_add_ss(sums, shuf);
  return _mm_cvtss_f32(sums);
}

float DotQ4_G32_Avx2(const uint8_t* w_row, const uint16_t* s_row, const float* x, uint32_t K) {
  uint32_t G = K / 32u;
  const __m256i sh_nibble = _mm256_set_epi32(28, 24, 20, 16, 12, 8, 4, 0);
  const __m256i mask_f = _mm256_set1_epi32(0x0F);
  const __m256i zp8 = _mm256_set1_epi32(8);
  __m256 total = _mm256_setzero_ps();

  for (uint32_t b = 0; b < G; ++b) {
    const uint32_t* q4 = reinterpret_cast<const uint32_t*>(w_row + b * 16u);
    const float* xp = x + b * 32u;
    float sc = CvtF16(s_row[b]);
    __m256 vsc = _mm256_set1_ps(sc);

    __m256 blk = _mm256_setzero_ps();
    for (int w = 0; w < 4; ++w) {
      __m256i vw = _mm256_set1_epi32(static_cast<int>(q4[w]));
      __m256i nib = _mm256_and_si256(_mm256_srlv_epi32(vw, sh_nibble), mask_f);
      __m256 qf = _mm256_cvtepi32_ps(_mm256_sub_epi32(nib, zp8));
      blk = _mm256_fmadd_ps(qf, _mm256_loadu_ps(xp + w * 8), blk);
    }
    total = _mm256_fmadd_ps(blk, vsc, total);
  }
  return Hsum256(total);
}

void Dot4RowsQ4_G32_Avx2(const uint8_t* w_base, uint32_t row_w_bytes, const uint16_t* s_base,
                         uint32_t G, const float* x, float out4[4]) {
  const __m256i sh_nibble = _mm256_set_epi32(28, 24, 20, 16, 12, 8, 4, 0);
  const __m256i mask_f = _mm256_set1_epi32(0x0F);
  const __m256i zp8 = _mm256_set1_epi32(8);

  const uint8_t* wr0 = w_base;
  const uint8_t* wr1 = w_base + row_w_bytes;
  const uint8_t* wr2 = w_base + 2u * row_w_bytes;
  const uint8_t* wr3 = w_base + 3u * row_w_bytes;
  const uint16_t* sr0 = s_base;
  const uint16_t* sr1 = s_base + G;
  const uint16_t* sr2 = s_base + 2u * G;
  const uint16_t* sr3 = s_base + 3u * G;

  __m256 tot0 = _mm256_setzero_ps();
  __m256 tot1 = _mm256_setzero_ps();
  __m256 tot2 = _mm256_setzero_ps();
  __m256 tot3 = _mm256_setzero_ps();

  for (uint32_t b = 0; b < G; ++b) {
    const float* xp = x + b * 32u;
    __m256 vx0 = _mm256_loadu_ps(xp + 0);
    __m256 vx1 = _mm256_loadu_ps(xp + 8);
    __m256 vx2 = _mm256_loadu_ps(xp + 16);
    __m256 vx3 = _mm256_loadu_ps(xp + 24);

    auto dot_blk = [&](const uint32_t* q4) -> __m256 {
      __m256i v0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(q4[0])), sh_nibble), mask_f);
      __m256i v1 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(q4[1])), sh_nibble), mask_f);
      __m256i v2 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(q4[2])), sh_nibble), mask_f);
      __m256i v3 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(q4[3])), sh_nibble), mask_f);
      __m256 blk = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(v0, zp8)), vx0);
      blk = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(v1, zp8)), vx1, blk);
      blk = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(v2, zp8)), vx2, blk);
      blk = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(v3, zp8)), vx3, blk);
      return blk;
    };

    uint32_t boff = b * 16u;
    tot0 = _mm256_fmadd_ps(dot_blk(reinterpret_cast<const uint32_t*>(wr0 + boff)), _mm256_set1_ps(CvtF16(sr0[b])), tot0);
    tot1 = _mm256_fmadd_ps(dot_blk(reinterpret_cast<const uint32_t*>(wr1 + boff)), _mm256_set1_ps(CvtF16(sr1[b])), tot1);
    tot2 = _mm256_fmadd_ps(dot_blk(reinterpret_cast<const uint32_t*>(wr2 + boff)), _mm256_set1_ps(CvtF16(sr2[b])), tot2);
    tot3 = _mm256_fmadd_ps(dot_blk(reinterpret_cast<const uint32_t*>(wr3 + boff)), _mm256_set1_ps(CvtF16(sr3[b])), tot3);
  }
  out4[0] = Hsum256(tot0);
  out4[1] = Hsum256(tot1);
  out4[2] = Hsum256(tot2);
  out4[3] = Hsum256(tot3);
}

float DotQ3_G32_Avx2(const uint8_t* w_row, const uint16_t* s_row, const float* x, uint32_t K) {
  uint32_t G = K / 32u;
  const __m256i sh_lo = _mm256_set_epi32(14, 12, 10, 8, 6, 4, 2, 0);
  const __m256i sh_hi = _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0);
  const __m256i mask3 = _mm256_set1_epi32(3);
  const __m256i mask4 = _mm256_set1_epi32(4);
  const __m256i zp4 = _mm256_set1_epi32(4);
  __m256 total = _mm256_setzero_ps();

  for (uint32_t b = 0; b < G; ++b) {
    const uint32_t* q3 = reinterpret_cast<const uint32_t*>(w_row + b * 12u);
    uint32_t u0 = q3[0], u1 = q3[1], u2 = q3[2];
    const float* xp = x + b * 32u;
    float sc = CvtF16(s_row[b]);
    __m256 vsc = _mm256_set1_ps(sc);

    auto chunk8 = [&](uint32_t lo_word, uint32_t hi_word) -> __m256 {
      __m256i lo = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(lo_word)), sh_lo), mask3);
      __m256i hi = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(hi_word)), sh_hi), mask4);
      return _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_or_si256(lo, hi), zp4));
    };

    __m256 blk = _mm256_mul_ps(chunk8(u0, u2 << 2), _mm256_loadu_ps(xp + 0));
    blk = _mm256_fmadd_ps(chunk8(u0 >> 16, u2 >> 6), _mm256_loadu_ps(xp + 8), blk);
    blk = _mm256_fmadd_ps(chunk8(u1, u2 >> 14), _mm256_loadu_ps(xp + 16), blk);
    blk = _mm256_fmadd_ps(chunk8(u1 >> 16, u2 >> 22), _mm256_loadu_ps(xp + 24), blk);
    total = _mm256_fmadd_ps(blk, vsc, total);
  }
  return Hsum256(total);
}

void Dot4RowsQ3_G32_Avx2(const uint8_t* w_base, uint32_t row_w_bytes, const uint16_t* s_base,
                         uint32_t G, const float* x, float out4[4]) {
  const __m256i sh_lo = _mm256_set_epi32(14, 12, 10, 8, 6, 4, 2, 0);
  const __m256i sh_hi = _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0);
  const __m256i mask3 = _mm256_set1_epi32(3);
  const __m256i mask4 = _mm256_set1_epi32(4);
  const __m256i zp4 = _mm256_set1_epi32(4);

  const uint8_t* wr0 = w_base;
  const uint8_t* wr1 = w_base + row_w_bytes;
  const uint8_t* wr2 = w_base + 2u * row_w_bytes;
  const uint8_t* wr3 = w_base + 3u * row_w_bytes;
  const uint16_t* sr0 = s_base;
  const uint16_t* sr1 = s_base + G;
  const uint16_t* sr2 = s_base + 2u * G;
  const uint16_t* sr3 = s_base + 3u * G;

  __m256 tot0 = _mm256_setzero_ps();
  __m256 tot1 = _mm256_setzero_ps();
  __m256 tot2 = _mm256_setzero_ps();
  __m256 tot3 = _mm256_setzero_ps();

  for (uint32_t b = 0; b < G; ++b) {
    const float* xp = x + b * 32u;
    __m256 vx0 = _mm256_loadu_ps(xp + 0);
    __m256 vx1 = _mm256_loadu_ps(xp + 8);
    __m256 vx2 = _mm256_loadu_ps(xp + 16);
    __m256 vx3 = _mm256_loadu_ps(xp + 24);

    auto chunk8 = [&](uint32_t lo_word, uint32_t hi_word) -> __m256 {
      __m256i lo = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(lo_word)), sh_lo), mask3);
      __m256i hi = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(hi_word)), sh_hi), mask4);
      return _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_or_si256(lo, hi), zp4));
    };

    auto dot_blk = [&](const uint32_t* q3) -> __m256 {
      uint32_t u0 = q3[0], u1 = q3[1], u2 = q3[2];
      __m256 blk = _mm256_mul_ps(chunk8(u0, u2 << 2), vx0);
      blk = _mm256_fmadd_ps(chunk8(u0 >> 16, u2 >> 6), vx1, blk);
      blk = _mm256_fmadd_ps(chunk8(u1, u2 >> 14), vx2, blk);
      blk = _mm256_fmadd_ps(chunk8(u1 >> 16, u2 >> 22), vx3, blk);
      return blk;
    };

    uint32_t boff = b * 12u;
    tot0 = _mm256_fmadd_ps(dot_blk(reinterpret_cast<const uint32_t*>(wr0 + boff)), _mm256_set1_ps(CvtF16(sr0[b])), tot0);
    tot1 = _mm256_fmadd_ps(dot_blk(reinterpret_cast<const uint32_t*>(wr1 + boff)), _mm256_set1_ps(CvtF16(sr1[b])), tot1);
    tot2 = _mm256_fmadd_ps(dot_blk(reinterpret_cast<const uint32_t*>(wr2 + boff)), _mm256_set1_ps(CvtF16(sr2[b])), tot2);
    tot3 = _mm256_fmadd_ps(dot_blk(reinterpret_cast<const uint32_t*>(wr3 + boff)), _mm256_set1_ps(CvtF16(sr3[b])), tot3);
  }
  out4[0] = Hsum256(tot0);
  out4[1] = Hsum256(tot1);
  out4[2] = Hsum256(tot2);
  out4[3] = Hsum256(tot3);
}

void GemvRangeAvx2(const uint8_t* W, const uint16_t* S, QuantType q, const float* x, float* y,
                   uint32_t r_begin, uint32_t r_end, uint32_t K, bool accum, float scale_out) {
  uint32_t G = K / 32u;
  uint32_t row_w_bytes = G * ((q == QuantType::Q4_G32) ? 16u : 12u);
  uint32_t r = r_begin;
  for (; r + 4u <= r_end; r += 4u) {
    const uint8_t* wr = W + static_cast<size_t>(r) * row_w_bytes;
    const uint16_t* sr = S + static_cast<size_t>(r) * G;
    float out4[4]{};
    if (q == QuantType::Q4_G32) Dot4RowsQ4_G32_Avx2(wr, row_w_bytes, sr, G, x, out4);
    else Dot4RowsQ3_G32_Avx2(wr, row_w_bytes, sr, G, x, out4);
    uint32_t off = r - r_begin;
    if (accum) {
      for (int i = 0; i < 4; ++i) y[off + i] += out4[i] * scale_out;
    } else {
      for (int i = 0; i < 4; ++i) y[off + i] = out4[i] * scale_out;
    }
  }
  for (; r < r_end; ++r) {
    const uint8_t* wr = W + static_cast<size_t>(r) * row_w_bytes;
    const uint16_t* sr = S + static_cast<size_t>(r) * G;
    float d = (q == QuantType::Q4_G32) ? DotQ4_G32_Avx2(wr, sr, x, K) : DotQ3_G32_Avx2(wr, sr, x, K);
    uint32_t off = r - r_begin;
    if (accum) y[off] += d * scale_out;
    else y[off] = d * scale_out;
  }
}

}  // namespace

CpuAvx2Worker::CpuAvx2Worker(uint32_t num_threads) {
  uint32_t n = num_threads;
  if (n == 0) {
    uint32_t hw = std::thread::hardware_concurrency();
    n = (hw > 2u) ? std::clamp<uint32_t>(hw - 2u, 6u, 10u) : 6u;
  }
  // num_workers_ must be fixed before any thread starts: reading threads_.size()
  // from inside a starting worker raced with the vector growing (UB) and could
  // leave the phase barrier waiting for a count that never arrives.
  num_workers_ = n;
  for (uint32_t i = 0; i < n; ++i) {
    threads_.emplace_back(&CpuAvx2Worker::WorkerLoop, this, i);
  }
  // WaitBatch() before any StartBatch() must not block: start "idle-complete".
  // StartBatch resets this to 0 for each new batch; workers increment back to
  // num_workers_ when done. (KV/GDN rollback calls WaitBatch at clean boundaries.)
  active_workers_done_ = n;
}

CpuAvx2Worker::~CpuAvx2Worker() {
  {
    std::lock_guard<std::mutex> lk(mtx_);
    stop_.store(true, std::memory_order_release);
    ++batch_gen_;
    work_gen_.store(batch_gen_, std::memory_order_release);
    p2_gen_.store(batch_gen_, std::memory_order_release);
  }
  cv_work_.notify_all();
  for (auto& t : threads_) {
    if (t.joinable()) t.join();
  }
}

void CpuAvx2Worker::StartBatch(const float* x, uint32_t hidden_size, uint32_t inter_size,
                               const CpuExpertJob* jobs, uint32_t num_jobs, float* out_accum) {
  {
    std::lock_guard<std::mutex> lk(mtx_);
    cur_x_ = x;
    cur_H_ = hidden_size;
    cur_I_ = inter_size;
    cur_jobs_ = jobs;
    cur_num_jobs_ = num_jobs;
    cur_out_ = out_accum;
    size_t need_act = static_cast<size_t>(std::max(num_jobs, 1u)) * inter_size;
    if (job_act_.size() < need_act) job_act_.resize(need_act);
    next_p1_tile_.store(0, std::memory_order_relaxed);
    p1_workers_done_.store(0, std::memory_order_relaxed);
    next_p2_tile_.store(0, std::memory_order_relaxed);
    active_workers_done_ = 0;
    ++batch_gen_;
    work_gen_.store(batch_gen_, std::memory_order_release);
  }
  cv_work_.notify_all();
}

void CpuAvx2Worker::WaitBatch() {
  std::unique_lock<std::mutex> lk(mtx_);
  cv_done_.wait(lk, [&] { return active_workers_done_ >= threads_.size(); });
}

void CpuAvx2Worker::WorkerLoop(uint32_t /*tid*/) {
  constexpr uint32_t kTile = 32u;
  uint64_t seen_gen = 0;
  const uint32_t num_workers = num_workers_;

  while (true) {
    // Wait for a new generation under the mutex. The old spin-then-wait path could
    // fall through with cur_gen == seen_gen and re-run the same batch, which broke
    // the phase-1 barrier (p1_workers_done_ past num_workers) and hung the pool.
    uint64_t cur_gen = 0;
    {
      std::unique_lock<std::mutex> lk(mtx_);
      cv_work_.wait(lk, [&] {
        return stop_.load(std::memory_order_relaxed) || batch_gen_ != seen_gen;
      });
      if (stop_.load(std::memory_order_relaxed)) return;
      cur_gen = batch_gen_;
    }
    seen_gen = cur_gen;

    uint32_t H = cur_H_;
    uint32_t I = cur_I_;
    uint32_t njobs = cur_num_jobs_;
    uint32_t tiles_per_job_p1 = (I + kTile - 1u) / kTile;
    uint32_t total_p1 = njobs * tiles_per_job_p1;

    // Phase 1: Parallel 32-row tiles over gate + up + SwiGLU across all jobs
    while (true) {
      uint32_t t = next_p1_tile_.fetch_add(1, std::memory_order_relaxed);
      if (t >= total_p1) break;
      uint32_t j = t / tiles_per_job_p1;
      uint32_t r0 = (t % tiles_per_job_p1) * kTile;
      uint32_t r1 = std::min(r0 + kTile, I);
      uint32_t cnt = r1 - r0;
      const auto& job = cur_jobs_[j];

      float gbuf[kTile]{};
      float ubuf[kTile]{};
      GemvRangeAvx2(job.gate_up_weights, job.gate_up_scales, job.gate_up_q, cur_x_, gbuf, r0, r1, H, false, 1.0f);
      GemvRangeAvx2(job.gate_up_weights, job.gate_up_scales, job.gate_up_q, cur_x_, ubuf, I + r0, I + r1, H, false, 1.0f);

      float* act_dst = job_act_.data() + static_cast<size_t>(j) * I + r0;
      for (uint32_t k = 0; k < cnt; ++k) {
        float g = gbuf[k];
        float sg = g / (1.0f + std::exp(-std::clamp(g, -40.0f, 40.0f)));
        act_dst[k] = sg * ubuf[k];
      }
    }

    // Barrier between Phase 1 and Phase 2
    uint32_t d1 = p1_workers_done_.fetch_add(1, std::memory_order_acq_rel) + 1u;
    if (d1 == num_workers) {
      p2_gen_.store(seen_gen, std::memory_order_release);
    } else {
      while (p2_gen_.load(std::memory_order_acquire) < seen_gen && !stop_.load(std::memory_order_relaxed)) {
        _mm_pause();
      }
    }

    // Phase 2: Parallel 32-row tiles over down_proj + weighted sum directly into cur_out_
    uint32_t total_p2 = (H + kTile - 1u) / kTile;
    while (true) {
      uint32_t t = next_p2_tile_.fetch_add(1, std::memory_order_relaxed);
      if (t >= total_p2) break;
      uint32_t r0 = t * kTile;
      uint32_t r1 = std::min(r0 + kTile, H);
      uint32_t cnt = r1 - r0;

      float acc32[kTile]{};
      for (uint32_t j = 0; j < njobs; ++j) {
        const auto& job = cur_jobs_[j];
        const float* act = job_act_.data() + static_cast<size_t>(j) * I;
        GemvRangeAvx2(job.down_weights, job.down_scales, job.down_q, act, acc32, r0, r1, I, true, job.routing_weight);
      }
      float* out_p = cur_out_ + r0;
      for (uint32_t k = 0; k < cnt; ++k) {
        out_p[k] = acc32[k];
      }
    }
    _mm_sfence();

    std::lock_guard<std::mutex> lk(mtx_);
    ++active_workers_done_;
    if (active_workers_done_ >= num_workers) {
      cv_done_.notify_one();
    }
  }
}

}  // namespace tmade
