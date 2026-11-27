#pragma once
// Ryzen 5 5600 AVX2 + FMA + F16C Split-Plane Expert Worker (Tier 2 DDR4 -> mapped ReBAR VRAM).

#include "core/model_spec.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace tmade {

struct CpuExpertJob {
  const uint8_t* gate_up_weights = nullptr;
  const uint16_t* gate_up_scales = nullptr;
  QuantType gate_up_q = QuantType::Q4_G32;

  const uint8_t* down_weights = nullptr;
  const uint16_t* down_scales = nullptr;
  QuantType down_q = QuantType::Q4_G32;

  float routing_weight = 0.0f;
};

class CpuAvx2Worker {
 public:
  explicit CpuAvx2Worker(uint32_t num_threads = 0);
  ~CpuAvx2Worker();

  uint32_t ThreadCount() const { return static_cast<uint32_t>(threads_.size()); }

  // Executes jobs asynchronously and accumulates sum(w_i * expert_i(x)) directly into out_accum[hidden_size].
  // Note: out_accum may point directly to mapped ReBAR VRAM (D3D12_HEAP_TYPE_GPU_UPLOAD) or host RAM.
  void StartBatch(const float* x, uint32_t hidden_size, uint32_t inter_size,
                  const CpuExpertJob* jobs, uint32_t num_jobs, float* out_accum);
  void WaitBatch();

 private:
  void WorkerLoop(uint32_t tid);

  std::vector<std::thread> threads_;
  uint32_t num_workers_ = 0;
  std::mutex mtx_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  std::atomic<bool> stop_{false};

  uint64_t batch_gen_ = 0;
  std::atomic<uint64_t> work_gen_{0};
  std::atomic<uint64_t> p2_gen_{0};
  std::atomic<uint32_t> next_p1_tile_{0};
  std::atomic<uint32_t> p1_workers_done_{0};
  std::atomic<uint32_t> next_p2_tile_{0};
  uint32_t active_workers_done_ = 0;

  const float* cur_x_ = nullptr;
  uint32_t cur_H_ = 0;
  uint32_t cur_I_ = 0;
  const CpuExpertJob* cur_jobs_ = nullptr;
  uint32_t cur_num_jobs_ = 0;
  float* cur_out_ = nullptr;

  std::vector<float> job_act_;
};

}  // namespace tmade
