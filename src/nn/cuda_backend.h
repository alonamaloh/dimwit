// Connects the concurrent search to the hand-written CUDA network.
#pragma once

#include <cstdint>
#include <memory>

#include "nn/cuda_net.h"
#include "nn/weights.h"
#include "search/parallel.h"

namespace nn {

class CudaLane final : public search::InferenceLane {
 public:
  CudaLane(const Weights& weights, int board_size, int max_batch)
      : net_(weights, board_size, max_batch) {}

  int16_t* spatial(int i) override { return net_.spatial(i); }
  float* global(int i) override { return net_.global(i); }
  void forward(int batch) override { net_.forward(batch); }
  const float* policy(int i) const override { return net_.policy(i); }
  float score(int i) const override { return net_.score(i); }

 private:
  CudaNet net_;
};

class CudaBackend final : public search::InferenceBackend {
 public:
  explicit CudaBackend(const Weights& weights) : weights_(weights) {}

  std::unique_ptr<search::InferenceLane> create_lane(int board_size, int max_batch) override {
    return std::make_unique<CudaLane>(weights_, board_size, max_batch);
  }

 private:
  const Weights& weights_;
};

}  // namespace nn
