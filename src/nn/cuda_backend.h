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
  const float* ownership(int i) const override { return net_.ownership(i); }
  void set_komi(int i, float komi_for_mover) override { net_.set_komi(i, komi_for_mover); }
  float win(int i) const override { return net_.win(i); }

 private:
  CudaNet net_;
};

class CudaBackend final : public search::InferenceBackend {
 public:
  explicit CudaBackend(const Weights& weights) : weights_(weights) {}

  std::unique_ptr<search::InferenceLane> create_lane(int board_size, int max_batch) override {
    return std::make_unique<CudaLane>(weights_, board_size, max_batch);
  }
  double win_scale() const override { return weights_.win_scale(); }
  double win_komi() const override { return weights_.win_komi(); }
  int win_board_size() const override { return weights_.win_board_size(); }
  bool win_any_komi() const override { return weights_.win_any_komi(); }
  bool ladder_inputs() const override { return weights_.ladder_inputs(); }

 private:
  const Weights& weights_;
};

}  // namespace nn
