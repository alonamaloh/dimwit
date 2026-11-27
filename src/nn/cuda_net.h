// GPU inference for the network in python/gonet/model.py.
#pragma once

#include <cstdint>
#include <memory>

#include "nn/weights.h"

namespace nn {

// One instance serves one board size from one thread. Create one per thread.
class CudaNet {
 public:
  CudaNet(const Weights& weights, int board_size, int max_batch);
  ~CudaNet();
  CudaNet(const CudaNet&) = delete;
  CudaNet& operator=(const CudaNet&) = delete;

  int board_size() const;
  int max_batch() const;

  // Inputs to fill before forward(): see features.h for the layout.
  int16_t* spatial(int i);  // [kRawPlanes][n*n] for batch entry i.
  float* global(int i);     // [kNumGlobal] for batch entry i.
  // Komi for entry i: positive when the player to move gives it. Needs a win head.
  // The next forward() computes the head only if this was called for its entries.
  void set_komi(int i, float komi_for_mover);

  // Evaluates entries [0, batch). Throws std::runtime_error on a CUDA failure.
  void forward(int batch);

  const float* policy(int i) const;  // [n*n + 1] logits, pass last.
  const float* ownership(int i) const;  // [n*n] logits; tanh gives the owner, +1 is the mover.
  float score(int i) const;  // Expected score margin for the mover: sum of tanh(ownership).
  bool has_win() const;
  bool ladder_inputs() const;  // The network reads the ladder plane of the inputs.
  float win(int i) const;  // Win prediction for the mover in [-1, 1]. Needs a win head.

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace nn
