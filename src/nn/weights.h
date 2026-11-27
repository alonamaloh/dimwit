// Inference weights exported by python/gonet/model.py:export_weights.
#pragma once

#include <map>
#include <string>
#include <vector>

namespace nn {

struct Tensor {
  std::vector<int> shape;
  std::vector<float> data;
};

struct Weights {
  int channels = 0, blocks = 0, gpool_channels = 0;
  int policy_channels = 0, ownership_channels = 0;
  std::vector<int> gpool;  // Per block: 1 if it has global pooling.
  std::map<std::string, Tensor> tensors;

  // Version 1 is the batch-norm network. Version 2 is python/gonet/arch.py's SwiGLU network.
  int version = 1;
  int hidden = 0, chain_channels = 0;  // Version 2 only.
  std::vector<int> chain;  // Version 2, per block: 1 if a chain layer follows it.

  // Throws std::runtime_error on a missing or malformed file.
  static Weights load(const std::string& path);
  // Throws if the tensor is missing or its shape differs.
  const Tensor& get(const std::string& name, const std::vector<int>& shape) const;
  bool has(const std::string& name) const { return tensors.count(name) != 0; }
  // The win head's margin scale C, or 0 if these weights have no win head.
  float win_scale() const { return has("win.scale") ? get("win.scale", {1}).data[0] : 0.0f; }
  // The komi and board size the win head was validated for. Size 0 means unknown.
  float win_komi() const { return has("win.komi") ? get("win.komi", {1}).data[0] : 0.0f; }
  int win_board_size() const {
    return has("win.size") ? static_cast<int>(get("win.size", {1}).data[0]) : 0;
  }
  // A final-margin head predicts the whole margin distribution, so it can read any komi.
  bool win_any_komi() const { return has("margin.out.w"); }
  // Input feature planes of the stem: 21, or 26 with the ladder codes (version 2 only).
  int input_features() const {
    return version == 2 && has("stem.w") ? tensors.at("stem.w").shape.back() : 21;
  }
  bool ladder_inputs() const { return input_features() > 21; }
};

}  // namespace nn
