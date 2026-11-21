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

  // Throws std::runtime_error on a missing or malformed file.
  static Weights load(const std::string& path);
  // Throws if the tensor is missing or its shape differs.
  const Tensor& get(const std::string& name, const std::vector<int>& shape) const;
};

}  // namespace nn
