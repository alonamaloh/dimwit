#include "nn/weights.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <utility>

namespace nn {
namespace {

uint32_t read_u32(std::istream& in) {
  uint32_t v = 0;
  in.read(reinterpret_cast<char*>(&v), sizeof v);
  if (!in) throw std::runtime_error("weights file is truncated");
  return v;
}

}  // namespace

Weights Weights::load(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open weights file: " + path);
  char magic[4];
  in.read(magic, 4);
  if (!in || std::memcmp(magic, "GONN", 4) != 0) {
    throw std::runtime_error("not a weights file: " + path);
  }
  const uint32_t version = read_u32(in);
  if (version != 1 && version != 2) throw std::runtime_error("unsupported weights version: " + path);

  Weights w;
  w.version = static_cast<int>(version);
  w.channels = read_u32(in);
  w.blocks = read_u32(in);
  w.gpool_channels = read_u32(in);
  w.policy_channels = read_u32(in);
  w.ownership_channels = read_u32(in);
  if (version == 2) {
    w.hidden = read_u32(in);
    w.chain_channels = read_u32(in);
  }
  for (int i = 0; i < w.blocks; ++i) w.gpool.push_back(read_u32(in));
  if (version == 2) {
    for (int i = 0; i < w.blocks; ++i) w.chain.push_back(read_u32(in));
  }

  const uint32_t count = read_u32(in);
  for (uint32_t i = 0; i < count; ++i) {
    std::string name(read_u32(in), '\0');
    in.read(name.data(), name.size());
    Tensor t;
    size_t total = 1;
    const uint32_t ndim = read_u32(in);
    for (uint32_t d = 0; d < ndim; ++d) {
      t.shape.push_back(read_u32(in));
      total *= t.shape.back();
    }
    t.data.resize(total);
    in.read(reinterpret_cast<char*>(t.data.data()), total * sizeof(float));
    if (!in) throw std::runtime_error("weights file is truncated: " + path);
    w.tensors.emplace(std::move(name), std::move(t));
  }
  return w;
}

const Tensor& Weights::get(const std::string& name, const std::vector<int>& shape) const {
  const auto it = tensors.find(name);
  if (it == tensors.end()) throw std::runtime_error("weights are missing tensor " + name);
  if (it->second.shape != shape) throw std::runtime_error("unexpected shape for tensor " + name);
  return it->second;
}

}  // namespace nn
