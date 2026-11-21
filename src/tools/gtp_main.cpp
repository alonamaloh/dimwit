// GTP engine. Usage: gtp --weights FILE [--visits 800] [--size 9] [--komi 7.5] [--seed 1] [--quiet 1]
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "gtp/gtp.h"
#include "nn/cuda_net.h"
#include "nn/features.h"
#include "nn/weights.h"

namespace {

const char* const kUsage =
    "usage: gtp --weights FILE [--visits 800] [--size 9] [--komi 7.5] [--seed 1] [--quiet 1]\n";

class NetEvaluator final : public gtp::Evaluator {
 public:
  NetEvaluator(const nn::Weights& weights, uint64_t seed) : weights_(weights), rng_(seed) {}

  void set_board_size(int n) override {
    if (n == n_) return;
    net_.reset();  // Release the old GPU buffers first.
    net_ = std::make_unique<nn::CudaNet>(weights_, n, 1);
    symmetries_ = std::make_unique<nn::Symmetries>(n);
    n_ = n;
  }

  void evaluate(const go::Game& game, const go::PointMask& superko, std::vector<float>& policy,
                float& score) override {
    const uint16_t* map = symmetries_->get(static_cast<int>(rng_() % nn::kNumSymmetries));
    nn::encode_raw(game, superko, map, net_->spatial(0), net_->global(0));
    net_->forward(1);
    const int area = n_ * n_;
    const float* out = net_->policy(0);
    policy.resize(area + 1);
    for (int i = 0; i < area; ++i) policy[i] = out[map[i]];
    policy[area] = out[area];
    score = net_->score(0);
  }

 private:
  const nn::Weights& weights_;
  std::mt19937_64 rng_;
  int n_ = 0;
  std::unique_ptr<nn::CudaNet> net_;
  std::unique_ptr<nn::Symmetries> symmetries_;
};

}  // namespace

int main(int argc, char** argv) {
  std::map<std::string, std::string> args;
  for (int i = 1; i < argc; i += 2) {
    const std::string key = argv[i];
    if (key.rfind("--", 0) != 0 || i + 1 >= argc) {
      std::fputs(kUsage, stderr);
      return 2;
    }
    args[key.substr(2)] = argv[i + 1];
  }
  if (!args.count("weights")) {
    std::fputs(kUsage, stderr);
    return 2;
  }

  try {
    gtp::Options options;
    options.verbose = true;
    const std::string weights_path = args["weights"];
    args.erase("weights");
    const auto take = [&args](const char* name, auto&& assign) {
      const auto it = args.find(name);
      if (it == args.end()) return;
      assign(it->second);
      args.erase(it);
    };
    take("visits", [&](const std::string& v) { options.visits = std::stoi(v); });
    take("size", [&](const std::string& v) { options.board_size = std::stoi(v); });
    take("komi", [&](const std::string& v) { options.komi = std::stod(v); });
    take("seed", [&](const std::string& v) { options.seed = std::stoull(v); });
    take("quiet", [&](const std::string& v) { options.verbose = v == "0"; });
    if (!args.empty()) {
      std::fprintf(stderr, "unknown option --%s\n%s", args.begin()->first.c_str(), kUsage);
      return 2;
    }
    if (options.board_size < 2 || options.board_size > go::kMaxSize) {
      std::fputs("board size must be between 2 and 19\n", stderr);
      return 2;
    }

    const nn::Weights weights = nn::Weights::load(weights_path);
    NetEvaluator evaluator(weights, options.seed);
    gtp::Engine engine(evaluator, options);

    std::string line;
    while (!engine.finished() && std::getline(std::cin, line)) {
      const std::string response = engine.handle_line(line);
      if (response.empty()) continue;
      std::cout << response << std::flush;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
