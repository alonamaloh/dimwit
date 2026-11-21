// GTP engine. Run with no arguments for usage.
#include <cstdio>
#include <exception>
#include <iostream>
#include <map>
#include <string>

#include "gtp/gtp.h"
#include "nn/cuda_backend.h"
#include "nn/weights.h"

namespace {

const char* const kUsage =
    "usage: gtp --weights FILE [--visits 800] [--size 9] [--komi 7.5] [--seed 1] [--quiet 1]\n"
    "  [--threads 8] [--inflight 128] [--inflight-scale S] [--batch 64] [--lanes 2]\n"
    "  [--collisions 32] [--batch-wait-ms 0.3] [--early-stop 1]\n"
    "  [--move-seconds S]  fixed time per move, overriding the game clock\n";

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
    take("move-seconds", [&](const std::string& v) { options.move_seconds = std::stod(v); });
    take("threads", [&](const std::string& v) { options.parallel.threads = std::stoi(v); });
    take("inflight", [&](const std::string& v) { options.parallel.inflight = std::stoi(v); });
    take("inflight-scale", [&](const std::string& v) { options.parallel.inflight_scale = std::stod(v); });
    take("collisions", [&](const std::string& v) { options.parallel.collision_limit = std::stoi(v); });
    take("early-stop", [&](const std::string& v) { options.parallel.early_stop = v != "0"; });
    take("batch", [&](const std::string& v) { options.parallel.batch = std::stoi(v); });
    take("lanes", [&](const std::string& v) { options.parallel.lanes = std::stoi(v); });
    take("batch-wait-ms", [&](const std::string& v) { options.parallel.batch_wait_ms = std::stod(v); });
    if (!args.empty()) {
      std::fprintf(stderr, "unknown option --%s\n%s", args.begin()->first.c_str(), kUsage);
      return 2;
    }
    if (options.board_size < 2 || options.board_size > go::kMaxSize) {
      std::fputs("board size must be between 2 and 19\n", stderr);
      return 2;
    }

    const nn::Weights weights = nn::Weights::load(weights_path);
    nn::CudaBackend backend(weights);
    gtp::Engine engine(backend, options);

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
