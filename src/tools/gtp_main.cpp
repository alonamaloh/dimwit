// GTP engine. Run with no arguments for usage.
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>

#include "gtp/gtp.h"
#include "nn/cuda_backend.h"
#include "nn/weights.h"

namespace {

const char* const kUsage =
    "usage: gtp --weights FILE [--visits N] [--size 9] [--komi 7.5] [--seed 1] [--quiet 1]\n"
    "  [--threads 8] [--inflight 128] [--inflight-scale S] [--batch 64] [--lanes 2]\n"
    "  [--collisions 32] [--batch-wait-ms 0.3] [--early-stop 1] [--max-tree-gb 8]\n"
    "  --visits limits root visits. By default there is no limit under a clock, and 800\n"
    "  visits without one.\n"
    "  [--move-seconds S]  fixed time per move, overriding the game clock\n"
    "  [--clock-reserve 3]  seconds of the clock never planned for\n"
    "  [--moves-to-plan 12]  a 9x9 sudden-death move may use 1/N of the usable clock\n"
    "  [--unsettled-extension 1]  budget multiplier while a visited move has a higher\n"
    "  mean than the most-visited one\n"
    "  [--win-weight 0]  K: maximize (margin + K * win) * C / (K + C). K > 0 needs a win head\n"
    "  [--policy-temperature 1] [--uniform-prior 0]  priors are (1 - U) * softmax(logits / T)\n"
    "  + U / legal moves\n"
    "  [--exploration 2.5]  how much the search explores, per standard deviation of value\n"
    "  [--fixed-sigma-prior 1]  0: below the root, a node starts from its parent's spread (the original)\n"
    "  [--constant-sigma 0]  when positive, the exploration scale in points at every node (plain PUCT)\n"
    "  [--sigma-min 0.5]  floor on the exploration scale, in points\n"
    "  [--exploration-growth 0] [--exploration-base 1000]  the constant grows as growth * log(1 + N / base)\n"
    "  [--fpu-reduction 0.5]  first-play value of an unvisited move: the node's value minus R value\n"
    "  standard deviations, scaled by the square root of the visited prior\n"
    "  [--ponder 0]  keep searching while the opponent thinks. Needs a clock and no --visits\n"
    "  [--analysis-dir DIR]  record each game's analysis for python/tools/watch.py\n"
    "  [--monitor-ms 1000]  how often a running search is reported there\n"
    "  [--send-analysis 0]  offer cgos-genmove_analyze, which publishes the analysis on CGOS\n"
    "  [--human-scoring 0]  for play against people: score finished games with the stones the\n"
    "  network judges dead removed, and pass on ties (dimwit-human_scoring on|off toggles it)\n"
    "  [--settled-pass-prior 0.1]  with it, the least prior the root's pass is searched with\n"
    "  [--settled-pass-bonus 0.3]  with human scoring: points added to passing in the root's search once the game is\n"
    "  settled (every point's ownership within 0.1 of -1, 0 or 1), so the engine passes first, as people do\n"
    "  [--resign-settled 0]  for CGOS: resign when nothing is left to play (ending now, with the stones\n"
    "  the network judges dead removed, is worth the searched move), that result loses, and every\n"
    "  point's ownership is within 0.1 of -1, 0 or 1\n"
    "  [--resign-below 0] [--resign-moves 10]  for CGOS: resign after that many own moves in a row with the\n"
    "  win probability below the threshold (e.g. 0.005); needs --win-weight > 0 and analysis\n";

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
    take("clock-reserve", [&](const std::string& v) {
      options.clock_reserve_seconds = std::stod(v);
      if (!(options.clock_reserve_seconds >= 0 && options.clock_reserve_seconds <= 3600)) {
        throw std::invalid_argument("--clock-reserve must be in [0, 3600]");
      }
    });
    take("moves-to-plan", [&](const std::string& v) {
      options.moves_to_plan = std::stod(v);
      if (!(options.moves_to_plan >= 1)) throw std::invalid_argument("--moves-to-plan must be at least 1");
    });
    take("unsettled-extension", [&](const std::string& v) {
      options.unsettled_extension = std::stod(v);
      if (!(options.unsettled_extension >= 1 && options.unsettled_extension <= 100)) {
        throw std::invalid_argument("--unsettled-extension must be in [1, 100]");
      }
    });
    take("win-weight", [&](const std::string& v) {
      options.win_weight = std::stod(v);
      if (!(options.win_weight >= 0 && options.win_weight <= 1000)) {
        throw std::invalid_argument("--win-weight must be in [0, 1000]");
      }
    });
    take("ponder", [&](const std::string& v) { options.ponder = v != "0"; });
    take("analysis-dir", [&](const std::string& v) { options.analysis_dir = v; });
    take("monitor-ms", [&](const std::string& v) { options.monitor_ms = std::max(50, std::stoi(v)); });
    take("send-analysis", [&](const std::string& v) { options.send_analysis = v != "0"; });
    take("human-scoring", [&](const std::string& v) { options.human_scoring = v != "0"; });
    take("resign-settled", [&](const std::string& v) { options.resign_settled = v != "0"; });
    take("settled-pass-bonus", [&](const std::string& v) { options.settled_pass_bonus = std::stod(v); });
    take("settled-pass-prior", [&](const std::string& v) { options.settled_pass_prior = std::stod(v); });
    take("resign-below", [&](const std::string& v) {
      options.resign_below = std::stod(v);
      if (!(options.resign_below >= 0 && options.resign_below < 0.5)) throw std::invalid_argument("--resign-below must be in [0, 0.5)");
    });
    take("resign-moves", [&](const std::string& v) {
      options.resign_moves = std::stoi(v);
      if (options.resign_moves < 1) throw std::invalid_argument("--resign-moves must be at least 1");
    });
    take("threads", [&](const std::string& v) { options.parallel.threads = std::stoi(v); });
    take("inflight", [&](const std::string& v) { options.parallel.inflight = std::stoi(v); });
    take("inflight-scale", [&](const std::string& v) { options.parallel.inflight_scale = std::stod(v); });
    take("collisions", [&](const std::string& v) { options.parallel.collision_limit = std::stoi(v); });
    take("early-stop", [&](const std::string& v) { options.parallel.early_stop = v != "0"; });
    take("batch", [&](const std::string& v) { options.parallel.batch = std::stoi(v); });
    take("lanes", [&](const std::string& v) { options.parallel.lanes = std::stoi(v); });
    take("batch-wait-ms", [&](const std::string& v) { options.parallel.batch_wait_ms = std::stod(v); });
    take("policy-temperature", [&](const std::string& v) {
      options.search.policy_temperature = std::stod(v);
      if (!(options.search.policy_temperature > 0 && options.search.policy_temperature <= 100)) {
        throw std::invalid_argument("--policy-temperature must be in (0, 100]");
      }
    });
    take("uniform-prior", [&](const std::string& v) {
      options.search.uniform_prior = std::stod(v);
      if (!(options.search.uniform_prior >= 0 && options.search.uniform_prior < 1)) {
        throw std::invalid_argument("--uniform-prior must be in [0, 1)");
      }
    });
    take("fixed-sigma-prior", [&](const std::string& v) { options.search.fixed_sigma_prior = v != "0"; });
    take("constant-sigma", [&](const std::string& v) {
      options.search.constant_sigma = std::stod(v);
      if (!(options.search.constant_sigma >= 0 && options.search.constant_sigma <= 1000)) {
        throw std::invalid_argument("--constant-sigma must be in [0, 1000]");
      }
    });
    take("sigma-min", [&](const std::string& v) {
      options.search.sigma_min = std::stod(v);
      if (!(options.search.sigma_min >= 0 && options.search.sigma_min <= 100)) {
        throw std::invalid_argument("--sigma-min must be in [0, 100]");
      }
    });
    take("exploration-growth", [&](const std::string& v) {
      options.search.exploration_growth = std::stod(v);
      if (!(options.search.exploration_growth >= 0 && options.search.exploration_growth <= 100)) {
        throw std::invalid_argument("--exploration-growth must be in [0, 100]");
      }
    });
    take("exploration-base", [&](const std::string& v) {
      options.search.exploration_base = std::stod(v);
      if (!(options.search.exploration_base > 0)) throw std::invalid_argument("--exploration-base must be positive");
    });
    take("exploration", [&](const std::string& v) {
      options.search.exploration = std::stod(v);
      if (!(options.search.exploration > 0 && options.search.exploration <= 100)) {
        throw std::invalid_argument("--exploration must be in (0, 100]");
      }
    });
    take("fpu-reduction", [&](const std::string& v) {
      options.search.fpu_reduction = std::stod(v);
      if (!(options.search.fpu_reduction >= 0 && options.search.fpu_reduction <= 10)) {
        throw std::invalid_argument("--fpu-reduction must be in [0, 10]");
      }
    });
    take("max-tree-gb", [&](const std::string& v) {
      const double gb = std::stod(v);
      if (!(gb > 0 && gb <= 1024)) throw std::invalid_argument("--max-tree-gb must be in (0, 1024]");
      options.parallel.max_tree_bytes = static_cast<uint64_t>(gb * (uint64_t{1} << 30));
    });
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
