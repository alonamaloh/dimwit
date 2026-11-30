// Measures single-search throughput for one concurrency setting.
// Usage: search_bench --weights FILE [--visits 50000] [--positions 6] [--threads 8]
//                     [--inflight 128] [--batch 64] [--lanes 2] [--batch-wait-ms 0.3]
#include <chrono>
#include <cstdio>
#include <exception>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "go/board.h"
#include "nn/cuda_backend.h"
#include "nn/weights.h"
#include "search/parallel.h"

int main(int argc, char** argv) {
  std::map<std::string, std::string> args;
  for (int i = 1; i + 1 < argc; i += 2) args[std::string(argv[i]).substr(2)] = argv[i + 1];
  if (!args.count("weights")) {
    std::fputs("usage: search_bench --weights FILE [--visits N] [--positions N] [--threads N]\n"
               "  [--inflight N] [--batch N] [--lanes N] [--batch-wait-ms X]\n"
               "  [--win-weight 0] [--komi 7] [--policy-temperature 1] [--uniform-prior 0]\n", stderr);
    return 2;
  }
  const auto integer = [&args](const char* name, int fallback) {
    return args.count(name) ? std::stoi(args[name]) : fallback;
  };
  try {
    search::ParallelConfig cfg;
    cfg.threads = integer("threads", cfg.threads);
    cfg.inflight = integer("inflight", cfg.inflight);
    cfg.batch = integer("batch", cfg.batch);
    cfg.lanes = integer("lanes", cfg.lanes);
    if (args.count("batch-wait-ms")) cfg.batch_wait_ms = std::stod(args["batch-wait-ms"]);
    if (args.count("inflight-scale")) cfg.inflight_scale = std::stod(args["inflight-scale"]);
    cfg.collision_limit = integer("collisions", cfg.collision_limit);
    cfg.early_stop = false;  // Throughput is measured over the full visit budget.
    const int visits = integer("visits", 50000), positions = integer("positions", 6);

    const nn::Weights weights = nn::Weights::load(args["weights"]);
    nn::CudaBackend backend(weights);
    const auto real = [&args](const char* name, double fallback) {
      return args.count(name) ? std::stod(args[name]) : fallback;
    };
    search::Params params;
    params.policy_temperature = real("policy-temperature", params.policy_temperature);
    params.uniform_prior = real("uniform-prior", params.uniform_prior);
    search::ParallelSearch search(params, cfg, 9, backend);
    search.set_utility({real("win-weight", 0), backend.win_scale(), real("komi", 7)});

    std::mt19937_64 rng(2024);
    long new_visits = 0, evaluations = 0, batches = 0, blocked = 0, collisions = 0;
    double seconds = 0;
    std::vector<go::Point> legal;
    go::PointMask superko;
    for (int p = 0; p < positions; ++p) {
      go::Game game(9, 0.0);
      const int plies = 6 + p * 7;
      for (int i = 0; i < plies; ++i) {
        game.classify_moves(legal, superko);
        if (legal.empty()) break;
        game.play(legal[rng() % legal.size()]);
      }
      search.set_root(game);
      search.run(search::SearchLimits{visits});
      if (!search.validate()) throw std::runtime_error("tree failed validation");
      const search::SearchStats& s = search.last_stats();
      new_visits += s.evaluations + s.terminal_visits;
      evaluations += s.evaluations;
      batches += s.batches;
      blocked += s.blocked_descents;
      collisions += s.collisions;
      seconds += s.seconds;
    }
    std::printf("threads %2d inflight %4d batch %4d lanes %d collisions %4d: %8.0f visits/s, "
                "mean batch %6.1f, %.2f collisions and %.2f blocked per visit\n",
                cfg.threads, cfg.inflight, cfg.batch, cfg.lanes, cfg.collision_limit,
                new_visits / seconds, batches ? static_cast<double>(evaluations) / batches : 0.0,
                static_cast<double>(collisions) / new_visits, static_cast<double>(blocked) / new_visits);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
