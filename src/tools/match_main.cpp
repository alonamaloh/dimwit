// Usage: match --a <weights> --b <weights> [options]
#include <cstdio>
#include <exception>
#include <map>
#include <stdexcept>
#include <string>

#include "selfplay/match.h"

namespace {

const char* const kUsage =
    "usage: match --a FILE --b FILE [--size 9] [--pairs 100] [--visits 100] [--visits-b N]\n"
    "  [--opening-moves 5] [--workers 4] [--batch 32] [--seed 1] [--json FILE]\n";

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
  if (!args.count("a") || !args.count("b")) {
    std::fputs(kUsage, stderr);
    return 2;
  }

  try {
    selfplay::MatchConfig cfg;
    const auto take_int = [&args](const char* name, int& value) {
      const auto it = args.find(name);
      if (it == args.end()) return;
      value = std::stoi(it->second);
      args.erase(it);
    };
    const std::string path_a = args["a"], path_b = args["b"];
    const std::string json_path = args.count("json") ? args["json"] : "";
    args.erase("a");
    args.erase("b");
    args.erase("json");
    take_int("size", cfg.board_size);
    take_int("pairs", cfg.pairs);
    take_int("visits", cfg.visits);
    take_int("visits-b", cfg.visits_b);
    take_int("opening-moves", cfg.opening_moves);
    take_int("workers", cfg.workers);
    take_int("batch", cfg.batch);
    if (const auto it = args.find("seed"); it != args.end()) {
      cfg.seed = std::stoull(it->second);
      args.erase(it);
    }
    if (!args.empty()) {
      std::fprintf(stderr, "unknown option --%s\n%s", args.begin()->first.c_str(), kUsage);
      return 2;
    }

    const nn::Weights a = nn::Weights::load(path_a);
    const nn::Weights b = nn::Weights::load(path_b);
    const selfplay::MatchResult r = selfplay::play_match(a, b, cfg);
    std::printf("A vs B: %+.2f +/- %.2f points per game, W-L-D %d-%d-%d, %d games, "
                "mean moves %.1f, capped %d, %.1fs\n",
                r.mean_margin_a, r.standard_error, r.wins_a, r.wins_b, r.draws, r.games,
                r.mean_moves, r.capped, r.seconds);
    if (!json_path.empty()) {
      std::FILE* f = std::fopen(json_path.c_str(), "w");
      if (!f) throw std::runtime_error("cannot write " + json_path);
      std::fprintf(f,
                   "{\"games\": %d, \"mean_margin_a\": %.6f, \"standard_error\": %.6f, "
                   "\"wins_a\": %d, \"wins_b\": %d, \"draws\": %d, \"capped\": %d, "
                   "\"mean_moves\": %.3f, \"seconds\": %.3f}\n",
                   r.games, r.mean_margin_a, r.standard_error, r.wins_a, r.wins_b, r.draws,
                   r.capped, r.mean_moves, r.seconds);
      if (std::fclose(f) != 0) throw std::runtime_error("cannot write " + json_path);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
