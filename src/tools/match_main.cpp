// Usage: match --a <weights> --b <weights> [options]
#include <cmath>
#include <cstdio>
#include <vector>
#include <sstream>
#include <fstream>
#include <exception>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <string>

#include "selfplay/match.h"

namespace {

const char* const kUsage =
    "usage: match --a FILE --b FILE [--size 9] [--pairs 100] [--visits 100] [--visits-b N]\n"
    "  [--opening-moves 5] [--workers 4] [--batch 32] [--seed 1] [--json FILE]\n"
    "  [--high-openings 0]  1: the random opening moves only on the third line or higher\n"
    "  [--round FILE]  play several pairings of network A against itself together (sharing its batches);\n"
    "  each line of FILE: PAIRS SEED A key value ... B key value ... (keys: per-player options without --,\n"
    "  e.g. exploration 0.2 constant-sigma 31.6); the other options are common. --json writes a list\n"
    "  [--progress-file FILE]  append \"finished/total seconds\" per finished game (default with --round and\n"
    "  --json: JSON.progress)\n"
    "  [--policy-temperature 1] [--uniform-prior 0] [--policy-temperature-b T] [--uniform-prior-b U]\n"
    "  [--fpu-reduction 0.5] [--fpu-reduction-b R] [--exploration 2.5] [--exploration-b K]\n"
    "  [--fixed-sigma-prior 1] [--fixed-sigma-prior-b 1]  0: below the root, a node starts from its parent's spread (the original)\n"
    "  [--constant-sigma 0] [--constant-sigma-b 0]  when positive, the exploration scale in points (plain PUCT)\n"
    "  [--exploration-growth 0] [--exploration-growth-b G] [--exploration-base 1000] [--exploration-base-b B]\n"
    "  [--sigma-min 0.5] [--sigma-min-b S]  floor on the exploration scale, in points\n"
    "  [--progress 0]  prints the score of the first N, 2N, ... games as they finish (N even)\n"
    "  [--win-weight 0] [--komi 0]  K and komi, as in gtp. K > 0 needs win heads; komi decides wins\n"
    "  Settings without -b apply to both networks unless the -b form overrides them for B.\n";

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
    const std::string round_path = args.count("round") ? args["round"] : "";
    args.erase("round");
    // A long run's progress, game by game: --progress-file FILE, or JSON.progress with --round and --json.
    cfg.progress_file = args.count("progress-file") ? args["progress-file"]
                        : (!round_path.empty() && !json_path.empty()) ? json_path + ".progress" : "";
    args.erase("progress-file");
    args.erase("a");
    args.erase("b");
    args.erase("json");
    take_int("size", cfg.board_size);
    take_int("pairs", cfg.pairs);
    take_int("visits", cfg.visits);
    take_int("visits-b", cfg.visits_b);
    take_int("opening-moves", cfg.opening_moves);
    int high_openings = cfg.high_openings ? 1 : 0;
    take_int("high-openings", high_openings);
    cfg.high_openings = high_openings != 0;
    take_int("workers", cfg.workers);
    take_int("batch", cfg.batch);
    take_int("progress", cfg.progress);
    if (cfg.progress < 0 || cfg.progress % 2 != 0) {
      throw std::invalid_argument("--progress must be even and not negative");
    }
    const auto take_double = [&args](const char* name, double& value) {
      const auto it = args.find(name);
      if (it == args.end()) return;
      value = std::stod(it->second);
      args.erase(it);
    };
    take_double("policy-temperature", cfg.search.policy_temperature);
    take_double("uniform-prior", cfg.search.uniform_prior);
    take_double("fpu-reduction", cfg.search.fpu_reduction);
    take_double("exploration", cfg.search.exploration);
    double fixed_sigma = cfg.search.fixed_sigma_prior ? 1 : 0;
    take_double("fixed-sigma-prior", fixed_sigma);
    cfg.search.fixed_sigma_prior = fixed_sigma != 0;
    take_double("constant-sigma", cfg.search.constant_sigma);
    take_double("sigma-min", cfg.search.sigma_min);
    take_double("exploration-growth", cfg.search.exploration_growth);
    take_double("exploration-base", cfg.search.exploration_base);
    take_double("win-weight", cfg.win_weight);
    take_double("komi", cfg.komi);
    cfg.search_b = cfg.search;
    take_double("policy-temperature-b", cfg.search_b.policy_temperature);
    take_double("uniform-prior-b", cfg.search_b.uniform_prior);
    take_double("fpu-reduction-b", cfg.search_b.fpu_reduction);
    take_double("exploration-b", cfg.search_b.exploration);
    double fixed_sigma_b = cfg.search_b.fixed_sigma_prior ? 1 : 0;
    take_double("fixed-sigma-prior-b", fixed_sigma_b);
    cfg.search_b.fixed_sigma_prior = fixed_sigma_b != 0;
    take_double("constant-sigma-b", cfg.search_b.constant_sigma);
    take_double("sigma-min-b", cfg.search_b.sigma_min);
    take_double("exploration-growth-b", cfg.search_b.exploration_growth);
    take_double("exploration-base-b", cfg.search_b.exploration_base);
    const auto check_params = [](const search::Params* p) {
      if (!(p->policy_temperature > 0 && p->policy_temperature <= 100) ||
          !(p->uniform_prior >= 0 && p->uniform_prior < 1)) {
        throw std::invalid_argument("policy temperatures must be in (0, 100] and uniform priors in [0, 1)");
      }
      if (!(p->fpu_reduction >= 0 && p->fpu_reduction <= 10)) {
        throw std::invalid_argument("FPU reductions must be in [0, 10]");
      }
      if (!(p->exploration_growth >= 0 && p->exploration_base > 0)) {
        throw std::invalid_argument("exploration growth must be >= 0 and its base positive");
      }
      if (!(p->exploration > 0 && p->exploration <= 100)) {
        throw std::invalid_argument("exploration must be in (0, 100]");
      }
    };
    for (const search::Params* p : {&cfg.search, &cfg.search_b}) check_params(p);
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
    if (!std::isfinite(cfg.komi) || !std::isfinite(cfg.win_weight) || cfg.win_weight < 0) {
      throw std::invalid_argument("--win-weight must be at least 0, and --komi finite");
    }
    for (const nn::Weights* w : {&a, &b}) {
      if (cfg.win_weight == 0) break;
      if (!(w->win_scale() > 0)) throw std::invalid_argument("--win-weight needs win heads in both networks");
      if (!w->win_any_komi() && w->win_komi() != cfg.komi) {
        throw std::invalid_argument("a win head is not valid at this komi");
      }
    }
    if (!round_path.empty()) {
      // Per-player options by name, as the command line's (without the -b forms).
      const auto set = [](search::Params& p, const std::string& key, const std::string& value) {
        const double v = std::stod(value);
        if (key == "policy-temperature") p.policy_temperature = v;
        else if (key == "uniform-prior") p.uniform_prior = v;
        else if (key == "fpu-reduction") p.fpu_reduction = v;
        else if (key == "exploration") p.exploration = v;
        else if (key == "fixed-sigma-prior") p.fixed_sigma_prior = v != 0;
        else if (key == "constant-sigma") p.constant_sigma = v;
        else if (key == "exploration-growth") p.exploration_growth = v;
        else if (key == "exploration-base") p.exploration_base = v;
        else if (key == "sigma-min") p.sigma_min = v;
        else if (key == "backup-weight") p.backup_weight = v;
        else if (key == "alpha-beta") p.alpha_beta = v != 0;
        else if (key == "ab-expand") p.ab_expand = static_cast<int>(v);
        else if (key == "ab-stand-pat") p.ab_stand_pat = v != 0;
        else if (key == "ab-grow-cut-nodes") p.ab_grow_cut_nodes = v != 0;
        else if (key == "ab-average-below") p.ab_average_below = static_cast<int>(v);
        else if (key == "ab-root-min-fraction") p.ab_root_min_fraction = v;
        else throw std::invalid_argument("unknown round option " + key);
      };
      std::ifstream in(round_path);
      if (!in) throw std::runtime_error("cannot read " + round_path);
      std::vector<selfplay::Pairing> pairings;
      std::string line;
      while (std::getline(in, line)) {
        std::istringstream words(line);
        selfplay::Pairing p;
        if (!(words >> p.pairs >> p.seed)) continue;  // Blank line.
        p.a = cfg.search;
        p.b = cfg.search;
        search::Params* target = nullptr;
        std::string word;
        while (words >> word) {
          if (word == "A") { target = &p.a; continue; }
          if (word == "B") { target = &p.b; continue; }
          std::string value;
          if (!target || !(words >> value)) throw std::invalid_argument("bad round line: " + line);
          if (word == "visits") {  // Per player.
            (target == &p.a ? p.visits : p.visits_b) = std::stoi(value);
            continue;
          }
          set(*target, word, value);
        }
        if (p.pairs < 1) throw std::invalid_argument("bad round line: " + line);
        check_params(&p.a);
        check_params(&p.b);
        pairings.push_back(p);
      }
      if (pairings.empty()) throw std::invalid_argument("the round has no pairings");
      const std::vector<selfplay::MatchResult> rs = selfplay::play_round(a, pairings, cfg);
      std::string json = "[";
      for (size_t i = 0; i < rs.size(); ++i) {
        const selfplay::MatchResult& r = rs[i];
        std::printf("pairing %zu: A vs B %+.2f +/- %.2f points per game, W-L-D %d-%d-%d, %d games\n", i,
                    r.mean_margin_a, r.standard_error, r.wins_a, r.wins_b, r.draws, r.games);
        char buffer[512];
        std::snprintf(buffer, sizeof buffer,
                      "%s{\"games\": %d, \"mean_margin_a\": %.6f, \"standard_error\": %.6f, \"wins_a\": %d, "
                      "\"wins_b\": %d, \"draws\": %d, \"capped\": %d, \"win_rate_a\": %.6f, "
                      "\"win_rate_error\": %.6f, \"mean_moves\": %.3f, \"seconds\": %.3f}",
                      i ? ", " : "", r.games, r.mean_margin_a, r.standard_error, r.wins_a, r.wins_b, r.draws,
                      r.capped, r.win_rate_a, r.win_rate_error, r.mean_moves, r.seconds);
        json += buffer;
      }
      json += "]\n";
      if (!json_path.empty()) {
        std::FILE* f = std::fopen(json_path.c_str(), "w");
        if (!f) throw std::runtime_error("cannot write " + json_path);
        std::fputs(json.c_str(), f);
        if (std::fclose(f) != 0) throw std::runtime_error("cannot write " + json_path);
      }
      return 0;
    }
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
                   "\"win_rate_a\": %.6f, \"win_rate_error\": %.6f, \"mean_moves\": %.3f, \"seconds\": %.3f}\n",
                   r.games, r.mean_margin_a, r.standard_error, r.wins_a, r.wins_b, r.draws,
                   r.capped, r.win_rate_a, r.win_rate_error, r.mean_moves, r.seconds);
      if (std::fclose(f) != 0) throw std::runtime_error("cannot write " + json_path);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
