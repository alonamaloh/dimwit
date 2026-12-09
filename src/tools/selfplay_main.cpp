// Usage: selfplay --weights <file> --out <dir> [options]
#include <memory>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "selfplay/selfplay.h"

namespace {

const char* const kUsage =
    "usage: selfplay --weights FILE --out DIR [--size 9] [--games 1000] [--workers 8]\n"
    "  [--weights-b FILE]  games between two networks: --weights (A) and this (B), colors alternating; both sides'\n"
    "  positions are recorded and the stats give A's margin (a_games, a_margin_sum, a_margin_sq_sum)\n"
    "  [--batch 128] [--full-visits 400] [--cheap-visits 64] [--full-prob 0.25]\n"
    "  [--temperature 0] [--opening-moves 5] [--max-moves-per-point 3] [--seed 1]\n"
    "  [--game-id-offset 0]  added to every game id (remote workers get distinct ranges)\n"
    "  [--empty-fraction 0] [--temperature-moves 0] [--opening-temperature 1]  games from the empty board,\n"
    "  their first moves sampled from the visits at that temperature\n"
    "  [--positions-per-file 50000] [--exploration 2.5] [--sigma-min 0.5]\n"
    "  [--fixed-sigma-prior 1]  0: below the root, a node starts from its parent's spread (the original)\n"
    "  [--constant-sigma 0]  when positive, the exploration scale in points at every node (plain PUCT)\n"
    "  [--exploration-growth 0] [--exploration-base 1000]  the constant grows as growth * log(1 + N / base)\n"
    "  [--fpu-reduction 0.5] [--root-fpu-net 0] [--variance-prior-weight 2]\n"
    "  [--dirichlet-total-alpha 10.83] [--dirichlet-weight 0.25] [--policy-temperature 1]\n"
    "  [--uniform-prior 0] [--forced-playouts 0] [--start-positions FILE] [--start-fraction 0]\n"
    "  [--start-first 0] [--branch-deep-visits 0 --branch-deep-moves 0] [--branch-mid-visits 0\n"
    "  --branch-mid-moves 0] [--branch-tail-moves 0]\n"
    "  --start-first 1: the games from start positions come first. Their first deep moves get the deep\n"
    "  visits, the next mid moves the mid visits and the next tail moves the full visits, all as full\n"
    "  searches.\n"
    "  [--high-opening-fraction 0] [--stats FILE]\n"
    "  --forced-playouts K: full searches give each visited root move sqrt(K * prior * visits)\n"
    "  visits, and their policy targets drop those visits again (KataGo uses 2).\n"
    "  --start-positions: one position per line, n*n characters (X to move, O opponent, . empty)\n"
    "  and 1 if the opponent just passed; --start-fraction of the games start from one of them.\n"
    "  --high-opening-fraction: this fraction of the games with a random opening play all of it\n"
    "  on the third line or higher.\n";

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
  if (!args.count("weights") || !args.count("out")) {
    std::fputs(kUsage, stderr);
    return 2;
  }

  selfplay::Config cfg;
  const auto take = [&args](const char* name, auto& value) {
    const auto it = args.find(name);
    if (it == args.end()) return;
    using T = std::decay_t<decltype(value)>;
    if constexpr (std::is_floating_point_v<T>) {
      value = static_cast<T>(std::stod(it->second));
    } else {
      value = static_cast<T>(std::stoll(it->second));
    }
    args.erase(it);
  };

  try {
    const std::string weights_path = args["weights"];
    std::string weights_b_path;  // --weights-b: games between two networks (A = --weights).
    if (args.count("weights-b")) {
      weights_b_path = args["weights-b"];
      args.erase("weights-b");
    }
    cfg.out_dir = args["out"];
    const std::string stats_path = args.count("stats") ? args["stats"] : "";
    args.erase("weights");
    args.erase("out");
    args.erase("stats");
    if (args.count("start-positions")) {
      cfg.start_positions = args["start-positions"];
      args.erase("start-positions");
    }
    take("size", cfg.board_size);
    take("games", cfg.games);
    take("workers", cfg.workers);
    take("batch", cfg.batch);
    take("full-visits", cfg.full_visits);
    take("cheap-visits", cfg.cheap_visits);
    take("full-prob", cfg.full_prob);
    take("temperature", cfg.temperature);
    take("opening-moves", cfg.opening_moves);
    take("game-id-offset", cfg.game_id_offset);
    take("empty-fraction", cfg.empty_fraction);
    take("temperature-moves", cfg.temperature_moves);
    take("opening-temperature", cfg.opening_temperature);
    take("max-moves-per-point", cfg.max_moves_per_point);
    take("seed", cfg.seed);
    take("positions-per-file", cfg.positions_per_file);
    take("exploration", cfg.search.exploration);
    take("sigma-min", cfg.search.sigma_min);
    take("fpu-reduction", cfg.search.fpu_reduction);
    double root_fpu_net = 0;
    take("root-fpu-net", root_fpu_net);
    cfg.search.root_fpu_net = root_fpu_net != 0;
    double fixed_sigma_prior = cfg.search.fixed_sigma_prior ? 1 : 0;
    take("fixed-sigma-prior", fixed_sigma_prior);
    cfg.search.fixed_sigma_prior = fixed_sigma_prior != 0;
    take("constant-sigma", cfg.search.constant_sigma);
    take("exploration-growth", cfg.search.exploration_growth);
    take("exploration-base", cfg.search.exploration_base);
    take("variance-prior-weight", cfg.search.variance_prior_weight);
    take("dirichlet-total-alpha", cfg.search.dirichlet_total_alpha);
    take("dirichlet-weight", cfg.search.dirichlet_weight);
    take("policy-temperature", cfg.search.policy_temperature);
    take("uniform-prior", cfg.search.uniform_prior);
    take("forced-playouts", cfg.search.forced_playouts);
    take("start-fraction", cfg.start_fraction);
    double start_first = 0;
    take("start-first", start_first);
    cfg.start_first = start_first != 0;
    take("branch-deep-visits", cfg.branch_deep_visits);
    take("branch-deep-moves", cfg.branch_deep_moves);
    take("branch-mid-visits", cfg.branch_mid_visits);
    take("branch-mid-moves", cfg.branch_mid_moves);
    take("branch-tail-moves", cfg.branch_tail_moves);
    for (const int v : {cfg.branch_deep_visits, cfg.branch_deep_moves, cfg.branch_mid_visits,
                        cfg.branch_mid_moves, cfg.branch_tail_moves}) {
      if (v < 0 || v > 60000) {
        std::fputs("branch visits and moves must be in [0, 60000]\n", stderr);
        return 2;
      }
    }
    if ((cfg.branch_deep_moves > 0 && cfg.branch_deep_visits < 2) ||
        (cfg.branch_mid_moves > 0 && cfg.branch_mid_visits < 2)) {
      std::fputs("a branch stage with moves needs at least 2 visits\n", stderr);
      return 2;
    }
    take("high-opening-fraction", cfg.high_opening_fraction);
    if (!(cfg.high_opening_fraction >= 0 && cfg.high_opening_fraction <= 1) ||
        (cfg.high_opening_fraction > 0 && cfg.board_size < 5)) {
      std::fputs("--high-opening-fraction must be in [0, 1], and 0 below 5x5\n", stderr);
      return 2;
    }
    if (!(cfg.search.forced_playouts >= 0 && cfg.search.forced_playouts <= 100)) {
      std::fputs("--forced-playouts must be in [0, 100]\n", stderr);
      return 2;
    }
    if (!(cfg.search.policy_temperature > 0 && cfg.search.policy_temperature <= 100) ||
        !(cfg.search.uniform_prior >= 0 && cfg.search.uniform_prior < 1)) {
      std::fputs("--policy-temperature must be in (0, 100] and --uniform-prior in [0, 1)\n", stderr);
      return 2;
    }
    if (!args.empty()) {
      std::fprintf(stderr, "unknown option --%s\n%s", args.begin()->first.c_str(), kUsage);
      return 2;
    }

    const nn::Weights weights = nn::Weights::load(weights_path);
    std::unique_ptr<nn::Weights> weights_b;
    if (!weights_b_path.empty()) weights_b = std::make_unique<nn::Weights>(nn::Weights::load(weights_b_path));
    const selfplay::Summary s = selfplay::run(weights, cfg, weights_b.get());
    const double games = s.games ? static_cast<double>(s.games) : 1.0;
    std::printf(
        "done: games=%ld in %.1fs (%.1f/s), evals/s=%.0f, mean moves=%.1f, capped=%.1f%%\n"
        "positions=%ld (with policy target: %ld), mean Black margin=%+.2f, mean |margin|=%.2f\n",
        s.games, s.seconds, s.games / s.seconds, s.evals / s.seconds, s.moves / games,
        100.0 * s.capped / games, s.positions, s.policy_positions, s.black_margin_sum / games,
        s.abs_margin_sum / games);
    if (!stats_path.empty()) {
      std::FILE* f = std::fopen(stats_path.c_str(), "w");
      if (!f) throw std::runtime_error("cannot write " + stats_path);
      std::fprintf(f,
                   "{\"games\": %ld, \"moves\": %ld, \"positions\": %ld, "
                   "\"policy_positions\": %ld, \"capped\": %ld, \"evals\": %ld, "
                   "\"seconds\": %.3f, \"black_margin_sum\": %ld, \"abs_margin_sum\": %ld, "
                   "\"eye_fills\": %ld, \"atari_eye_fills\": %ld, \"final_neutral\": %ld, "
                   "\"final_atari_stones\": %ld, \"final_boards_with_atari\": %ld, \"branched\": %ld, "
                   "\"branch_searches\": %ld, \"empty_started\": %ld, \"a_games\": %ld, \"a_margin_sum\": %ld, "
                   "\"a_margin_sq_sum\": %ld, \"a_black_games\": %ld}\n",
                   s.games, s.moves, s.positions, s.policy_positions, s.capped, s.evals, s.seconds,
                   s.black_margin_sum, s.abs_margin_sum, s.eye_fills, s.atari_eye_fills,
                   s.final_neutral, s.final_atari_stones, s.final_boards_with_atari, s.branched,
                   s.branch_searches, s.empty_started, s.a_games, s.a_margin_sum, s.a_margin_sq_sum,
                   s.a_black_games);
      if (std::fclose(f) != 0) throw std::runtime_error("cannot write " + stats_path);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
