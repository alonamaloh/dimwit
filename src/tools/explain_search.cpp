// Runs the self-play search (search::Search, as src/selfplay/selfplay.cpp runs it) on given
// positions and prints every root move's prior, visits and value, to see why the search chose
// what it chose. Positions come from the player to move's point of view.
//
//   explain_search --weights FILE --positions FILE [--visits 400] [--noise 1] [--repeat 3]
//       [--forced-playouts 2] [--policy-temperature 1.4] [--uniform-prior 0.02] [--seed 1]
//
// Each line of the positions file: a label without spaces, 81 characters (X the player to move,
// O the opponent, . empty; rows from the top), and 1 if the opponent just passed, else 0.
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>

#include "go/board.h"
#include "nn/cuda_net.h"
#include "nn/features.h"
#include "nn/weights.h"
#include "search/mcts.h"

namespace {

const char* const kUsage =
    "usage: explain_search --weights FILE --positions FILE [--visits 400] [--noise 1] [--repeat 3]\n"
    "  [--forced-playouts 2] [--policy-temperature 1.4] [--uniform-prior 0.02] [--seed 1]\n";

std::string vertex(go::Point p, int n) {
  if (p == go::kPass) return "pass";
  const int i = go::point_index(p, n);
  return std::string(1, "ABCDEFGHJKLMNOPQRST"[i % n]) + std::to_string(n - i / n);
}

// Builds the position with the player to move as Black. Komi 0, as in self-play.
bool build(const std::string& board, bool prev_pass, int n, go::Game& game) {
  if (static_cast<int>(board.size()) != n * n) return false;
  for (int i = 0; i < n * n; ++i) {
    if (board[i] == '.') continue;
    const go::Color c = board[i] == 'X' ? go::kBlack : board[i] == 'O' ? go::kWhite : go::kBorder;
    if (c == go::kBorder) return false;
    game.set_to_move(c);
    if (!game.play(go::make_point(i % n, i / n))) return false;
  }
  if (prev_pass) {
    game.set_to_move(go::kWhite);
    if (!game.play(go::kPass)) return false;
  }
  game.set_to_move(go::kBlack);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::map<std::string, std::string> args;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string key = argv[i];
    if (key.rfind("--", 0) != 0) {
      std::fputs(kUsage, stderr);
      return 2;
    }
    args[key.substr(2)] = argv[i + 1];
  }
  if (!args.count("weights") || !args.count("positions")) {
    std::fputs(kUsage, stderr);
    return 2;
  }
  auto get = [&](const char* k, double d) { return args.count(k) ? std::stod(args[k]) : d; };
  const int n = 9;
  const int visits = static_cast<int>(get("visits", 400));
  const bool noise = get("noise", 1) != 0;
  const int repeat = static_cast<int>(get("repeat", 3));
  search::Params params;
  params.forced_playouts = get("forced-playouts", 2);
  params.policy_temperature = get("policy-temperature", 1.4);
  params.uniform_prior = get("uniform-prior", 0.02);
  params.root_fpu_net = get("root-fpu-net", 0) != 0;
  const int show = static_cast<int>(get("show", 8));
  std::mt19937_64 rng(static_cast<uint64_t>(get("seed", 1)));

  const nn::Weights weights = nn::Weights::load(args["weights"]);
  nn::CudaNet net(weights, n, 1);
  const nn::Symmetries symmetries(n);

  std::ifstream in(args["positions"]);
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream fields(line);
    std::string label, board;
    int prev_pass = 0;
    if (!(fields >> label >> board >> prev_pass)) continue;
    go::Game game(n, 0.0);
    if (!build(board, prev_pass != 0, n, game)) {
      std::printf("%s: could not build the position\n", label.c_str());
      continue;
    }
    std::printf("== %s (opponent passed: %d), exact area score now %+.0f\n", label.c_str(), prev_pass,
                game.final_score());
    for (int r = 0; r < repeat; ++r) {
      search::Search s(params, n, rng());
      s.set_root(game);
      s.begin(visits, noise);
      while (s.next_leaf()) {
        const uint16_t* map = symmetries.get(static_cast<int>(rng() % nn::kNumSymmetries));
        nn::encode_raw(s.leaf_game(), s.leaf_superko(), map, net.spatial(0), net.global(0), net.ladder_inputs());
        net.forward(1);
        s.apply_evaluation(net.policy(0), map, net.score(0));
      }
      auto children = s.root_children();
      std::sort(children.begin(), children.end(), [](const auto& a, const auto& b) { return a.visits > b.visits; });
      std::printf("  run %d: root value %+.2f, network value %+.2f; chosen %s\n", r + 1, s.root_value(),
                  s.root_net_value(), vertex(children[0].move, n).c_str());
      std::vector<uint16_t> target(n * n + 1);
      s.root_visit_counts(target.data(), true);  // The self-play policy target: pruned visits.
      int shown = 0;
      for (const auto& c : children) {
        if (shown < show || c.move == go::kPass) {
          const int index = c.move == go::kPass ? n * n : go::point_index(c.move, n);
          std::printf("    %-5s prior %.3f visits %4u value %+7.2f target %4u%s\n", vertex(c.move, n).c_str(),
                      c.prior, c.visits, c.q, target[index], c.terminal ? " (game over)" : "");
        }
        ++shown;
      }
    }
  }
  return 0;
}
