// Head-to-head matches between two networks. Each random opening is played
// twice with colors swapped, and the result is the mean score margin.
#pragma once

#include <cstdint>

#include "nn/weights.h"
#include "search/mcts.h"

namespace selfplay {

struct MatchConfig {
  int board_size = 9;
  int pairs = 100;
  int visits = 100;
  int visits_b = 0;  // Visits for network B; 0 means the same as network A.
  int opening_moves = 5;
  int workers = 4;
  int batch = 32;  // Games per worker.
  int max_moves_per_point = 3;
  uint64_t seed = 1;
  search::Params search;    // Network A's search.
  search::Params search_b;  // Network B's search.
};

struct MatchResult {
  int games = 0, capped = 0;
  int wins_a = 0, wins_b = 0, draws = 0;
  double mean_margin_a = 0;  // Points per game for network A.
  double standard_error = 0;  // Over color-swapped pairs.
  double mean_moves = 0;
  double seconds = 0;
};

MatchResult play_match(const nn::Weights& a, const nn::Weights& b, const MatchConfig& cfg);

}  // namespace selfplay
