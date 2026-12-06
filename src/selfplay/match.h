// Head-to-head matches between two networks. Each random opening is played
// twice with colors swapped, and the result is the mean score margin.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "nn/weights.h"
#include "search/mcts.h"

namespace selfplay {

struct MatchConfig {
  int board_size = 9;
  int pairs = 100;
  int visits = 100;
  int visits_b = 0;  // Visits for network B; 0 means the same as network A.
  int opening_moves = 5;
  // Random opening moves only on the third line or higher (as 95% of self-play openings). Off: any legal move.
  bool high_openings = false;
  int workers = 4;
  int batch = 32;  // Games per worker.
  int max_moves_per_point = 3;
  uint64_t seed = 1;
  search::Params search;    // Network A's search.
  search::Params search_b;  // Network B's search.
  // Both searches maximize (margin + K * win) * C / (K + C), as the GTP engine does, with each
  // network's own C. K > 0 needs win heads. Komi also decides the wins that are counted.
  double win_weight = 0;
  double komi = 0;
  // Prints the score of the first N, 2N, ... games to stdout, each once all of those games are over,
  // so short games don't count early. Even; 0 prints nothing. It never changes the games.
  int progress = 0;
  // When set, each finished game appends a line to this file ("finished/total seconds"), so a long round shows
  // how far it has got while it runs.
  std::string progress_file;
};

struct MatchResult {
  int games = 0, capped = 0;
  int wins_a = 0, wins_b = 0, draws = 0;  // After komi.
  double win_rate_a = 0;      // Wins plus half the draws.
  double win_rate_error = 0;  // Standard error over color-swapped pairs.
  double mean_margin_a = 0;   // Points per game for network A. Komi cancels over a pair.
  double standard_error = 0;  // Over color-swapped pairs.
  double mean_moves = 0;
  double seconds = 0;
};

MatchResult play_match(const nn::Weights& a, const nn::Weights& b, const MatchConfig& cfg);

// One pairing of a round: A's and B's searches, its number of color-swapped pairs, its seed (the openings are
// those play_match plays with that seed), and its visits (0: cfg.visits).
struct Pairing {
  search::Params a, b;
  int pairs = 0;
  uint64_t seed = 1;
  int visits = 0, visits_b = 0;
};

// Several pairings of one network against itself (different search settings) played together, so all their
// games share the network's batches: a tournament of many small matches would otherwise leave them mostly empty.
// cfg gives everything but the searches, pairs, seed and visits. One result per pairing, in order.
std::vector<MatchResult> play_round(const nn::Weights& weights, const std::vector<Pairing>& pairings,
                                    const MatchConfig& cfg);

}  // namespace selfplay
