// Multithreaded self-play. Each worker thread owns a batch of games and its own
// GPU stream, so games need no locks and a search has one descent in flight.
#pragma once

#include <cstdint>
#include <string>

#include "nn/weights.h"
#include "search/mcts.h"

namespace selfplay {

struct Config {
  int board_size = 9;
  int workers = 8;
  int batch = 128;  // Games per worker.
  long games = 1000;
  int full_visits = 400;  // Full searches use root noise and produce policy targets.
  int cheap_visits = 64;
  double full_prob = 0.25;
  double temperature = 0.0;  // 0 plays the most visited move; the opening supplies variety.
  int opening_moves = 5;  // Uniformly random legal moves: 3 Black, 2 White.
  // This fraction of the games not started from a start position begin from the empty board instead of the random
  // opening, and play their first temperature_moves moves by sampling the search's visits with opening_temperature
  // (as AlphaZero), so the network sees real openings (the user, 2026-12-07, for 19x19).
  double empty_fraction = 0;
  int temperature_moves = 0;
  double opening_temperature = 1.0;
  // This fraction of the games with a random opening play all of it on the third line or higher.
  double high_opening_fraction = 0;
  int max_moves_per_point = 3;  // Games stop at this many moves per board point.
  uint64_t seed = 1;
  uint32_t game_id_offset = 0;  // Added to every game id, so games from several machines stay distinct.
  int positions_per_file = 50000;
  std::string out_dir;
  // Start positions (one per line: n*n characters, X the player to move, O the opponent, . empty,
  // then 1 if the opponent just passed). start_fraction of the games start from a random one of
  // them instead of the random opening.
  std::string start_positions;
  double start_fraction = 0;
  // With start_first, the first round(start_fraction * games) games are the ones from start positions, so
  // their longer searches start early instead of holding up the end of the run.
  bool start_first = false;
  // Games from start positions search their first branch_deep_moves moves with branch_deep_visits, the next
  // branch_mid_moves with branch_mid_visits and the next branch_tail_moves with full_visits. All of them are
  // full searches (root noise, policy targets). Zero moves turns a stage off.
  int branch_deep_visits = 0, branch_deep_moves = 0;
  int branch_mid_visits = 0, branch_mid_moves = 0;
  int branch_tail_moves = 0;
  search::Params search;
};

struct Summary {
  long games = 0, moves = 0, positions = 0, policy_positions = 0, capped = 0, evals = 0;
  long black_margin_sum = 0, abs_margin_sum = 0;
  // Measurements only: none of these influence play.
  long eye_fills = 0, atari_eye_fills = 0;  // Moves into own true eye; those leaving one liberty.
  long final_neutral = 0, final_atari_stones = 0, final_boards_with_atari = 0;  // Finished games.
  long branched = 0;  // Games started from a start position.
  long empty_started = 0;
  long a_games = 0, a_margin_sum = 0, a_margin_sq_sum = 0, a_black_games = 0;  // Network A's finished games.  // Games started from the empty board (empty_fraction).
  long branch_searches = 0;  // Their deep, middle and tail searches.
  double seconds = 0;
};

// Plays cfg.games games and writes training data to cfg.out_dir.
// With weights_b, each game is network A against network B, colors alternating by game (A is Black in even
// games), each with its own search; both sides' positions are recorded, and the Summary's a_* fields measure A
// (the user's design, 2026-12-08: games between the last two networks measure progress, no separate gate).
Summary run(const nn::Weights& weights, const Config& cfg, const nn::Weights* weights_b = nullptr);

}  // namespace selfplay
