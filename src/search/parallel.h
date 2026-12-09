// Concurrent PUCT search for one game: many leaves in flight on the GPU at once.
//
// Worker threads share one tree and reserve a path for each leaf they submit.
// A reservation raises the exploration denominators without changing Q (a
// "virtual mean"). If the best move is still awaiting its first evaluation, the
// worker waits for it instead of searching a worse move. Inference lanes batch the
// outstanding leaves, so one lane can collect its next batch while another runs.
//
// With one thread, one leaf in flight, and no random symmetry, this search makes
// the same selections as the sequential Search in mcts.h.
#pragma once

#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "go/board.h"
#include "search/mcts.h"

namespace search {

// One batch buffer for the network. A lane is used by one thread at a time.
class InferenceLane {
 public:
  virtual ~InferenceLane() = default;
  virtual int16_t* spatial(int i) = 0;  // [kRawPlanes][n*n]
  virtual float* global(int i) = 0;     // [kNumGlobal]
  virtual void forward(int batch) = 0;
  virtual const float* policy(int i) const = 0;  // [n*n+1] logits, pass last.
  virtual float score(int i) const = 0;          // Expected margin for the mover.
  // [n*n] logits, positive for the mover. Used only when the search keeps analysis.
  virtual const float* ownership(int /*i*/) const { return nullptr; }
  // Used only when the search values wins. Komi is positive when the mover gives it.
  virtual void set_komi(int /*i*/, float /*komi_for_mover*/) {}
  virtual float win(int /*i*/) const { return 0; }  // Win prediction for the mover in [-1, 1].
};

class InferenceBackend {
 public:
  virtual ~InferenceBackend() = default;
  virtual std::unique_ptr<InferenceLane> create_lane(int board_size, int max_batch) = 0;
  // The win head's margin scale C, or 0 if the network has no win head.
  virtual double win_scale() const { return 0; }
  // The komi and board size the win head was validated for. Size 0 means unknown.
  virtual double win_komi() const { return 0; }
  virtual int win_board_size() const { return 0; }
  // True if the win prediction is valid at any komi, not only at win_komi().
  virtual bool win_any_komi() const { return false; }
  // True if the network reads the ladder plane, so the inputs must include it.
  virtual bool ladder_inputs() const { return false; }
};

struct ParallelConfig {
  int threads = 8;
  int inflight = 128;  // Maximum leaves outstanding at once.
  double inflight_scale = 0;  // If positive, the cap ramps as scale * sqrt(root visits + 1).
  // Descents that may wait on a pending move while holding a virtual visit, which
  // lets later descents branch out as far as PUCT justifies. 0 disables this.
  int collision_limit = 32;
  int batch = 64;
  int lanes = 2;
  double batch_wait_ms = 0.3;  // Longest a lane waits for a batch to fill.
  bool random_symmetry = true;
  bool early_stop = true;  // Stop once the runner-up can no longer catch the most-visited move.
  // Keeps each position's ownership and each subtree's mean margin, for analyze(). This
  // adds about 100 bytes per node on 9x9. The network must provide ownership.
  bool track_analysis = false;
  // Guards the machine, not the search: reaching it ends the search cleanly. Peak
  // memory is this limit plus the largest subtree kept between moves.
  uint64_t max_tree_bytes = uint64_t{8} << 30;
  uint64_t seed = 1;
};

struct SearchLimits {
  static constexpr int kNoVisitLimit = 1 << 30;  // Pair with a time limit.
  int visits = 800;  // Target for total root visits, including reused ones.
  double seconds = std::numeric_limits<double>::infinity();
  // If larger than seconds, the search may run this long while some visited root move
  // has a higher mean than the most-visited one.
  double extended_seconds = 0;
  // If set, this is a background search while the opponent thinks. It never stops early,
  // leaves half the tree memory for the real search, and ends once this becomes true.
  const std::atomic<bool>* ponder_stop = nullptr;
  // If set, the search ends as soon as this becomes true (after its minimum visits): play now.
  const std::atomic<bool>* interrupt = nullptr;
};

struct SearchStats {
  long evaluations = 0, batches = 0, terminal_visits = 0, blocked_descents = 0, collisions = 0;
  double seconds = 0;
  bool early_stopped = false;
  bool tree_full = false;  // The search ended because it reached max_tree_bytes.
  bool extended = false;   // The search continued past limits.seconds because it was unsettled.
};

// What a search currently expects. Margins are Black's area minus White's, before komi.
struct MoveAnalysis {
  go::Point move = go::kPass;
  uint32_t visits = 0;
  float prior = 0;
  double margin_black = 0;
  double win_black = 0;       // In [-1, 1]. Meaningful only if SearchAnalysis::has_win.
  std::vector<go::Point> pv;  // The expected line after this move.
  std::vector<float> ownership;  // [n*n] mean over this move's subtree, as the root's; +1 is Black's.
};

struct SearchAnalysis {
  int visits = 0;
  double margin_black = 0;
  bool has_win = false;  // The search maximizes a utility that includes the win prediction.
  double win_black = 0;
  std::vector<float> ownership;     // [n*n] means in [-1, 1]; +1 is Black's.
  // [n*n] critical points: the covariance, over the evaluated positions of the root's subtree, of each
  // point's ownership (Black +1) with the position's value for Black (its win prediction in [-1, 1],
  // or its margin in points when the search does not value wins, critical_in_points). Positive where
  // Black's owning the point goes with Black doing well.
  std::vector<float> critical;
  bool critical_in_points = false;
  std::vector<MoveAnalysis> moves;  // Visited root moves, most visits first.
};

class ParallelSearch {
 public:
  ParallelSearch(const Params& params, const ParallelConfig& config, int board_size,
                 InferenceBackend& backend);
  ~ParallelSearch();
  ParallelSearch(const ParallelSearch&) = delete;
  ParallelSearch& operator=(const ParallelSearch&) = delete;

  // The tree may only be changed between calls to run().
  void set_root(const go::Game& game);
  void advance(go::Point move);  // Plays a legal move and keeps its subtree.
  // Changes what the search maximizes. Discards the tree, whose values no longer apply.
  void set_utility(const Utility& utility);
  // Adds this much utility to the pass move's mean when the root chooses which child to search (0: none). Keeps the
  // tree; only selection changes. For play against people: in a settled game, passing wins the ties that playing in
  // one's own area would otherwise take (the user's idea, 2026-12-08).
  // prior_floor: the root's pass is searched with at least this prior, since the network gives it almost none.
  void set_root_pass_bonus(double bonus, double prior_floor = 0);

  // Searches until the visit target or the time limit, then drains all pending
  // work. At least two root visits are always made, so a move can be chosen.
  void run(const SearchLimits& limits);

  const go::Game& root_game() const;
  int root_visits() const;
  double root_value() const;
  void root_visit_counts(uint32_t* out) const;  // [n*n+1], pass last.
  go::Point choose_move() const;                // Most visits, then highest Q.
  // A root move's searched value for the player to move, or NaN if it has no visits.
  double move_value(go::Point move) const;
  const SearchStats& last_stats() const;
  // Needs ParallelConfig::track_analysis. Safe to call while run() is active on another
  // thread, but not during set_root, advance or set_utility.
  SearchAnalysis analyze(int max_moves) const;
  uint64_t tree_bytes() const;      // Memory holding the live tree's nodes and edges.
  uint64_t reserved_bytes() const;  // All memory held for the tree, including recycled chunks.

  // Recomputes all tree statistics from scratch. For tests.
  bool validate() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace search
