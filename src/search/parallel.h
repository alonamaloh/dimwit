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

#include <cstdint>
#include <limits>
#include <memory>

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
};

class InferenceBackend {
 public:
  virtual ~InferenceBackend() = default;
  virtual std::unique_ptr<InferenceLane> create_lane(int board_size, int max_batch) = 0;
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
  uint64_t seed = 1;
};

struct SearchLimits {
  int visits = 800;  // Target for total root visits, including reused ones.
  double seconds = std::numeric_limits<double>::infinity();
};

struct SearchStats {
  long evaluations = 0, batches = 0, terminal_visits = 0, blocked_descents = 0, collisions = 0;
  double seconds = 0;
  bool early_stopped = false;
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

  // Searches until the visit target or the time limit, then drains all pending
  // work. At least two root visits are always made, so a move can be chosen.
  void run(const SearchLimits& limits);

  const go::Game& root_game() const;
  int root_visits() const;
  double root_value() const;
  void root_visit_counts(uint32_t* out) const;  // [n*n+1], pass last.
  go::Point choose_move() const;                // Most visits, then highest Q.
  const SearchStats& last_stats() const;

  // Recomputes all tree statistics from scratch. For tests.
  bool validate() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace search
