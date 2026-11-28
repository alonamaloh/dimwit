// PUCT search that maximizes expected score margin, linear in points.
//
// Exploration is scaled by the standard deviation of the values seen below each
// node, so the search behaves the same whatever the size of the network's errors:
//
//   sigma^2 = (w0 * sigma_prior^2 + M2) / (w0 + visits)
//   sigma_eff = sqrt(sigma^2 + sigma_min^2)
//   score(a) = Q(a) + k * sigma_eff * P(a) * sqrt(N + 0.01) / (1 + N(a))
//
// Forced playouts (KataGo): during a noised search, every root move that has been visited gets at
// least sqrt(k_f * P(a) * N) visits, so moves the network underrates are still read. The policy
// target then removes those forced visits again (policy target pruning): each move other than the
// most visited one loses up to its forced visits, as long as its score stays at or below the most
// visited move's, and moves left with one visit or none are dropped.
//
// Each Search serves one game from one thread and has one descent in flight.
#pragma once

#include <cstdint>
#include <random>
#include <vector>

#include "go/board.h"

namespace search {

struct Params {
  double exploration = 2.5;          // k, per standard deviation of value.
  double variance_prior_weight = 2;  // w0, in visits.
  double sigma_min = 0.5;            // Floor on the value stdev, in points.
  double fpu_reduction = 0.5;        // In standard deviations. Zero at a noised root.
  // At a noised root, take the first-play value from the network's evaluation of the root alone,
  // instead of blending in the searched value of the moves tried so far. Otherwise a confident
  // favorite that searches badly drags the first-play value down with it, and untried moves stay
  // untried.
  bool root_fpu_net = false;
  double dirichlet_total_alpha = 10.83;
  double dirichlet_weight = 0.25;
  // Every node's priors are (1 - uniform_prior) * softmax(logits / policy_temperature)
  // + uniform_prior / legal moves, so that low-prior moves still get explored.
  double policy_temperature = 1;
  double uniform_prior = 0;
  double forced_playouts = 0;  // k_f; 0 turns forced playouts off. KataGo uses 2.
};

// The prior of each legal move from its policy logits, in place.
void priors_from_logits(const Params& params, float* values, int count);

class Search {
 public:
  Search(const Params& params, int board_size, uint64_t seed);

  // Starts a new tree at this position.
  void set_root(const go::Game& game);
  // Plays a legal move at the root and keeps its subtree.
  void advance(go::Point move);
  // Prepares a search that stops once the root has target_visits visits.
  void begin(int target_visits, bool add_noise);

  // Descends until a position needs the network. False once the search is complete.
  bool next_leaf();
  const go::Game& leaf_game() const { return leaf_game_; }
  const go::PointMask& leaf_superko() const { return superko_; }
  // policy: [n*n+1] logits, pass last. symmetry maps a canonical index to the
  // network's index (nullptr for identity). score is from the leaf mover's side.
  void apply_evaluation(const float* policy, const uint16_t* symmetry, float score);

  const go::Game& root_game() const { return root_game_; }
  int root_visits() const { return static_cast<int>(nodes_[0].visits); }
  double root_value() const { return nodes_[0].q; }
  // out: [n*n+1], pass last. Counts saturate at 65535. With prune, a noised search with forced
  // playouts gives its pruned policy target instead of the raw counts.
  void root_visit_counts(uint16_t* out, bool prune = false) const;
  // The root's moves, for diagnostics: prior (after noise), visits, and value for the root's mover.
  struct RootChild {
    go::Point move;
    float prior;
    uint32_t visits;
    double q;  // Mean value of the move for the root's mover; 0 if unvisited.
    bool terminal;
  };
  std::vector<RootChild> root_children() const;
  float root_net_value() const { return nodes_[0].net_value; }
  // Samples proportionally to visits^(1/temperature); temperature <= 0 takes the most visited.
  go::Point choose_move(double temperature);

  // Recomputes all tree statistics from scratch. For tests.
  bool validate() const;

 private:
  struct Node {
    double q = 0;   // Mean value for the player to move at this node.
    double m2 = 0;  // Sum of squared deviations from q.
    uint32_t visits = 0;
    uint32_t first_edge = 0;
    uint16_t num_edges = 0;
    bool terminal = false;
    float net_value = 0;  // Network value, or the exact score at a terminal node.
  };

  struct Edge {
    uint32_t child = 0;  // 0 means unvisited: the root is never a child.
    float prior = 0;
    go::Point move = go::kPass;
  };

  uint32_t select_edge(const Node& node, double sigma_prior, bool is_root, double& sigma);
  // k * sigma_eff * sqrt(N - 1 + 0.01) for a node, as select_edge computes it.
  double exploration_term(const Node& node, double sigma_prior, double* sigma = nullptr) const;
  bool forcing() const { return noise_active_ && params_.forced_playouts > 0; }
  void backup(double value);
  void apply_noise();
  void reset_tree();
  void compact(uint32_t new_root);
  bool validate_node(uint32_t id, const go::Game& game, double& sum_squares) const;

  Params params_;
  int n_;
  double root_sigma_prior_;
  go::Game root_game_;
  go::Game leaf_game_;
  std::mt19937_64 rng_;

  std::vector<Node> nodes_, spare_nodes_;
  std::vector<Edge> edges_, spare_edges_;
  std::vector<uint32_t> path_;
  std::vector<go::Point> legal_;
  std::vector<float> scratch_;
  go::PointMask superko_{};

  int target_visits_ = 0;
  bool noise_active_ = false;
  bool noise_pending_ = false;
};

}  // namespace search
