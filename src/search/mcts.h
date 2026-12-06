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
#include <memory>
#include <random>
#include <vector>

#include "go/board.h"

namespace search {

// What the search maximizes, for the player to move:
//
//   utility = (margin + K * win) * C / (K + C)
//
// win is in [-1, 1] and C is the inverse slope of win against margin near an even game,
// so near an even game one point of margin is worth one point of utility whatever K is,
// and the search constants need no change. K = 0 is the pure score search. The margin
// here is raw area: komi only moves it by a constant, but it decides who wins.
struct Utility {
  Utility() = default;
  // K, C and komi; human scoring (dead, pass_bonus) is set on the result when wanted.
  Utility(double k, double c, double komi_points) : win_weight(k), scale(c), komi(komi_points) {}

  double win_weight = 0;  // K
  double scale = 0;       // C. Must be positive when K is.
  double komi = 0;
  // Human-style scoring (play against people only; self-play and CGOS leave both unset):
  // finished games are scored with these stones removed, as Board::area_score's removed.
  std::shared_ptr<const go::PointMask> dead;
  // Points added to the margin of whoever ends the game by passing, so that passing wins ties
  // with moves that change nothing (capturing stones already counted dead). Below one point, so
  // never worth a real point of area.
  double pass_bonus = 0;

  bool values_wins() const { return win_weight > 0; }
  // Komi for the player to move: positive when they give it.
  double komi_for(go::Color mover) const { return mover == go::kBlack ? komi : -komi; }
  // With K = 0 the margin passes through unchanged.
  float value(double margin, double win) const {
    if (!values_wins()) return static_cast<float>(margin);
    return static_cast<float>((margin + win_weight * win) * scale / (win_weight + scale));
  }
  // The exact result from the side to move: of a finished game, or if the game ended now. The margin is the
  // Game's final_score (after its own komi); komi then decides the win. At most one of the two komis may be
  // nonzero (check_komi), or it would count twice. Real play keeps komi in the utility and Games at 0; tests
  // use a Game komi to shift every value.
  // ender: +1 when the side to move would end the game by passing now, -1 when the other side
  // just ended it, 0 for neither (pass_bonus goes to whoever ends it).
  float terminal(const go::Game& game, int ender = 0) const;
  // Throws std::invalid_argument unless K, C and komi make sense.
  void check() const;
};

// Throws std::invalid_argument if both the game and the utility have nonzero komi.
void check_komi(const go::Game& game, const Utility& utility);

struct Params {
  double exploration = 2.5;          // k, per standard deviation of value.
  double variance_prior_weight = 2;  // w0, in visits.
  double sigma_min = 0.5;            // Floor on the value stdev, in points.
  double fpu_reduction = 0.5;        // In standard deviations. Zero at a noised root.
  // True: every node starts from the root's sigma prior (board size / 3), so a node is searched the same wherever
  // it sits, and a subtree grown while pondering or before tree reuse means what a fresh search would. False (the
  // original): below the root each node starts from its parent's measured spread. Default true since 2026-12-05
  // (the user's choice, after CGOS game 284637 and a 1,600-game match: +0.29 +/- 0.24 points per game).
  bool fixed_sigma_prior = true;
  // When positive, the exploration scale (sigma_eff, in points) is this constant at every node instead of the
  // node's measured spread: plain PUCT, exploration * constant_sigma * sqrt(N) * prior / (1 + n). Zero: measured.
  double constant_sigma = 0;
  // HighNoon's slowly growing exploration constant: at a node with N visits the constant is
  // exploration + exploration_growth * log(1 + N / exploration_base). Zero growth: constant.
  double exploration_growth = 0;
  double exploration_base = 1000;
  // Alpha-beta instead of MCTS (search::AlphaBeta, the user's idea of 2026-12-05): minimax over the stored tree;
  // after each pass, the ab_expand most probable children among the nodes the pass visited are evaluated.
  // Weighted backups (the user's idea, 2026-12-05): a value reaching a node through a move whose Q is below the best
  // of its visited siblings counts less in the Q of that node and its ancestors, by exp(backup_weight * (Q - max Q))
  // per such choice (Q in utility points), so exploration does not blur the values. 0: plain means. Sequential
  // search only. Visit counts, and so exploration and the move played, are unchanged.
  double backup_weight = 0;
  bool alpha_beta = false;
  int ab_expand = 8;
  // While a node still has unevaluated moves, its mover gets at least the node's own network value ("stand pat"):
  // its best unexplored move is presumed about as good as the evaluation says, so one weak top move does not make
  // the whole node look bad.
  bool ab_stand_pat = false;
  // Whether nodes where alpha-beta cut off also offer their next move for expansion (the first version did).
  bool ab_grow_cut_nodes = false;
  // Averaging near the leaves (the user's hybrid): a node whose subtree holds at most ab_average_below evaluated
  // positions is valued by their mean, each from the node's mover's side (as MCTS's Q), instead of by minimax.
  // 0: plain alpha-beta.
  int ab_average_below = 0;
  // Robust move choice: the best-valued root move among those whose subtree is at least this fraction of the
  // largest root subtree (0: any evaluated root move).
  double ab_root_min_fraction = 0;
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

// What a game-playing loop needs from a search that asks for one network evaluation at a time.
class Searcher {
 public:
  virtual ~Searcher() = default;
  virtual void set_root(const go::Game& game) = 0;
  virtual void set_utility(const Utility& utility) = 0;
  virtual const Utility& utility() const = 0;
  virtual void advance(go::Point move) = 0;
  virtual void begin(int target_visits, bool add_noise) = 0;
  virtual bool next_leaf() = 0;
  virtual const go::Game& leaf_game() const = 0;
  virtual const go::PointMask& leaf_superko() const = 0;
  virtual void apply_evaluation(const float* policy, const uint16_t* symmetry, float score, float win = 0) = 0;
  virtual const go::Game& root_game() const = 0;
  virtual go::Point choose_move(double temperature) = 0;
};

// MCTS (Search) or alpha-beta (AlphaBeta), as params.alpha_beta says.
std::unique_ptr<Searcher> make_searcher(const Params& params, int board_size, uint64_t seed);

class Search : public Searcher {
 public:
  Search(const Params& params, int board_size, uint64_t seed);

  // Starts a new tree at this position.
  void set_root(const go::Game& game) override;
  // Sets what the search maximizes (the default is pure margin) and drops the tree.
  void set_utility(const Utility& utility) override;
  const Utility& utility() const override { return utility_; }
  // Plays a legal move at the root and keeps its subtree.
  void advance(go::Point move) override;
  // Prepares a search that stops once the root has target_visits visits.
  void begin(int target_visits, bool add_noise) override;

  // Descends until a position needs the network. False once the search is complete.
  bool next_leaf() override;
  const go::Game& leaf_game() const override { return leaf_game_; }
  const go::PointMask& leaf_superko() const override { return superko_; }
  // policy: [n*n+1] logits, pass last. symmetry maps a canonical index to the
  // network's index (nullptr for identity). score and win are from the leaf mover's side; win, in
  // [-1, 1], is used only when the utility values wins.
  void apply_evaluation(const float* policy, const uint16_t* symmetry, float score, float win = 0) override;

  const go::Game& root_game() const override { return root_game_; }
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
  go::Point choose_move(double temperature) override;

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
    double weight_sum = 0;  // With backup_weight: the sum of the weights of the values in q.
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
  Utility utility_;
  int n_;
  double root_sigma_prior_;
  go::Game root_game_;
  go::Game leaf_game_;
  std::mt19937_64 rng_;

  std::vector<Node> nodes_, spare_nodes_;
  std::vector<Edge> edges_, spare_edges_;
  std::vector<uint32_t> path_;
  std::vector<double> path_factors_;  // With backup_weight: the factor of the move chosen at path_[k].
  std::vector<go::Point> legal_;
  std::vector<float> scratch_;
  go::PointMask superko_{};

  int target_visits_ = 0;
  bool noise_active_ = false;
  bool noise_pending_ = false;
};

}  // namespace search
