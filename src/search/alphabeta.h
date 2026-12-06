// Alpha-beta over a stored tree, grown in order of probability along the lines alpha-beta visits (the user's
// design, 2026-12-05; related to realization-probability search, Tsuruoka et al. 2002, and best-first minimax on a
// stored tree, Cohen-Solal 2020).
//
// A node's evaluated children are always a prefix of its children in prior order. A pass of alpha-beta (negamax)
// runs over the evaluated part of the tree only: a node with no evaluated child is a leaf, valued by its network
// evaluation. Every node the pass enters offers one candidate, its next unevaluated child, at the cost of the line
// to it in bits: the sum of -log2(prior) of its moves. After the pass, the ab_expand cheapest candidates are
// evaluated, one position at a time through next_leaf / apply_evaluation (as MCTS's leaves are), and the next pass
// runs. So the tree grows in order of probability, but only where alpha-beta looks: lines refuted early stop
// growing.
//
// Values are the search's utility for the player to move, as in Search. Children are tried in the order of their
// value in the previous pass. The search stops once the tree holds target_visits evaluated positions (the tree kept
// from the previous move counts, as MCTS's root visits do). The move played is the root child with the best value.
#pragma once

#include <cstdint>
#include <random>
#include <vector>

#include "go/board.h"
#include "search/mcts.h"

namespace search {

class AlphaBeta : public Searcher {
 public:
  AlphaBeta(const Params& params, int board_size, uint64_t seed);

  void set_root(const go::Game& game) override;
  void set_utility(const Utility& utility) override;
  const Utility& utility() const override { return utility_; }
  void advance(go::Point move) override;
  void begin(int target_visits, bool add_noise) override;
  bool next_leaf() override;
  const go::Game& leaf_game() const override { return leaf_game_; }
  const go::PointMask& leaf_superko() const override { return superko_; }
  void apply_evaluation(const float* policy, const uint16_t* symmetry, float score, float win = 0) override;
  const go::Game& root_game() const override { return root_game_; }
  go::Point choose_move(double temperature) override;

  // Diagnostics.
  int tree_size() const { return static_cast<int>(nodes_.size()); }
  int passes() const { return passes_; }
  double root_value() const { return nodes_.empty() ? 0.0 : nodes_[0].minimax; }
  // The principal variation of the last pass, from the root.
  std::vector<go::Point> principal_variation() const;

 private:
  struct Node {
    uint32_t parent = 0;         // The root's is itself.
    go::Point move = go::kPass;  // The move that led here.
    uint32_t first_edge = 0;
    uint16_t num_edges = 0;
    uint16_t evaluated_children = 0;  // Children 0 .. evaluated_children - 1 (prior order) have nodes.
    bool evaluated = false;           // Has its value and, unless terminal, its edges.
    bool terminal = false;
    float value = 0;    // Network value (or exact result) for the player to move here.
    float minimax = 0;  // Its value in the last pass.
    uint32_t best = 0;  // Its best child's edge index in the last pass (num_edges: none).
    uint32_t subtree = 0;  // Evaluated positions in its subtree, itself included.
    double sum = 0;        // Their values, each from this node's mover's side.
  };
  struct Edge {
    go::Point move = go::kPass;
    float prior = 0;
    float bits = 0;
    uint32_t child = 0;  // 0: no node yet (the root is never a child).
  };
  struct Candidate {
    double cost;
    uint32_t node;
  };

  // One pass of negamax; collects candidates when collect is set. Returns the value for the node's mover.
  float search(uint32_t id, double cost, float alpha, float beta, bool collect);
  void run_pass(bool collect);
  void reset_tree();
  void play_path(uint32_t id);  // leaf_game_ = the position at node id.
  void add_to_subtrees(uint32_t id, double value);  // A new evaluation at id, into its ancestors' sums.
  void collect_all(uint32_t id, double cost);       // Offers every node of a subtree that can grow.
  int evaluated_count() const { return evaluated_count_; }

  Params params_;
  Utility utility_;
  int n_;
  go::Game root_game_;
  go::Game leaf_game_;
  go::PointMask superko_{};
  std::mt19937_64 rng_;

  std::vector<Node> nodes_;
  std::vector<Edge> edges_;
  std::vector<Candidate> candidates_;
  std::vector<uint32_t> frontier_;  // Nodes whose next unevaluated child is to be expanded.
  uint32_t pending_ = 0;            // The node whose evaluation next_leaf asked for.
  bool pending_set_ = false;
  std::vector<go::Point> legal_, path_moves_;
  std::vector<float> scratch_;
  int evaluated_count_ = 0;
  int target_visits_ = 0;
  int passes_ = 0;
};

}  // namespace search
