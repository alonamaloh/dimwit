#include "search/alphabeta.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace search {

std::unique_ptr<Searcher> make_searcher(const Params& params, int board_size, uint64_t seed) {
  if (params.alpha_beta) return std::make_unique<AlphaBeta>(params, board_size, seed);
  return std::make_unique<Search>(params, board_size, seed);
}

AlphaBeta::AlphaBeta(const Params& params, int board_size, uint64_t seed)
    : params_(params), n_(board_size), root_game_(board_size, 0.0), leaf_game_(board_size, 0.0), rng_(seed) {
  if (params_.ab_expand < 1) throw std::invalid_argument("AlphaBeta: ab_expand must be at least 1");
  reset_tree();
}

void AlphaBeta::reset_tree() {
  nodes_.assign(1, Node{});
  edges_.clear();
  frontier_.clear();
  candidates_.clear();
  pending_set_ = false;
  evaluated_count_ = 0;
}

void AlphaBeta::set_root(const go::Game& game) {
  check_komi(game, utility_);
  root_game_ = game;
  reset_tree();
}

void AlphaBeta::set_utility(const Utility& utility) {
  utility.check();
  check_komi(root_game_, utility);
  utility_ = utility;
  reset_tree();
}

void AlphaBeta::begin(int target_visits, bool /*add_noise*/) {
  target_visits_ = target_visits;
  frontier_.clear();
  pending_set_ = false;
}

void AlphaBeta::play_path(uint32_t id) {
  path_moves_.clear();
  while (id != 0) {
    path_moves_.push_back(nodes_[id].move);
    id = nodes_[id].parent;
  }
  leaf_game_ = root_game_;
  for (auto it = path_moves_.rbegin(); it != path_moves_.rend(); ++it) {
    if (!leaf_game_.play(*it)) throw std::logic_error("AlphaBeta: illegal move in tree");
  }
}

bool AlphaBeta::next_leaf() {
  while (true) {
    if (!nodes_[0].evaluated) {
      play_path(0);
      if (leaf_game_.is_over()) throw std::logic_error("AlphaBeta: the game is over at the root");
      leaf_game_.classify_moves(legal_, superko_);
      pending_ = 0;
      pending_set_ = true;
      return true;
    }
    if (evaluated_count_ >= target_visits_) return false;
    if (frontier_.empty()) {
      run_pass(true);
      if (candidates_.empty()) return false;  // Nothing left to expand.
      const size_t k = std::min<size_t>(params_.ab_expand, candidates_.size());
      std::partial_sort(candidates_.begin(), candidates_.begin() + k, candidates_.end(),
                        [](const Candidate& a, const Candidate& b) { return a.cost < b.cost; });
      for (size_t i = 0; i < k; ++i) frontier_.push_back(candidates_[i].node);
      std::reverse(frontier_.begin(), frontier_.end());  // Cheapest first, popped from the back.
    }
    const uint32_t parent = frontier_.back();
    frontier_.pop_back();
    const uint32_t edge = nodes_[parent].first_edge + nodes_[parent].evaluated_children;
    const uint32_t id = static_cast<uint32_t>(nodes_.size());
    Node child;
    child.parent = parent;
    child.move = edges_[edge].move;
    nodes_.push_back(child);
    edges_[edge].child = id;
    ++nodes_[parent].evaluated_children;
    play_path(id);
    if (leaf_game_.is_over()) {
      Node& node = nodes_[id];
      node.terminal = true;
      node.evaluated = true;
      node.value = utility_.terminal(leaf_game_, -1);
      node.minimax = node.value;
      ++evaluated_count_;
      add_to_subtrees(id, node.value);
      continue;
    }
    leaf_game_.classify_moves(legal_, superko_);
    pending_ = id;
    pending_set_ = true;
    return true;
  }
}

void AlphaBeta::apply_evaluation(const float* policy, const uint16_t* symmetry, float score, float win) {
  if (!pending_set_) throw std::logic_error("AlphaBeta: no evaluation was asked for");
  pending_set_ = false;
  const uint32_t id = pending_;
  const int count = static_cast<int>(legal_.size()) + 1;  // Pass is always legal.
  scratch_.resize(count);
  for (int i = 0; i < count; ++i) {
    const go::Point move = i + 1 < count ? legal_[i] : go::kPass;
    const int index = go::point_index(move, n_);
    const int net_index = (symmetry && move != go::kPass) ? symmetry[index] : index;
    scratch_[i] = policy[net_index];
  }
  priors_from_logits(params_, scratch_.data(), count);

  // Right after a pass, the player to move can end the game by passing at its exact result.
  float value = utility_.value(score, win);
  if (leaf_game_.previous_was_pass()) value = std::max(value, utility_.terminal(leaf_game_, +1));

  const uint32_t first = static_cast<uint32_t>(edges_.size());
  for (int i = 0; i < count; ++i) {
    Edge e;
    e.move = i + 1 < count ? legal_[i] : go::kPass;
    e.prior = scratch_[i];
    e.bits = static_cast<float>(-std::log2(std::max(e.prior, 1e-30f)));
    edges_.push_back(e);
  }
  // Prior order, so the evaluated children are always a prefix.
  std::stable_sort(edges_.begin() + first, edges_.end(),
                   [](const Edge& a, const Edge& b) { return a.prior > b.prior; });
  Node& node = nodes_[id];
  node.first_edge = first;
  node.num_edges = static_cast<uint16_t>(count);
  node.evaluated = true;
  node.value = value;
  node.minimax = value;
  node.best = node.num_edges;
  ++evaluated_count_;
  add_to_subtrees(id, value);
}

void AlphaBeta::add_to_subtrees(uint32_t id, double value) {
  while (true) {
    Node& node = nodes_[id];
    ++node.subtree;
    node.sum += value;
    if (id == 0) break;
    id = node.parent;
    value = -value;
  }
}

void AlphaBeta::collect_all(uint32_t id, double cost) {
  const Node& node = nodes_[id];
  if (!node.evaluated || node.terminal) return;
  if (node.evaluated_children < node.num_edges) {
    candidates_.push_back({cost + edges_[node.first_edge + node.evaluated_children].bits, id});
  }
  for (uint32_t i = 0; i < node.evaluated_children; ++i) {
    const Edge& e = edges_[node.first_edge + i];
    collect_all(e.child, cost + e.bits);
  }
}

void AlphaBeta::run_pass(bool collect) {
  candidates_.clear();
  constexpr float kInf = std::numeric_limits<float>::infinity();
  search(0, 0.0, -kInf, kInf, collect);
  ++passes_;
}

float AlphaBeta::search(uint32_t id, double cost, float alpha, float beta, bool collect) {
  const Node node = nodes_[id];  // A copy: the vectors do not grow during a pass, but this keeps it simple.
  const bool can_grow = collect && node.evaluated && !node.terminal && node.evaluated_children < node.num_edges;
  const auto offer = [&] {
    candidates_.push_back({cost + edges_[node.first_edge + node.evaluated_children].bits, id});
  };
  // Averaging near the leaves: a small subtree is valued by its mean, and all of it may grow. Not the root.
  if (id != 0 && !node.terminal && params_.ab_average_below > 0 &&
      node.subtree <= static_cast<uint32_t>(params_.ab_average_below)) {
    const float mean = static_cast<float>(node.sum / node.subtree);
    if (collect) collect_all(id, cost);
    nodes_[id].minimax = mean;
    nodes_[id].best = node.num_edges;
    return mean;
  }
  if (node.terminal || node.evaluated_children == 0) {
    if (can_grow) offer();
    nodes_[id].minimax = node.value;
    nodes_[id].best = node.num_edges;
    return node.value;
  }
  // The evaluated children, best first by their value in the last pass.
  std::vector<uint32_t> order(node.evaluated_children);
  for (uint32_t i = 0; i < node.evaluated_children; ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    return nodes_[edges_[node.first_edge + a].child].minimax < nodes_[edges_[node.first_edge + b].child].minimax;
  });
  float best = -std::numeric_limits<float>::infinity();
  uint32_t best_edge = order[0];
  // Not at the root, which must choose a real move.
  if (params_.ab_stand_pat && id != 0 && node.evaluated_children < node.num_edges) {
    best = node.value;
    best_edge = node.num_edges;  // No child yet: the principal variation ends here.
    if (best > alpha) alpha = best;
    if (alpha >= beta) {
      nodes_[id].minimax = best;
      nodes_[id].best = node.num_edges;
      if (can_grow && params_.ab_grow_cut_nodes) offer();
      return best;
    }
  }
  for (uint32_t i : order) {
    const Edge& e = edges_[node.first_edge + i];
    const float v = -search(e.child, cost + e.bits, -beta, -alpha, collect);
    if (v > best) {
      best = v;
      best_edge = i;
    }
    if (v > alpha) alpha = v;
    if (alpha >= beta) break;
  }
  // A cut node has already proven enough: one reply refutes the line, so it needs no more moves (unless
  // ab_grow_cut_nodes). PV and all nodes offer their next move.
  if (can_grow && (alpha < beta || params_.ab_grow_cut_nodes)) offer();
  nodes_[id].minimax = best;
  nodes_[id].best = best_edge;
  return best;
}

go::Point AlphaBeta::choose_move(double /*temperature*/) {
  const Node& root = nodes_[0];
  if (!root.evaluated || root.num_edges == 0) throw std::logic_error("AlphaBeta::choose_move: root not evaluated");
  if (root.evaluated_children == 0) return edges_[root.first_edge].move;  // The policy's favorite.
  run_pass(false);
  if (std::getenv("DIMWIT_AB_DEBUG")) {
    const Node& r = nodes_[0];
    std::fprintf(stderr, "ab: move %d tree %zu evaluated %d passes %d root net %.2f minimax %.2f; children %d of %d:",
                 root_game_.move_count(), nodes_.size(), evaluated_count_, passes_, r.value, r.minimax,
                 r.evaluated_children, r.num_edges);
    for (uint32_t i = 0; i < r.evaluated_children && i < 6; ++i) {
      const Edge& e = edges_[r.first_edge + i];
      std::fprintf(stderr, " [%d p%.3f v%.2f n%d]", static_cast<int>(e.move), e.prior, -nodes_[e.child].minimax,
                   static_cast<int>(nodes_[e.child].evaluated_children));
    }
    std::fprintf(stderr, " best %u pv %zu\n", r.best, principal_variation().size());
  }
  if (params_.ab_root_min_fraction <= 0) return edges_[nodes_[0].first_edge + nodes_[0].best].move;
  const Node& r = nodes_[0];
  uint32_t largest = 0;
  for (uint32_t i = 0; i < r.evaluated_children; ++i) {
    largest = std::max(largest, nodes_[edges_[r.first_edge + i].child].subtree);
  }
  const double floor = params_.ab_root_min_fraction * largest;
  // The root's pass ends at a cutoff-free node, so every evaluated root child has a value from this pass.
  uint32_t best = r.num_edges;
  float best_value = -std::numeric_limits<float>::infinity();
  for (uint32_t i = 0; i < r.evaluated_children; ++i) {
    const Node& c = nodes_[edges_[r.first_edge + i].child];
    if (c.subtree < floor) continue;
    if (-c.minimax > best_value) {
      best_value = -c.minimax;
      best = i;
    }
  }
  return edges_[r.first_edge + best].move;
}

std::vector<go::Point> AlphaBeta::principal_variation() const {
  std::vector<go::Point> pv;
  uint32_t id = 0;
  while (nodes_[id].evaluated && nodes_[id].best < nodes_[id].evaluated_children) {
    const Edge& e = edges_[nodes_[id].first_edge + nodes_[id].best];
    pv.push_back(e.move);
    id = e.child;
  }
  return pv;
}

void AlphaBeta::advance(go::Point move) {
  const Node& root = nodes_[0];
  uint32_t child = 0;
  if (root.evaluated) {
    for (uint32_t i = 0; i < root.evaluated_children; ++i) {
      if (edges_[root.first_edge + i].move == move) child = edges_[root.first_edge + i].child;
    }
  }
  if (!root_game_.play(move)) throw std::logic_error("AlphaBeta::advance: illegal move");
  if (child == 0 || !nodes_[child].evaluated || nodes_[child].terminal) {
    reset_tree();
    return;
  }
  // Keep the subtree at child: copy it breadth first into fresh storage.
  std::vector<Node> nodes;
  std::vector<Edge> edges;
  std::vector<uint32_t> queue = {child};
  std::vector<uint32_t> new_id = {0};  // new_id[k] for queue[k].
  nodes.push_back(nodes_[child]);
  nodes[0].parent = 0;
  nodes[0].move = go::kPass;
  int evaluated = 0;
  for (size_t k = 0; k < queue.size(); ++k) {
    const Node& old = nodes_[queue[k]];
    const uint32_t me = new_id[k];
    if (old.evaluated) ++evaluated;
    if (!old.evaluated || old.terminal) continue;
    const uint32_t first = static_cast<uint32_t>(edges.size());
    for (uint32_t i = 0; i < old.num_edges; ++i) {
      Edge e = edges_[old.first_edge + i];
      if (e.child != 0) {
        const uint32_t id = static_cast<uint32_t>(nodes.size());
        Node copy = nodes_[e.child];
        copy.parent = me;
        nodes.push_back(copy);
        queue.push_back(e.child);
        new_id.push_back(id);
        e.child = id;
      }
      edges.push_back(e);
    }
    nodes[me].first_edge = first;
  }
  nodes_.swap(nodes);
  edges_.swap(edges);
  frontier_.clear();
  candidates_.clear();
  pending_set_ = false;
  evaluated_count_ = evaluated;
}

}  // namespace search
