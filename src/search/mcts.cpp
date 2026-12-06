#include "search/mcts.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace search {
namespace {

// Added to the score of a root move owed forced playouts. Scores are in points, far below this.
constexpr double kForcedBonus = 1e12;


}  // namespace

float Utility::terminal(const go::Game& game, int ender) const {
  const double black = game.final_score(dead.get());  // After the Game's komi; see check_komi.
  const double margin = game.to_move() == go::kBlack ? black : -black;
  const double after_komi = margin - komi_for(game.to_move());
  // The bonus moves the margin only, never who wins.
  return value(margin + ender * pass_bonus, after_komi > 0 ? 1.0 : after_komi < 0 ? -1.0 : 0.0);
}

void Utility::check() const {
  if (!(win_weight >= 0) || !std::isfinite(win_weight) || !std::isfinite(komi) ||
      !(pass_bonus >= 0 && pass_bonus < 1) ||
      (win_weight > 0 && !(scale > 0 && std::isfinite(scale)))) {
    throw std::invalid_argument("invalid search utility");
  }
}

void priors_from_logits(const Params& params, float* values, int count) {
  float max_logit = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < count; ++i) max_logit = std::max(max_logit, values[i]);
  // Float arithmetic, so that temperature 1 and no mixing reproduce plain softmax exactly.
  const float temperature = static_cast<float>(params.policy_temperature);
  double sum = 0;
  for (int i = 0; i < count; ++i) {
    values[i] = std::exp((values[i] - max_logit) / temperature);
    sum += values[i];
  }
  const double mix = params.uniform_prior;
  for (int i = 0; i < count; ++i) {
    values[i] = static_cast<float>((1 - mix) * (values[i] / sum) + mix / count);
  }
}

Search::Search(const Params& params, int board_size, uint64_t seed)
    : params_(params),
      n_(board_size),
      root_sigma_prior_(board_size / 3.0),
      root_game_(board_size, 0.0),
      leaf_game_(board_size, 0.0),
      rng_(seed) {
  reset_tree();
}

void Search::reset_tree() {
  nodes_.clear();
  edges_.clear();
  nodes_.emplace_back();
}

void check_komi(const go::Game& game, const Utility& utility) {
  if (game.komi() != 0 && utility.komi != 0) {
    throw std::invalid_argument("komi set in both the game and the search utility would count twice");
  }
}

void Search::set_root(const go::Game& game) {
  check_komi(game, utility_);
  root_game_ = game;
  reset_tree();
}

void Search::set_utility(const Utility& utility) {
  utility.check();
  check_komi(root_game_, utility);
  utility_ = utility;
  reset_tree();
}

void Search::advance(go::Point move) {
  const Node& root = nodes_[0];
  uint32_t child = 0;
  for (uint32_t i = 0; i < root.num_edges; ++i) {
    const Edge& e = edges_[root.first_edge + i];
    if (e.move == move) {
      child = e.child;
      break;
    }
  }
  if (!root_game_.play(move)) throw std::logic_error("Search::advance: illegal move");
  if (child == 0) {
    reset_tree();
  } else {
    compact(child);
  }
}

// Copies the subtree at new_root to the front of fresh storage, breadth first.
void Search::compact(uint32_t new_root) {
  spare_nodes_.clear();
  spare_edges_.clear();
  spare_nodes_.push_back(nodes_[new_root]);
  for (size_t i = 0; i < spare_nodes_.size(); ++i) {
    const uint32_t old_first = spare_nodes_[i].first_edge;
    const uint32_t count = spare_nodes_[i].num_edges;
    spare_nodes_[i].first_edge = static_cast<uint32_t>(spare_edges_.size());
    for (uint32_t j = 0; j < count; ++j) {
      Edge e = edges_[old_first + j];
      if (e.child != 0) {
        spare_nodes_.push_back(nodes_[e.child]);
        e.child = static_cast<uint32_t>(spare_nodes_.size() - 1);
      }
      spare_edges_.push_back(e);
    }
  }
  nodes_.swap(spare_nodes_);
  edges_.swap(spare_edges_);
}

void Search::begin(int target_visits, bool add_noise) {
  target_visits_ = target_visits;
  noise_active_ = add_noise;
  noise_pending_ = add_noise;
  if (noise_pending_ && nodes_[0].num_edges > 0) apply_noise();
}

void Search::apply_noise() {
  noise_pending_ = false;
  const Node& root = nodes_[0];
  if (root.num_edges < 2) return;
  std::gamma_distribution<double> gamma(params_.dirichlet_total_alpha / root.num_edges, 1.0);
  scratch_.resize(root.num_edges);
  double sum = 0;
  for (float& v : scratch_) {
    v = static_cast<float>(gamma(rng_));
    sum += v;
  }
  if (sum <= 0) return;
  const double w = params_.dirichlet_weight;
  for (uint32_t i = 0; i < root.num_edges; ++i) {
    float& prior = edges_[root.first_edge + i].prior;
    prior = static_cast<float>((1 - w) * prior + w * scratch_[i] / sum);
  }
}

double Search::exploration_term(const Node& node, double sigma_prior, double* sigma) const {
  const double w0 = params_.variance_prior_weight;
  const double variance = (w0 * sigma_prior * sigma_prior + node.m2) / (w0 + node.visits);
  if (sigma) *sigma = std::sqrt(variance);
  const double sigma_eff = params_.constant_sigma > 0 ? params_.constant_sigma
                                                     : std::sqrt(variance + params_.sigma_min * params_.sigma_min);
  const double k = params_.exploration +
                   params_.exploration_growth * std::log1p(static_cast<double>(node.visits) / params_.exploration_base);
  return k * sigma_eff * std::sqrt(static_cast<double>(node.visits - 1) + 0.01);
}

uint32_t Search::select_edge(const Node& node, double sigma_prior, bool is_root, double& sigma) {
  const double explore = exploration_term(node, sigma_prior, &sigma);
  const double w0 = params_.variance_prior_weight;
  const double variance = (w0 * sigma_prior * sigma_prior + node.m2) / (w0 + node.visits);
  const double sigma_eff = params_.constant_sigma > 0 ? params_.constant_sigma
                                                     : std::sqrt(variance + params_.sigma_min * params_.sigma_min);

  const Edge* edges = edges_.data() + node.first_edge;
  double visited_prior = 0;
  for (uint32_t i = 0; i < node.num_edges; ++i) {
    if (edges[i].child != 0) visited_prior += edges[i].prior;
  }
  const bool noised_root = is_root && noise_active_;
  const double parent_weight =
      noised_root && params_.root_fpu_net ? 0.0 : std::min(1.0, visited_prior * visited_prior);
  const double reduction = noised_root ? 0.0 : params_.fpu_reduction;
  const double fpu = parent_weight * node.q + (1 - parent_weight) * node.net_value -
                     reduction * sigma_eff * std::sqrt(visited_prior);
  // Forced playouts: a visited root move below its minimum is chosen before any other move.
  const bool force = is_root && forcing();
  const double force_total = params_.forced_playouts * static_cast<double>(node.visits - 1);

  uint32_t best = 0, ties = 0;
  double best_score = -std::numeric_limits<double>::infinity();
  for (uint32_t i = 0; i < node.num_edges; ++i) {
    const Edge& e = edges[i];
    double q = fpu, child_visits = 0;
    if (e.child != 0) {
      const Node& child = nodes_[e.child];
      q = -child.q;
      child_visits = child.visits;
    }
    double score = q + explore * e.prior / (1 + child_visits);
    if (force && e.child != 0 && child_visits < std::sqrt(force_total * e.prior)) score += kForcedBonus;
    if (score > best_score) {
      best_score = score;
      best = i;
      ties = 1;
    } else if (score == best_score) {
      ++ties;
      if (rng_() % ties == 0) best = i;
    }
  }
  return node.first_edge + best;
}

bool Search::next_leaf() {
  while (nodes_[0].visits < static_cast<uint32_t>(target_visits_)) {
    leaf_game_ = root_game_;
    path_.clear();
    path_factors_.clear();
    uint32_t id = 0;
    double sigma_prior = root_sigma_prior_;
    bool reached_terminal = false;

    while (true) {
      path_.push_back(id);
      Node& node = nodes_[id];
      if (node.terminal) {
        reached_terminal = true;
        break;
      }
      if (node.num_edges == 0) {
        if (leaf_game_.is_over()) {
          node.terminal = true;
          node.net_value = utility_.terminal(leaf_game_, -1);
          reached_terminal = true;
          break;
        }
        leaf_game_.classify_moves(legal_, superko_);
        return true;
      }
      double sigma = 0;
      const uint32_t edge = select_edge(node, sigma_prior, id == 0, sigma);
      if (!params_.fixed_sigma_prior) sigma_prior = sigma;
      if (params_.backup_weight > 0) {
        // The chosen move's Q against the best visited sibling's, from this node's mover's side. A move not yet
        // visited has no Q: its first value counts fully.
        double best = -std::numeric_limits<double>::infinity(), chosen = 0;
        bool known = false;
        for (uint32_t i = 0; i < node.num_edges; ++i) {
          const uint32_t c = edges_[node.first_edge + i].child;
          if (c == 0 || nodes_[c].visits == 0) continue;
          const double q = -nodes_[c].q;
          best = std::max(best, q);
          if (node.first_edge + i == edge) {
            chosen = q;
            known = true;
          }
        }
        path_factors_.push_back(known ? std::exp(params_.backup_weight * (chosen - best)) : 1.0);
      }
      if (edges_[edge].child == 0) {
        edges_[edge].child = static_cast<uint32_t>(nodes_.size());
        nodes_.emplace_back();  // Invalidates node.
      }
      if (!leaf_game_.play(edges_[edge].move)) {
        throw std::logic_error("Search: illegal move in tree");
      }
      id = edges_[edge].child;
    }
    if (reached_terminal) backup(nodes_[path_.back()].net_value);
  }
  return false;
}

void Search::apply_evaluation(const float* policy, const uint16_t* symmetry, float score, float win) {
  const uint32_t id = path_.back();
  const int count = static_cast<int>(legal_.size()) + 1;  // Pass is always legal.

  scratch_.resize(count);
  for (int i = 0; i < count; ++i) {
    const go::Point move = i + 1 < count ? legal_[i] : go::kPass;
    const int index = go::point_index(move, n_);
    const int net_index = (symmetry && move != go::kPass) ? symmetry[index] : index;
    scratch_[i] = policy[net_index];
  }
  priors_from_logits(params_, scratch_.data(), count);

  // Right after a pass, the player to move can end the game by passing at its exact result, so the
  // position is worth at least that much to them.
  float value = utility_.value(score, win);
  if (leaf_game_.previous_was_pass()) value = std::max(value, utility_.terminal(leaf_game_, +1));

  Node& node = nodes_[id];
  node.first_edge = static_cast<uint32_t>(edges_.size());
  node.num_edges = static_cast<uint16_t>(count);
  node.net_value = value;
  for (int i = 0; i < count; ++i) {
    Edge e;
    e.move = i + 1 < count ? legal_[i] : go::kPass;
    e.prior = scratch_[i];
    edges_.push_back(e);
  }
  if (id == 0 && noise_pending_) apply_noise();
  backup(value);
}

void Search::backup(double value) {
  if (params_.backup_weight > 0) {
    // path_factors_[k] is the factor of the move chosen at path_[k]; the leaf counts fully at itself.
    double weight = 1;
    for (size_t k = path_.size(); k-- > 0;) {
      if (k + 1 < path_.size()) weight *= path_factors_[k];
      Node& node = nodes_[path_[k]];
      ++node.visits;
      node.weight_sum += weight;
      const double delta = value - node.q;
      node.q += weight * delta / node.weight_sum;
      node.m2 += weight * delta * (value - node.q);
      value = -value;
    }
    return;
  }
  for (auto it = path_.rbegin(); it != path_.rend(); ++it) {
    Node& node = nodes_[*it];
    ++node.visits;
    const double delta = value - node.q;
    node.q += delta / node.visits;
    node.m2 += delta * (value - node.q);
    value = -value;
  }
}

void Search::root_visit_counts(uint16_t* out, bool prune) const {
  std::fill_n(out, n_ * n_ + 1, uint16_t{0});
  const Node& root = nodes_[0];
  const Edge* edges = edges_.data() + root.first_edge;
  prune = prune && forcing() && root.visits > 1;
  uint32_t best = root.num_edges;
  double explore = 0, best_score = 0;
  if (prune) {
    for (uint32_t i = 0; i < root.num_edges; ++i) {
      if (edges[i].child == 0) continue;
      if (best == root.num_edges || nodes_[edges[i].child].visits > nodes_[edges[best].child].visits) best = i;
    }
    explore = exploration_term(root, root_sigma_prior_);
    const Node& b = nodes_[edges[best].child];
    best_score = -b.q + explore * edges[best].prior / (1.0 + b.visits);
  }
  const double force_total = params_.forced_playouts * static_cast<double>(root.visits - 1);
  for (uint32_t i = 0; i < root.num_edges; ++i) {
    const Edge& e = edges[i];
    if (e.child == 0) continue;
    const Node& child = nodes_[e.child];
    double visits = child.visits;
    if (prune && i != best) {
      // The fewest visits, down to visits - forced, at which this move would still not be chosen
      // over the most visited one.
      const double floor = visits - std::sqrt(force_total * e.prior);
      const double q = -child.q;
      double needed = visits;
      if (q < best_score) needed = explore * e.prior / (best_score - q) - 1.0;
      visits = std::min(visits, std::ceil(std::max(floor, needed)));
      if (visits <= 1) visits = 0;
    }
    out[go::point_index(e.move, n_)] = static_cast<uint16_t>(std::min(visits, 65535.0));
  }
}

std::vector<Search::RootChild> Search::root_children() const {
  std::vector<RootChild> out;
  const Node& root = nodes_[0];
  for (uint32_t i = 0; i < root.num_edges; ++i) {
    const Edge& e = edges_[root.first_edge + i];
    RootChild c{e.move, e.prior, 0, 0.0, false};
    if (e.child != 0) {
      const Node& child = nodes_[e.child];
      c.visits = child.visits;
      c.q = -child.q;
      c.terminal = child.terminal;
    }
    out.push_back(c);
  }
  return out;
}

go::Point Search::choose_move(double temperature) {
  const Node& root = nodes_[0];
  if (root.num_edges == 0) throw std::logic_error("Search::choose_move: root not expanded");
  const Edge* edges = edges_.data() + root.first_edge;

  uint32_t most = 0;
  for (uint32_t i = 0; i < root.num_edges; ++i) {
    if (edges[i].child != 0) most = std::max(most, nodes_[edges[i].child].visits);
  }
  if (most == 0) {
    const Edge* best = std::max_element(
        edges, edges + root.num_edges,
        [](const Edge& a, const Edge& b) { return a.prior < b.prior; });
    return best->move;
  }

  scratch_.resize(root.num_edges);
  double total = 0;
  for (uint32_t i = 0; i < root.num_edges; ++i) {
    const uint32_t v = edges[i].child != 0 ? nodes_[edges[i].child].visits : 0;
    double weight;
    if (temperature <= 0) {
      weight = v == most ? 1.0 : 0.0;
    } else {
      weight = v == 0 ? 0.0 : std::pow(static_cast<double>(v) / most, 1.0 / temperature);
    }
    scratch_[i] = static_cast<float>(weight);
    total += scratch_[i];
  }
  double r = std::uniform_real_distribution<double>(0.0, total)(rng_);
  uint32_t last = 0;
  for (uint32_t i = 0; i < root.num_edges; ++i) {
    if (scratch_[i] <= 0) continue;
    last = i;
    r -= scratch_[i];
    if (r < 0) return edges[i].move;
  }
  return edges[last].move;  // Rounding left a sliver of r.
}

bool Search::validate() const {
  double sum_squares = 0;
  return validate_node(0, root_game_, sum_squares);
}

bool Search::validate_node(uint32_t id, const go::Game& game, double& sum_squares) const {
  const Node& node = nodes_[id];
  if (node.visits == 0) return false;
  double total = 0;
  if (node.terminal) {
    if (!game.is_over() || node.net_value != utility_.terminal(game, -1)) return false;
    total = static_cast<double>(node.visits) * node.net_value;
    sum_squares = static_cast<double>(node.visits) * node.net_value * node.net_value;
  } else {
    if (game.is_over() || node.num_edges == 0) return false;
    std::vector<go::Point> legal;
    go::PointMask superko;
    game.classify_moves(legal, superko);
    if (node.num_edges != legal.size() + 1) return false;

    std::vector<uint8_t> seen(go::kNumPoints, 0);
    total = node.net_value;
    sum_squares = static_cast<double>(node.net_value) * node.net_value;
    uint32_t child_visits = 0;
    double prior_sum = 0;
    for (uint32_t i = 0; i < node.num_edges; ++i) {
      const Edge& e = edges_[node.first_edge + i];
      if (seen[e.move] || !game.is_legal(e.move) || !(e.prior >= 0)) return false;
      seen[e.move] = 1;
      prior_sum += e.prior;
      if (e.child == 0) continue;
      go::Game next = game;
      next.play(e.move);
      double child_squares = 0;
      if (!validate_node(e.child, next, child_squares)) return false;
      const Node& child = nodes_[e.child];
      total -= child.q * child.visits;
      sum_squares += child_squares;
      child_visits += child.visits;
    }
    if (node.visits != child_visits + 1) return false;
    if (!(std::fabs(prior_sum - 1.0) <= 1e-3)) return false;
  }
  const double visits = node.visits;
  if (std::fabs(node.q * visits - total) > 1e-6 * (1 + std::fabs(total))) return false;
  const double expected_m2 = sum_squares - visits * node.q * node.q;
  return node.m2 >= -1e-6 && std::fabs(node.m2 - expected_m2) <= 1e-6 * (1 + sum_squares);
}

}  // namespace search
