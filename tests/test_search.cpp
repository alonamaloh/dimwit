// Tests the search with a fake network whose value is the current area score.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <utility>
#include <random>
#include <vector>

#include "go/board.h"
#include "nn/features.h"
#include "search/mcts.h"

using namespace go;
using search::Params;
using search::Search;

#define CHECK(cond)                                                   \
  do {                                                                \
    if (!(cond)) {                                                    \
      std::fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                                                   \
    }                                                                 \
  } while (0)

namespace {

// Evaluates leaves as area score plus a bias toward Black, with uniform policy.
// jitter adds a small hash-derived value so that no two positions tie exactly.
void run_search(Search& s, int n, int visits, bool noise, double black_bias = 0,
                bool jitter = false) {
  std::vector<float> logits(n * n + 1, 0.0f);
  s.begin(visits, noise);
  while (s.next_leaf()) {
    const Game& g = s.leaf_game();
    double black = g.board().area_score() - g.komi() + black_bias;
    if (jitter) black += static_cast<double>(g.board().hash() % 1024) / 1024.0;
    s.apply_evaluation(logits.data(), nullptr,
                       static_cast<float>(g.to_move() == kBlack ? black : -black));
  }
}

Game game_from(int n, double komi, std::initializer_list<Point> moves) {
  Game g(n, komi);
  for (Point p : moves) CHECK(g.play(p));
  return g;
}

void test_tree_invariants() {
  std::mt19937_64 rng(5);
  long moves = 0;
  for (int n : {2, 3, 5, 9}) {
    const int games = n <= 5 ? 60 : 10;
    for (int i = 0; i < games; ++i) {
      Game start(n, 0.5);
      Search s(Params{}, n, rng());
      s.set_root(start);
      const int cap = 3 * n * n;
      while (!s.root_game().is_over() && s.root_game().move_count() < cap) {
        const int visits = 2 + static_cast<int>(rng() % 120);
        run_search(s, n, visits, rng() % 2 == 0);
        CHECK(s.root_visits() >= visits);
        CHECK(s.validate());

        std::vector<uint16_t> counts(n * n + 1);
        s.root_visit_counts(counts.data());
        long sum = 0;
        for (uint16_t c : counts) sum += c;
        CHECK(sum == s.root_visits() - 1);

        const Point move = s.choose_move(rng() % 2 ? 0.5 : 0.0);
        const int reused = counts[point_index(move, n)];
        CHECK(reused > 0);
        s.advance(move);
        CHECK(s.root_visits() == reused);
        if (!s.root_game().is_over()) {
          // A reused root must still be a valid tree before any new visits.
          CHECK(s.validate());
        }
        ++moves;
      }
    }
  }
  std::printf("tree invariants: ok over %ld searched moves\n", moves);
}

void test_takes_big_capture() {
  // Capturing the lone White stone leaves Black owning the whole board.
  Search s(Params{}, 5, 1);
  s.set_root(game_from(5, 0.5, {make_point(1, 0), make_point(0, 0)}));
  run_search(s, 5, 300, false);
  CHECK(s.choose_move(0) == make_point(0, 1));
  CHECK(s.validate());
}

void test_ends_game_when_that_is_best() {
  // White just passed. Passing wins the exact score of +9, and the fake network
  // rates every continuation 5 points lower for Black.
  Search s(Params{}, 3, 2);
  s.set_root(game_from(3, 0.0, {make_point(0, 0), kPass}));
  run_search(s, 3, 300, false, -5.0);
  CHECK(s.choose_move(0) == kPass);
  CHECK(s.validate());
}

void test_pass_floor() {
  // White just passed, so Black can end the game at the exact score of +9. The fake network rates
  // the position 5 points lower; its value must be raised to the floor. Without the pass it is not.
  Search after_pass(Params{}, 3, 4);
  after_pass.set_root(game_from(3, 0.0, {make_point(0, 0), kPass}));
  run_search(after_pass, 3, 1, false, -5.0);
  CHECK(std::fabs(after_pass.root_net_value() - 9.0f) < 1e-6);
  Search no_pass(Params{}, 3, 4);
  no_pass.set_root(game_from(3, 0.0, {make_point(0, 0), make_point(2, 2)}));
  run_search(no_pass, 3, 1, false, -5.0);
  CHECK(no_pass.root_net_value() < 1.0f);
}

void test_does_not_concede_by_passing() {
  // Black has no stones and is losing 9 points if the game ends now.
  Search s(Params{}, 3, 3);
  s.set_root(game_from(3, 0.0, {kPass, make_point(1, 1)}));
  run_search(s, 3, 300, false);
  CHECK(s.choose_move(0) != kPass);
  CHECK(s.validate());
}

void test_score_shift_invariance() {
  // Komi 60 shifts every value in the tree by the same 60 points for Black.
  const auto opening = {make_point(2, 2), make_point(1, 1), make_point(3, 1), make_point(1, 3)};
  Search base(Params{}, 7, 9), shifted(Params{}, 7, 9);
  base.set_root(game_from(7, 0.0, opening));
  shifted.set_root(game_from(7, 60.0, opening));
  run_search(base, 7, 800, false, 0.0, true);
  run_search(shifted, 7, 800, false, 0.0, true);
  std::vector<uint16_t> a(50), b(50);
  base.root_visit_counts(a.data());
  shifted.root_visit_counts(b.data());
  long l1 = 0;
  for (int i = 0; i < 50; ++i) l1 += std::abs(a[i] - b[i]);
  std::printf("score shift of 60 points: visit L1 difference %ld of 799\n", l1);
  CHECK(l1 <= 16);
}

void test_symmetry() {
  const int n = 7;
  const nn::Symmetries symmetries(n);
  const Game g = game_from(n, 0.0, {make_point(1, 0), make_point(4, 2), make_point(6, 5)});
  std::vector<int16_t> base(nn::kRawPlanes * n * n), transformed(nn::kRawPlanes * n * n);
  float global[1];
  PointMask ko;
  g.superko_mask(ko);
  nn::encode_raw(g, ko, nullptr, base.data(), global, true);
  for (int s = 0; s < nn::kNumSymmetries; ++s) {
    const uint16_t* map = symmetries.get(s);
    std::vector<int> hits(n * n, 0);
    for (int i = 0; i < n * n; ++i) hits[map[i]]++;
    for (int h : hits) CHECK(h == 1);

    nn::encode_raw(g, ko, map, transformed.data(), global, true);
    for (int plane = 0; plane < nn::kRawPlanes; ++plane) {
      for (int i = 0; i < n * n; ++i) {
        CHECK(transformed[plane * n * n + map[i]] == base[plane * n * n + i]);
      }
    }

    // A policy spike at the transformed index must land on the canonical move.
    const Point target = make_point(3, 5);
    std::vector<float> logits(n * n + 1, -20.0f);
    logits[map[point_index(target, n)]] = 10.0f;
    Search search(Params{}, n, 13);
    search.set_root(g);
    search.begin(20, false);
    while (search.next_leaf()) {
      search.apply_evaluation(logits.data(), map, 0.0f);
    }
    CHECK(search.choose_move(0) == target);
  }
}

}  // namespace

// Temperature 1 without mixing is plain softmax. A higher temperature flattens the priors,
// and uniform mixing gives every move at least its share.
void test_prior_temperature_and_mixing() {
  const std::vector<float> logits = {4.0f, 1.0f, 0.0f, -6.0f};
  const int count = static_cast<int>(logits.size());
  double sum = 0;
  std::vector<double> softmax(count);
  for (int i = 0; i < count; ++i) sum += softmax[i] = std::exp(static_cast<double>(logits[i]));
  Params plain;
  std::vector<float> p = logits;
  search::priors_from_logits(plain, p.data(), count);
  for (int i = 0; i < count; ++i) CHECK(std::fabs(p[i] - softmax[i] / sum) < 1e-6);

  Params warm;
  warm.policy_temperature = 1.4;
  warm.uniform_prior = 0.02;
  std::vector<float> q = logits;
  search::priors_from_logits(warm, q.data(), count);
  double total = 0;
  for (int i = 0; i < count; ++i) {
    total += q[i];
    CHECK(q[i] >= 0.02 / count - 1e-7);
  }
  CHECK(std::fabs(total - 1) < 1e-5);
  CHECK(q[0] < p[0] && q[3] > p[3]);
  CHECK(q[0] > q[1] && q[1] > q[2] && q[2] > q[3]);
}

// The center is both the policy's favourite and best: 20 for Black once Black holds it, 18 otherwise.
// Root noise gives a few other moves a first visit; after that, only forced playouts read them.
void peaked_search(Search& s, int n, int visits) {
  const Point center = make_point(n / 2, n / 2);
  std::vector<float> logits(n * n + 1, 0.0f);
  logits[point_index(center, n)] = 6.0f;
  s.begin(visits, true);
  while (s.next_leaf()) {
    const Game& g = s.leaf_game();
    const double black = g.board().color(center) == kBlack ? 20.0 : 18.0;
    s.apply_evaluation(logits.data(), nullptr, static_cast<float>(g.to_move() == kBlack ? black : -black));
  }
}

void test_forced_playouts() {
  const int n = 7, visits = 800;
  Params forced;
  forced.forced_playouts = 2;
  Search s(forced, n, 11), plain(Params{}, n, 11);
  s.set_root(Game(n, 0.5));
  plain.set_root(Game(n, 0.5));
  peaked_search(s, n, visits);
  peaked_search(plain, n, visits);
  CHECK(s.validate() && plain.validate());

  std::vector<uint16_t> raw(n * n + 1), pruned(n * n + 1), plain_raw(n * n + 1), plain_pruned(n * n + 1);
  s.root_visit_counts(raw.data());
  s.root_visit_counts(pruned.data(), true);
  plain.root_visit_counts(plain_raw.data());
  plain.root_visit_counts(plain_pruned.data(), true);
  CHECK(plain_raw == plain_pruned);  // Nothing to prune without forced playouts.

  int best = 0, read = 0, plain_read = 0;
  long raw_sum = 0, pruned_sum = 0;
  for (int i = 0; i <= n * n; ++i) {
    if (raw[i] > raw[best]) best = i;
    CHECK(pruned[i] <= raw[i] && pruned[i] != 1);
    raw_sum += raw[i];
    pruned_sum += pruned[i];
    read += raw[i] >= 2;
    plain_read += plain_raw[i] >= 2;
  }
  CHECK(pruned[best] == raw[best]);
  CHECK(pruned_sum < raw_sum);
  CHECK(read > plain_read);  // Forcing reads more of the underrated moves.
  std::printf("forced playouts: %d moves with 2+ visits (%d without), target keeps %ld of %ld visits\n",
              read, plain_read, pruned_sum, raw_sum);
}

// Human-style scoring: finished games are scored with the marked stones removed, and the player
// who ends the game gets the pass bonus in the margin only, never in who wins.
void test_human_scoring_terminal() {
  Game g(5, 0.0);
  for (auto [x, y] : {std::pair{1, 0}, {3, 0}, {1, 1}, {3, 1}, {1, 2}, {3, 2}, {1, 3}, {3, 3}, {1, 4}, {3, 4}}) {
    CHECK(g.play(make_point(x, y)));
  }
  CHECK(g.play(kPass));
  CHECK(g.play(make_point(0, 0)));  // White's dead stone in Black's area.
  CHECK(g.play(kPass));
  CHECK(g.play(kPass));
  CHECK(g.is_over() && g.to_move() == kBlack);

  search::Utility strict(0, 0, 0);
  CHECK(std::fabs(strict.terminal(g) - -6) < 1e-6);
  CHECK(std::fabs(strict.terminal(g, -1) - -6) < 1e-6);  // No bonus unless set.

  search::Utility human(0, 0, 0);
  auto dead = std::make_shared<PointMask>();
  dead->fill(0);
  (*dead)[make_point(0, 0)] = kWhite;
  human.dead = dead;
  human.pass_bonus = 0.5;
  human.check();
  CHECK(std::fabs(human.terminal(g) - 0) < 1e-6);
  CHECK(std::fabs(human.terminal(g, -1) - -0.5) < 1e-6);  // White ended it: White's bonus.
  CHECK(std::fabs(human.terminal(g, +1) - 0.5) < 1e-6);

  search::Utility wins(20, 4, 0);  // The bonus never turns a draw into a win.
  wins.dead = dead;
  wins.pass_bonus = 0.5;
  CHECK(std::fabs(wins.terminal(g, +1) - 0.5f * 4 / 24) < 1e-6);

  // Komi in both the game and the utility would count twice, so a search refuses the pair, in either order.
  for (int order = 0; order < 2; ++order) {
    Search s(Params{}, 5, 1);
    bool threw = false;
    try {
      if (order == 0) {
        s.set_utility(search::Utility(20, 4, 7.5));
        s.set_root(Game(5, 7.5));
      } else {
        s.set_root(Game(5, 7.5));
        s.set_utility(search::Utility(20, 4, 7.5));
      }
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
  }

  search::Utility bad(0, 0, 0);
  bad.pass_bonus = 1;  // A whole point is real area.
  bool threw = false;
  try {
    bad.check();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
}

int main() {
  test_human_scoring_terminal();
  test_prior_temperature_and_mixing();
  test_tree_invariants();
  test_takes_big_capture();
  test_ends_game_when_that_is_best();
  test_pass_floor();
  test_does_not_concede_by_passing();
  test_score_shift_invariance();
  test_symmetry();
  test_forced_playouts();
  std::puts("all search tests passed");
  return 0;
}
