// Checks the incremental board against an independent brute-force reference
// that stores full positions, so it shares neither chains nor hashing.
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include "go/board.h"

using namespace go;

#define CHECK(cond)                                                   \
  do {                                                                \
    if (!(cond)) {                                                    \
      std::fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                                                   \
    }                                                                 \
  } while (0)

namespace {

class Reference {
 public:
  explicit Reference(int n) : n_(n), grid_(n * n, 0) { seen_.insert(grid_); }

  int at(int x, int y) const { return grid_[x + y * n_]; }

  // Returns {stones in chain, liberties} for the chain at index i.
  static std::pair<int, int> flood(const std::vector<int>& g, int n, int i,
                                   std::vector<int>* stones = nullptr) {
    std::vector<char> visited(n * n, 0), lib(n * n, 0);
    std::vector<int> stack{i};
    visited[i] = 1;
    int count = 0, libs = 0;
    while (!stack.empty()) {
      const int s = stack.back();
      stack.pop_back();
      ++count;
      if (stones) stones->push_back(s);
      const int x = s % n, y = s / n;
      const int nx[4] = {x - 1, x + 1, x, x};
      const int ny[4] = {y, y, y - 1, y + 1};
      for (int k = 0; k < 4; ++k) {
        if (nx[k] < 0 || ny[k] < 0 || nx[k] >= n || ny[k] >= n) continue;
        const int q = nx[k] + ny[k] * n;
        if (g[q] == 0 && !lib[q]) {
          lib[q] = 1;
          ++libs;
        } else if (g[q] == g[i] && !visited[q]) {
          visited[q] = 1;
          stack.push_back(q);
        }
      }
    }
    return {count, libs};
  }

  std::pair<int, int> chain(int x, int y) const {
    return flood(grid_, n_, x + y * n_);
  }

  // Returns false if the move is occupied or suicide.
  bool result(int x, int y, int c, std::vector<int>& out) const {
    const int i = x + y * n_;
    if (grid_[i] != 0) return false;
    out = grid_;
    out[i] = c;
    const int nx[4] = {x - 1, x + 1, x, x};
    const int ny[4] = {y, y, y - 1, y + 1};
    for (int k = 0; k < 4; ++k) {
      if (nx[k] < 0 || ny[k] < 0 || nx[k] >= n_ || ny[k] >= n_) continue;
      const int q = nx[k] + ny[k] * n_;
      if (out[q] != 3 - c) continue;
      std::vector<int> stones;
      if (flood(out, n_, q, &stones).second == 0) {
        for (int s : stones) out[s] = 0;
      }
    }
    return flood(out, n_, i).second > 0;
  }

  bool repeats(const std::vector<int>& position) const {
    return seen_.count(position) > 0;
  }

  void commit(std::vector<int> position) {
    grid_ = std::move(position);
    seen_.insert(grid_);
  }

  int score() const {
    int total = 0;
    std::vector<char> visited(n_ * n_, 0);
    for (int i = 0; i < n_ * n_; ++i) {
      if (grid_[i] == 1) ++total;
      if (grid_[i] == 2) --total;
      if (grid_[i] != 0 || visited[i]) continue;
      std::vector<int> stack{i};
      visited[i] = 1;
      int region = 0;
      bool black = false, white = false;
      while (!stack.empty()) {
        const int s = stack.back();
        stack.pop_back();
        ++region;
        const int x = s % n_, y = s / n_;
        const int nx[4] = {x - 1, x + 1, x, x};
        const int ny[4] = {y, y, y - 1, y + 1};
        for (int k = 0; k < 4; ++k) {
          if (nx[k] < 0 || ny[k] < 0 || nx[k] >= n_ || ny[k] >= n_) continue;
          const int q = nx[k] + ny[k] * n_;
          black |= grid_[q] == 1;
          white |= grid_[q] == 2;
          if (grid_[q] == 0 && !visited[q]) {
            visited[q] = 1;
            stack.push_back(q);
          }
        }
      }
      if (black && !white) total += region;
      if (white && !black) total -= region;
    }
    return total;
  }

 private:
  int n_;
  std::vector<int> grid_;
  std::set<std::vector<int>> seen_;
};

struct Stats {
  long moves = 0, points = 0, superko = 0, suicide = 0, finished = 0;
};

void compare_random_game(int n, std::mt19937_64& rng, Stats& stats) {
  Game game(n, 0.5);
  Reference ref(n);
  const int max_moves = 3 * n * n + 20;
  PointMask mask;

  for (int ply = 0; ply < max_moves && !game.is_over(); ++ply) {
    const int c = game.to_move();
    game.superko_mask(mask);
    std::vector<std::pair<Point, std::vector<int>>> legal;

    for (int y = 0; y < n; ++y) {
      for (int x = 0; x < n; ++x) {
        const Point p = make_point(x, y);
        CHECK(static_cast<int>(game.board().color(p)) == ref.at(x, y));
        if (ref.at(x, y) != 0) {
          const auto [stones, libs] = ref.chain(x, y);
          CHECK(game.board().chain_size(p) == stones);
          CHECK(game.board().liberties(p) == libs);
          int walked = 0;
          Point s = p;
          do {
            CHECK(game.board().chain_head(s) == game.board().chain_head(p));
            s = game.board().next_in_chain(s);
            ++walked;
          } while (s != p);
          CHECK(walked == stones);
        }

        std::vector<int> after;
        const bool pseudo = ref.result(x, y, c, after);
        const bool repeat = pseudo && ref.repeats(after);
        CHECK(game.board().is_pseudo_legal(p, game.to_move()) == pseudo);
        CHECK((mask[p] != 0) == repeat);
        CHECK(game.is_legal(p) == (pseudo && !repeat));
        stats.points++;
        stats.superko += repeat;
        stats.suicide += ref.at(x, y) == 0 && !pseudo;
        if (pseudo && !repeat) legal.emplace_back(p, std::move(after));
      }
    }
    std::array<int8_t, kNumPoints> owner;
    CHECK(game.board().area_score(&owner) == ref.score());
    int owned = 0;
    for (int8_t o : owner) owned += o;
    CHECK(owned == ref.score());

    const bool pass = legal.empty() || rng() % 40 == 0;
    if (pass) {
      CHECK(game.play(kPass));
    } else {
      auto& choice = legal[rng() % legal.size()];
      CHECK(game.play(choice.first));
      ref.commit(std::move(choice.second));
    }
    stats.moves++;
  }
  stats.finished += game.is_over();
  CHECK(game.board().area_score() == ref.score());
}

void play_all(Game& g, std::initializer_list<std::pair<int, int>> moves) {
  for (auto [x, y] : moves) CHECK(g.play(make_point(x, y)));
}

void test_rules() {
  {  // Simple ko is forbidden until the position has changed.
    Game g(5, 7.5);
    play_all(g, {{1, 0}, {2, 0}, {0, 1}, {1, 1}, {1, 2}, {3, 1}, {4, 4}, {2, 2}});
    CHECK(g.board().liberties(make_point(1, 1)) == 1);
    CHECK(g.play(make_point(2, 1)));  // Black captures the ko.
    CHECK(g.board().color(make_point(1, 1)) == kEmpty);
    const Point retake = make_point(1, 1);
    CHECK(g.board().is_pseudo_legal(retake, kWhite));
    CHECK(!g.is_legal(retake));
    PointMask mask;
    g.superko_mask(mask);
    CHECK(mask[retake] == 1);
    CHECK(!g.play(retake));
    play_all(g, {{4, 3}, {0, 4}});
    CHECK(g.is_legal(retake));
  }
  {  // Suicide is illegal and is not reported as superko.
    Game g(3, 0.5);
    play_all(g, {{1, 0}, {2, 2}, {0, 1}});
    const Point corner = make_point(0, 0);
    CHECK(!g.is_legal(corner));
    PointMask mask;
    g.superko_mask(mask);
    CHECK(mask[corner] == 0);
  }
  {  // Two passes end the game, and area scoring applies komi.
    Game g(3, 7.5);
    CHECK(g.play(make_point(0, 0)));
    CHECK(!g.previous_was_pass());
    CHECK(g.play(kPass));
    CHECK(g.previous_was_pass());
    CHECK(g.play(kPass));
    CHECK(g.is_over());
    CHECK(g.final_score() == 1.5);
    CHECK(!g.play(make_point(1, 1)));
  }
  {  // Human-style scoring: removed stones count as empty, but only stones of the marked color.
    Game g(5, 0.0);
    play_all(g, {{1, 0}, {3, 0}, {1, 1}, {3, 1}, {1, 2}, {3, 2}, {1, 3}, {3, 3}, {1, 4}, {3, 4}});
    CHECK(g.play(kPass));
    CHECK(g.play(make_point(0, 0)));  // A white stone inside Black's area, dead to a human.
    // Strict Tromp-Taylor: it stays. Black 5 stones; White 5 + 5 + 1; columns 0 and 2 neutral.
    CHECK(g.final_score() == -6);
    PointMask removed{};
    removed[make_point(0, 0)] = kWhite;
    CHECK(g.final_score(&removed) == 0);  // Column 0 becomes Black's: 10 each.
    std::array<int8_t, kNumPoints> owner;
    CHECK(g.board().area_score(&owner, &removed) == 0);
    CHECK(owner[make_point(0, 0)] == 1 && owner[make_point(0, 4)] == 1);
    removed[make_point(0, 0)] = kBlack;  // A mark of the other color removes nothing.
    CHECK(g.final_score(&removed) == -6);
  }
  {  // A move between passes resets the pass count.
    Game g(5, 0.5);
    CHECK(g.play(kPass));
    CHECK(g.play(make_point(2, 2)));
    CHECK(!g.previous_was_pass());
    CHECK(g.play(kPass));
    CHECK(!g.is_over());
  }
}

}  // namespace

int main() {
  test_rules();
  std::puts("rule cases: ok");

  std::mt19937_64 rng(20261120);
  const std::pair<int, int> plan[] = {{2, 3000}, {3, 3000}, {4, 2000}, {5, 1000},
                                      {7, 200},  {9, 100},  {13, 25},  {19, 6}};
  for (auto [n, games] : plan) {
    Stats s;
    for (int i = 0; i < games; ++i) compare_random_game(n, rng, s);
    std::printf("%2dx%-2d games=%-5d finished=%-5ld moves=%-7ld points=%-9ld superko=%-7ld suicide=%ld\n",
                n, n, games, s.finished, s.moves, s.points, s.superko, s.suicide);
    CHECK(s.moves > 0);
  }
  std::puts("all board tests passed");
  return 0;
}
