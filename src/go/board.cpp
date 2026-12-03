#include "go/board.h"

#include <algorithm>
#include <bit>
#include <utility>

namespace go {
namespace {

constexpr std::array<int, 4> kDirs = {-kStride, -1, 1, kStride};

struct Zobrist {
  std::array<std::array<uint64_t, 2>, kNumPoints> stone;
  uint64_t empty_board;

  constexpr Zobrist() : stone{}, empty_board{} {
    uint64_t state = 0x9E3779B97F4A7C15ULL;
    auto next = [&state] {  // splitmix64
      state += 0x9E3779B97F4A7C15ULL;
      uint64_t z = state;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
      return z ^ (z >> 31);
    };
    for (auto& per_color : stone) {
      per_color[0] = next();
      per_color[1] = next();
    }
    empty_board = next();
  }
};

constexpr Zobrist kZobrist;

constexpr uint64_t stone_key(Point p, Color c) {
  return kZobrist.stone[p][c - 1];
}

// Collects the distinct chains of color c adjacent to p.
struct AdjacentChains {
  std::array<Point, 4> heads;
  int count = 0;

  void add(Point head) {
    for (int i = 0; i < count; ++i) {
      if (heads[i] == head) return;
    }
    heads[count++] = head;
  }
};

}  // namespace

Board::Board(int size) : size_(size), hash_(kZobrist.empty_board) {
  color_.fill(kBorder);
  head_.fill(0);
  next_.fill(0);
  chain_libs_.fill(0);
  chain_size_.fill(0);
  for (int y = 0; y < size; ++y) {
    for (int x = 0; x < size; ++x) color_[make_point(x, y)] = kEmpty;
  }
}

bool Board::is_pseudo_legal(Point p, Color c) const {
  if (p >= kNumPoints || color_[p] != kEmpty) return false;
  const Color opp = opposite(c);
  for (int d : kDirs) {
    const Point q = static_cast<Point>(p + d);
    const Color cq = color_[q];
    if (cq == kEmpty) return true;
    if (cq == c && liberties(q) > 1) return true;
    if (cq == opp && liberties(q) == 1) return true;
  }
  return false;
}

uint64_t Board::hash_after(Point p, Color c) const {
  uint64_t h = hash_ ^ stone_key(p, c);
  const Color opp = opposite(c);
  AdjacentChains captured;
  for (int d : kDirs) {
    const Point q = static_cast<Point>(p + d);
    if (color_[q] == opp && liberties(q) == 1) captured.add(head_[q]);
  }
  for (int i = 0; i < captured.count; ++i) {
    Point s = captured.heads[i];
    do {
      h ^= stone_key(s, opp);
      s = next_[s];
    } while (s != captured.heads[i]);
  }
  return h;
}

int Board::count_liberties(Point head) const {
  std::array<uint64_t, (kNumPoints + 63) / 64> marked{};
  int libs = 0;
  Point s = head;
  do {
    for (int d : kDirs) {
      const Point q = static_cast<Point>(s + d);
      if (color_[q] != kEmpty) continue;
      const uint64_t bit = 1ULL << (q & 63);
      uint64_t& word = marked[q >> 6];
      if (!(word & bit)) {
        word |= bit;
        ++libs;
      }
    }
    s = next_[s];
  } while (s != head);
  return libs;
}

int Board::play(Point p, Color c) {
  const Color opp = opposite(c);
  color_[p] = c;
  head_[p] = p;
  next_[p] = p;
  chain_size_[p] = 1;
  hash_ ^= stone_key(p, c);

  // The new stone took exactly one liberty from each adjacent enemy chain.
  AdjacentChains enemies;
  for (int d : kDirs) {
    const Point q = static_cast<Point>(p + d);
    if (color_[q] == opp) enemies.add(head_[q]);
  }
  for (int i = 0; i < enemies.count; ++i) --chain_libs_[enemies.heads[i]];

  // Merge friendly chains, relabeling the smaller one each time.
  Point merged = p;
  for (int d : kDirs) {
    const Point q = static_cast<Point>(p + d);
    if (color_[q] != c || head_[q] == merged) continue;
    Point keep = merged;
    Point absorb = head_[q];
    if (chain_size_[keep] < chain_size_[absorb]) std::swap(keep, absorb);
    Point s = absorb;
    do {
      head_[s] = keep;
      s = next_[s];
    } while (s != absorb);
    std::swap(next_[keep], next_[absorb]);
    chain_size_[keep] = static_cast<uint16_t>(chain_size_[keep] + chain_size_[absorb]);
    merged = keep;
  }
  chain_libs_[merged] = static_cast<uint16_t>(count_liberties(merged));

  int captured = 0;
  for (int i = 0; i < enemies.count; ++i) {
    const Point head = enemies.heads[i];
    if (chain_libs_[head] != 0) continue;
    // Clear the whole chain first so the liberty updates below see it empty.
    Point s = head;
    do {
      color_[s] = kEmpty;
      hash_ ^= stone_key(s, opp);
      ++captured;
      s = next_[s];
    } while (s != head);
    // Each removed stone is a new liberty for each distinct adjacent chain.
    do {
      AdjacentChains gaining;
      for (int d : kDirs) {
        const Point q = static_cast<Point>(s + d);
        if (color_[q] == c) gaining.add(head_[q]);
      }
      for (int j = 0; j < gaining.count; ++j) ++chain_libs_[gaining.heads[j]];
      s = next_[s];
    } while (s != head);
  }
  return captured;
}

int Board::area_score(std::array<int8_t, kNumPoints>* owner, const PointMask* removed) const {
  // The color a point counts as: its stone, unless that stone is marked removed.
  const auto color_at = [&](Point p) {
    const Color c = color_[p];
    return removed && (c == kBlack || c == kWhite) && (*removed)[p] == c ? kEmpty : c;
  };
  int score = 0;
  if (owner) owner->fill(0);
  std::array<bool, kNumPoints> visited{};
  std::array<Point, kNumPoints> stack;
  std::array<Point, kNumPoints> region;
  for (int y = 0; y < size_; ++y) {
    for (int x = 0; x < size_; ++x) {
      const Point start = make_point(x, y);
      const Color c = color_at(start);
      if (c != kEmpty) {
        const int sign = c == kBlack ? 1 : -1;
        score += sign;
        if (owner) (*owner)[start] = static_cast<int8_t>(sign);
        continue;
      }
      if (visited[start]) continue;
      int count = 0, top = 0;
      bool touches_black = false, touches_white = false;
      stack[top++] = start;
      visited[start] = true;
      while (top > 0) {
        const Point s = stack[--top];
        region[count++] = s;
        for (int d : kDirs) {
          const Point q = static_cast<Point>(s + d);
          const Color cq = color_at(q);
          if (cq == kBlack) touches_black = true;
          if (cq == kWhite) touches_white = true;
          if (cq == kEmpty && !visited[q]) {
            visited[q] = true;
            stack[top++] = q;
          }
        }
      }
      if (touches_black == touches_white) continue;
      const int sign = touches_black ? 1 : -1;
      score += sign * count;
      if (owner) {
        for (int i = 0; i < count; ++i) (*owner)[region[i]] = static_cast<int8_t>(sign);
      }
    }
  }
  return score;
}

// Zero marks an empty slot, so a (vanishingly unlikely) zero hash is remapped.
static uint64_t slot_key(uint64_t hash) { return hash ? hash : 1; }

PositionSet::PositionSet() : slots_(256, 0) {}

bool PositionSet::contains(uint64_t hash) const {
  const uint64_t key = slot_key(hash);
  const size_t mask = slots_.size() - 1;
  for (size_t i = key & mask;; i = (i + 1) & mask) {
    if (slots_[i] == key) return true;
    if (slots_[i] == 0) return false;
  }
}

void PositionSet::insert(uint64_t hash) {
  if ((count_ + 1) * 2 > slots_.size()) grow();
  const uint64_t key = slot_key(hash);
  const size_t mask = slots_.size() - 1;
  for (size_t i = key & mask;; i = (i + 1) & mask) {
    if (slots_[i] == key) return;
    if (slots_[i] == 0) {
      slots_[i] = key;
      ++count_;
      return;
    }
  }
}

void PositionSet::grow() {
  std::vector<uint64_t> old(slots_.size() * 2, 0);
  old.swap(slots_);
  const size_t mask = slots_.size() - 1;
  for (uint64_t key : old) {
    if (key == 0) continue;
    size_t i = key & mask;
    while (slots_[i] != 0) i = (i + 1) & mask;
    slots_[i] = key;
  }
}

Game::Game(int size, double komi) : board_(size), komi_(komi) {
  seen_.insert(board_.hash());
}

bool Game::is_legal(Point p) const {
  if (is_over()) return false;
  if (p == kPass) return true;
  return board_.is_pseudo_legal(p, to_move_) &&
         !seen_.contains(board_.hash_after(p, to_move_));
}

bool Game::play(Point p) {
  if (!is_legal(p)) return false;
  if (p == kPass) {
    ++consecutive_passes_;
  } else {
    board_.play(p, to_move_);
    seen_.insert(board_.hash());
    consecutive_passes_ = 0;
  }
  to_move_ = opposite(to_move_);
  ++move_count_;
  return true;
}

void Game::superko_mask(PointMask& out) const {
  out.fill(0);
  const int n = board_.size();
  for (int y = 0; y < n; ++y) {
    for (int x = 0; x < n; ++x) {
      const Point p = make_point(x, y);
      if (board_.is_pseudo_legal(p, to_move_) &&
          seen_.contains(board_.hash_after(p, to_move_))) {
        out[p] = 1;
      }
    }
  }
}

void Game::classify_moves(std::vector<Point>& legal, PointMask& superko) const {
  legal.clear();
  superko.fill(0);
  const int n = board_.size();
  for (int y = 0; y < n; ++y) {
    for (int x = 0; x < n; ++x) {
      const Point p = make_point(x, y);
      if (!board_.is_pseudo_legal(p, to_move_)) continue;
      if (seen_.contains(board_.hash_after(p, to_move_))) {
        superko[p] = 1;
      } else {
        legal.push_back(p);
      }
    }
  }
}

}  // namespace go
