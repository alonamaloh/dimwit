// Go rules: incremental chains with exact liberty counts, positional superko,
// and Tromp-Taylor area scoring. Suicide is illegal.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace go {

inline constexpr int kMaxSize = 19;
// One border row/column on each side, shared by all board sizes.
inline constexpr int kStride = kMaxSize + 2;
inline constexpr int kNumPoints = kStride * kStride;

using Point = uint16_t;
// Index 0 is always a border cell, so it can never be a real move.
inline constexpr Point kPass = 0;

enum Color : uint8_t { kEmpty = 0, kBlack = 1, kWhite = 2, kBorder = 3 };

constexpr Color opposite(Color c) { return static_cast<Color>(3 - c); }
constexpr Point make_point(int x, int y) {
  return static_cast<Point>((y + 1) * kStride + x + 1);
}
// Row-major index on an n x n board. Pass maps to n*n.
constexpr int point_index(Point p, int n) {
  return p == kPass ? n * n : (p / kStride - 1) * n + p % kStride - 1;
}

using PointMask = std::array<uint8_t, kNumPoints>;

class Board {
 public:
  explicit Board(int size);

  int size() const { return size_; }
  Color color(Point p) const { return color_[p]; }
  uint64_t hash() const { return hash_; }

  // Valid only on points holding a stone. O(1).
  int liberties(Point p) const { return chain_libs_[head_[p]]; }
  int chain_size(Point p) const { return chain_size_[head_[p]]; }
  Point chain_head(Point p) const { return head_[p]; }
  Point next_in_chain(Point p) const { return next_[p]; }

  // Empty point and not suicide. Ignores superko.
  bool is_pseudo_legal(Point p, Color c) const;
  // Position hash after c plays p. Requires is_pseudo_legal(p, c).
  uint64_t hash_after(Point p, Color c) const;
  // Plays a pseudo-legal move and returns the number of stones captured.
  int play(Point p, Color c);

  // Black area minus white area under Tromp-Taylor rules, before komi.
  // If owner is given, it receives +1 (Black), -1 (White) or 0 per point.
  // With removed, a stone counts as gone when removed[p] holds its color (stones agreed dead, for
  // human-style scoring); every other stone stays, as Tromp-Taylor has it.
  int area_score(std::array<int8_t, kNumPoints>* owner = nullptr, const PointMask* removed = nullptr) const;

 private:
  int size_;
  uint64_t hash_;
  std::array<Color, kNumPoints> color_;
  std::array<Point, kNumPoints> head_;        // Chain representative.
  std::array<Point, kNumPoints> next_;        // Circular list of chain stones.
  std::array<uint16_t, kNumPoints> chain_libs_;  // Indexed by head.
  std::array<uint16_t, kNumPoints> chain_size_;  // Indexed by head.

  int count_liberties(Point head) const;
};

// Open-addressing set of position hashes.
class PositionSet {
 public:
  PositionSet();
  bool contains(uint64_t hash) const;
  void insert(uint64_t hash);

 private:
  std::vector<uint64_t> slots_;
  size_t count_ = 0;
  void grow();
};

class Game {
 public:
  Game(int size, double komi);

  const Board& board() const { return board_; }
  Color to_move() const { return to_move_; }
  // Overrides whose turn it is, for protocols that allow out-of-turn moves.
  void set_to_move(Color c) { to_move_ = c; }
  double komi() const { return komi_; }
  int move_count() const { return move_count_; }
  bool is_over() const { return consecutive_passes_ >= 2; }
  // Network input: the only piece of move history the model sees.
  bool previous_was_pass() const { return consecutive_passes_ > 0; }

  bool is_legal(Point p) const;
  // Returns false, leaving the game unchanged, if the move is illegal.
  bool play(Point p);

  // Network input: 1 where a move is otherwise legal but repeats a position.
  void superko_mask(PointMask& out) const;
  // Lists the legal board moves (pass excluded) and fills the superko mask.
  void classify_moves(std::vector<Point>& legal, PointMask& superko) const;

  // Positive means Black is ahead. removed: as in Board::area_score.
  double final_score(const PointMask* removed = nullptr) const {
    return board_.area_score(nullptr, removed) - komi_;
  }

 private:
  Board board_;
  PositionSet seen_;
  Color to_move_ = kBlack;
  double komi_;
  int consecutive_passes_ = 0;
  int move_count_ = 0;
};

}  // namespace go
