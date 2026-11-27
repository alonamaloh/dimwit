#include "go/ladder.h"

#include <array>

namespace go {
namespace {

constexpr int kNodeBudget = 400;  // Searched positions per question.
constexpr int kMaxDepth = 80;     // Attacker moves; far beyond any ladder on a 19x19 board.
constexpr int kDirections[4] = {-kStride, -1, 1, kStride};

// Adds p to the sorted list unless it is there already. Sorted lists make the search order depend
// only on the position, not on how its chains happen to be linked, so the node budget runs out
// in the same places however the board was built.
void insert_sorted(Point* list, int& count, int max, Point p) {
  int i = 0;
  while (i < count && list[i] < p) ++i;
  if ((i < count && list[i] == p) || count == max) return;
  for (int j = count; j > i; --j) list[j] = list[j - 1];
  list[i] = p;
  ++count;
}

// Fills out with the liberties of the chain at p, in increasing order. The chain must have at
// most max of them.
void chain_liberties(const Board& b, Point p, Point* out, int max) {
  Point found[2];
  int count = 0;
  const Point head = b.chain_head(p);
  Point s = head;
  do {
    for (int d : kDirections) {
      const Point q = static_cast<Point>(s + d);
      if (b.color(q) == kEmpty) insert_sorted(found, count, 2, q);
    }
    s = b.next_in_chain(s);
  } while (s != head);
  for (int i = 0; i < count && i < max; ++i) out[i] = found[i];
}

class Reader {
 public:
  bool out_of_budget() const { return out_of_budget_; }

  // Attacker to move; the chain at target has at most two liberties.
  bool captures(const Board& b, Point target, int depth) {
    if (!spend() || depth == 0) {
      out_of_budget_ = true;
      return false;
    }
    const int libs = b.liberties(target);
    if (libs == 1) return true;
    if (libs > 2) return false;
    Point lib[2];
    chain_liberties(b, target, lib, 2);
    const Color attacker = opposite(b.color(target));
    for (Point move : lib) {
      if (!b.is_pseudo_legal(move, attacker)) continue;
      Board after = b;
      after.play(move, attacker);
      const bool escaped = escapes(after, target, depth - 1);
      if (out_of_budget_) return false;
      if (!escaped) return true;
    }
    return false;
  }

  // Defender to move.
  bool escapes(const Board& b, Point target, int depth) {
    if (!spend()) return true;
    if (b.liberties(target) >= 2) return true;
    const Color defender = b.color(target), attacker = opposite(defender);
    // Extending from the last liberty, or capturing an attacker chain in atari next to the target.
    Point options[16];
    int count = 0;
    Point extend = kPass;
    chain_liberties(b, target, &extend, 1);
    insert_sorted(options, count, 16, extend);
    const Point head = b.chain_head(target);
    Point s = head;
    do {
      for (int d : kDirections) {
        const Point q = static_cast<Point>(s + d);
        if (b.color(q) != attacker || b.liberties(q) != 1) continue;
        Point capture = kPass;
        chain_liberties(b, q, &capture, 1);
        insert_sorted(options, count, 16, capture);
      }
      s = b.next_in_chain(s);
    } while (s != head);

    for (int i = 0; i < count; ++i) {
      if (!b.is_pseudo_legal(options[i], defender)) continue;
      Board after = b;
      after.play(options[i], defender);
      const int libs = after.liberties(target);
      if (libs >= 3) return true;
      if (libs == 2) {
        const bool captured = captures(after, target, depth);
        if (out_of_budget_) return true;
        if (!captured) return true;
      }
    }
    return false;
  }

 private:
  int nodes_ = 0;
  bool out_of_budget_ = false;

  bool spend() {
    if (++nodes_ > kNodeBudget) out_of_budget_ = true;
    return !out_of_budget_;
  }
};

}  // namespace

bool ladder_captures(const Board& board, Point target, bool* unknown) {
  Reader r;
  const bool result = r.captures(board, target, kMaxDepth);
  if (unknown) *unknown = r.out_of_budget();
  return result;
}

bool ladder_escapes(const Board& board, Point target, bool* unknown) {
  Reader r;
  const bool result = r.escapes(board, target, kMaxDepth);
  if (unknown) *unknown = r.out_of_budget();
  return result;
}

void ladder_plane(const Board& board, Color me, int16_t* out, const uint16_t* symmetry) {
  const int n = board.size();
  std::array<int16_t, kNumPoints> code{};
  std::array<uint8_t, kNumPoints> done{};
  for (int y = 0; y < n; ++y) {
    for (int x = 0; x < n; ++x) {
      const Point p = make_point(x, y);
      const Color c = board.color(p);
      if (c != kBlack && c != kWhite) continue;
      const Point head = board.chain_head(p);
      if (done[head]) continue;
      done[head] = 1;
      const int libs = board.liberties(p);
      if (libs > 2) continue;
      bool unknown = false;
      int16_t mark = kLadderNone;
      if (libs == 1) {
        // Whoever owns the chain moves first. My chain: I am to move. Theirs: as if they were.
        if (!ladder_escapes(board, p, &unknown) && !unknown) {
          mark = c == me ? kLadderMineDead : kLadderTheirsDead;
        }
      } else if (c == me) {
        if (ladder_captures(board, p, &unknown) && !unknown) mark = kLadderMineThreatened;
      } else {
        Point lib[2];
        chain_liberties(board, p, lib, 2);
        for (Point move : lib) {
          if (!board.is_pseudo_legal(move, me)) continue;
          Board after = board;
          after.play(move, me);
          if (!ladder_escapes(after, p, &unknown) && !unknown) {
            mark = kLadderTheirsCapturable;
            code[move] = kLadderWorkingMove;
          }
        }
      }
      if (mark == kLadderNone) continue;
      Point s = head;
      do {
        code[s] = mark;
        s = board.next_in_chain(s);
      } while (s != head);
    }
  }
  for (int y = 0, i = 0; y < n; ++y) {
    for (int x = 0; x < n; ++x, ++i) out[symmetry ? symmetry[i] : i] = code[make_point(x, y)];
  }
}

}  // namespace go
