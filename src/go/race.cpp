#include "go/race.h"

#include <algorithm>
#include <array>
#include <cstdlib>

namespace go {
namespace {

constexpr int kDirs[4] = {1, -1, kStride, -kStride};
constexpr int kFar = 3;  // Distance class "3 or more".

// Adds head to the list (at most cap entries) unless it is already there.
template <int cap>
inline void add_unique(std::array<Point, cap>& list, int& count, Point head) {
  for (int i = 0; i < count; ++i) {
    if (list[i] == head) return;
  }
  if (count < cap) list[count++] = head;
}

}  // namespace

void race_planes(const Board& board, int16_t* out, const uint16_t* symmetry) {
  const int n = board.size(), area = n * n;
  for (int i = 0; i < kRacePlanes * area; ++i) out[i] = 0;

  // Distance class (1, 2, 3 = far) of each empty point to the nearest stone of each colour: the length of the
  // shortest path to it through empty points (the user's definition, 2026-12-10). 1: next to such a stone;
  // 2: an empty neighbour is next to one. dist[c][p] for c in {kBlack, kWhite}; only empty points are used.
  std::array<std::array<uint8_t, kNumPoints>, 3> dist;
  for (int c = kBlack; c <= kWhite; ++c) {
    auto& d = dist[c];
    d.fill(kFar);
    for (int y = 0; y < n; ++y) {
      for (int x = 0; x < n; ++x) {
        const Point p = make_point(x, y);
        if (board.color(p) != kEmpty) continue;
        for (int dir : kDirs) {
          if (board.color(static_cast<Point>(p + dir)) == c) {
            d[p] = 1;
            break;
          }
        }
      }
    }
    for (int y = 0; y < n; ++y) {
      for (int x = 0; x < n; ++x) {
        const Point p = make_point(x, y);
        if (board.color(p) != kEmpty || d[p] == 1) continue;
        for (int dir : kDirs) {
          const Point q = static_cast<Point>(p + dir);
          if (board.color(q) == kEmpty && d[q] == 1) {
            d[p] = 2;
            break;
          }
        }
      }
    }
  }

  // Per chain (indexed by head): counts, and up to two liberties (enough for the protected test).
  std::array<std::array<int16_t, kRacePlanes>, kNumPoints> counts{};
  std::array<std::array<Point, 2>, kNumPoints> some_libs{};
  std::array<uint8_t, kNumPoints> lib_seen{};
  std::array<int16_t, kNumPoints> min_enemy{};

  // Liberties by class, and the first two liberties of each chain.
  for (int y = 0; y < n; ++y) {
    for (int x = 0; x < n; ++x) {
      const Point p = make_point(x, y);
      if (board.color(p) != kEmpty) continue;
      std::array<Point, 4> heads;
      int k = 0;
      for (int dir : kDirs) {
        const Point q = static_cast<Point>(p + dir);
        const Color c = board.color(q);
        if (c == kBlack || c == kWhite) add_unique<4>(heads, k, board.chain_head(q));
      }
      for (int i = 0; i < k; ++i) {
        const Point h = heads[i];
        const Color enemy = opposite(board.color(h));
        ++counts[h][dist[enemy][p] - 1];
        if (lib_seen[h] < 2) some_libs[h][lib_seen[h]++] = p;
      }
    }
  }

  // Second-order liberties: empty points next to a liberty of the chain, not liberties of it themselves.
  for (int y = 0; y < n; ++y) {
    for (int x = 0; x < n; ++x) {
      const Point m = make_point(x, y);
      if (board.color(m) != kEmpty) continue;
      std::array<Point, 4> own;  // Chains for which m is a liberty: excluded.
      int ko = 0;
      for (int dir : kDirs) {
        const Point q = static_cast<Point>(m + dir);
        const Color c = board.color(q);
        if (c == kBlack || c == kWhite) add_unique<4>(own, ko, board.chain_head(q));
      }
      std::array<Point, 16> heads;
      int k = 0;
      for (int dir : kDirs) {
        const Point l = static_cast<Point>(m + dir);
        if (board.color(l) != kEmpty) continue;
        for (int dir2 : kDirs) {
          const Point q = static_cast<Point>(l + dir2);
          const Color c = board.color(q);
          if (c != kBlack && c != kWhite) continue;
          const Point h = board.chain_head(q);
          if (std::find(own.begin(), own.begin() + ko, h) != own.begin() + ko) continue;
          add_unique<16>(heads, k, h);
        }
      }
      for (int i = 0; i < k; ++i) {
        const Point h = heads[i];
        const Color enemy = opposite(board.color(h));
        ++counts[h][3 + dist[enemy][m] - 1];
      }
    }
  }

  // Protected liberties: an enemy stone at liberty l captures nothing and ends with at most one liberty.
  // protected_for[e][l]: whether a stone of colour e at l would be such a stone.
  auto protected_for = [&](Color e, Point l) {
    std::array<Point, 8> libs;  // Distinct liberties of the new chain, other than l (we only need to know if >= 2).
    int k = 0;
    for (int dir : kDirs) {
      const Point q = static_cast<Point>(l + dir);
      const Color c = board.color(q);
      if (c == kEmpty) {
        add_unique<8>(libs, k, q);
      } else if (c == opposite(e)) {
        if (board.liberties(q) == 1) return false;  // It would capture.
      } else if (c == e) {
        const int lq = board.liberties(q);
        if (lq >= 3) return false;  // At least two liberties besides l.
        const Point h = board.chain_head(q);
        for (int j = 0; j < lib_seen[h]; ++j) {
          if (some_libs[h][j] != l) add_unique<8>(libs, k, some_libs[h][j]);
        }
      }
      if (k >= 2) return false;
    }
    return true;
  };
  std::array<std::array<int8_t, kNumPoints>, 3> prot;
  for (auto& a : prot) a.fill(-1);
  for (int y = 0; y < n; ++y) {
    for (int x = 0; x < n; ++x) {
      const Point p = make_point(x, y);
      if (board.color(p) != kEmpty) continue;
      std::array<Point, 4> heads;
      int k = 0;
      for (int dir : kDirs) {
        const Point q = static_cast<Point>(p + dir);
        const Color c = board.color(q);
        if (c == kBlack || c == kWhite) add_unique<4>(heads, k, board.chain_head(q));
      }
      for (int i = 0; i < k; ++i) {
        const Point h = heads[i];
        const Color enemy = opposite(board.color(h));
        int8_t& v = prot[enemy][p];
        if (v < 0) v = protected_for(enemy, p) ? 1 : 0;
        counts[h][6] += v;
      }
    }
  }

  // The fewest liberties of the enemy chains touching each chain.
  for (int y = 0; y < n; ++y) {
    for (int x = 0; x < n; ++x) {
      const Point p = make_point(x, y);
      const Color c = board.color(p);
      if (c != kBlack && c != kWhite) continue;
      const Point h = board.chain_head(p);
      for (int dir : kDirs) {
        const Point q = static_cast<Point>(p + dir);
        if (board.color(q) != opposite(c)) continue;
        const int16_t lq = static_cast<int16_t>(board.liberties(q));
        if (min_enemy[h] == 0 || lq < min_enemy[h]) min_enemy[h] = lq;
      }
    }
  }

  for (int y = 0, i = 0; y < n; ++y) {
    for (int x = 0; x < n; ++x, ++i) {
      const Point p = make_point(x, y);
      const Color c = board.color(p);
      if (c != kBlack && c != kWhite) continue;
      const Point h = board.chain_head(p);
      const int j = symmetry ? symmetry[i] : i;
      for (int k = 0; k < 7; ++k) out[k * area + j] = counts[h][k];
      out[7 * area + j] = min_enemy[h];
    }
  }
}

}  // namespace go
