// Raw network input. Must match python/gonet/model.py.
#pragma once

#include <array>
#include <cstdint>

#include "go/board.h"

namespace nn {

inline constexpr int kRawPlanes = 4;  // stone (0/1 own/2 opponent), liberties, chain size, superko
inline constexpr int kNumGlobal = 1;  // previous move was a pass
inline constexpr int kNumSymmetries = 8;

// The eight board symmetries, as maps from canonical index to transformed index.
class Symmetries {
 public:
  explicit Symmetries(int n) {
    for (int s = 0; s < kNumSymmetries; ++s) {
      for (int y = 0; y < n; ++y) {
        for (int x = 0; x < n; ++x) {
          int tx = (s & 4) ? y : x;
          int ty = (s & 4) ? x : y;
          if (s & 1) tx = n - 1 - tx;
          if (s & 2) ty = n - 1 - ty;
          maps_[s][y * n + x] = static_cast<uint16_t>(ty * n + tx);
        }
      }
    }
  }
  const uint16_t* get(int s) const { return maps_[s].data(); }

 private:
  std::array<std::array<uint16_t, go::kMaxSize * go::kMaxSize>, kNumSymmetries> maps_{};
};

// spatial: [kRawPlanes][n*n], row-major. global: [kNumGlobal].
// If symmetry is given, the value for canonical point i is written at symmetry[i].
inline void encode_raw(const go::Game& game, const go::PointMask& ko, const uint16_t* symmetry,
                       int16_t* spatial, float* global) {
  const go::Board& b = game.board();
  const int n = b.size(), area = n * n;
  const go::Color me = game.to_move();
  for (int y = 0, i = 0; y < n; ++y) {
    for (int x = 0; x < n; ++x, ++i) {
      const go::Point p = go::make_point(x, y);
      const go::Color c = b.color(p);
      const bool stone = c != go::kEmpty;
      const int j = symmetry ? symmetry[i] : i;
      spatial[j] = static_cast<int16_t>(!stone ? 0 : c == me ? 1 : 2);
      spatial[area + j] = static_cast<int16_t>(stone ? b.liberties(p) : 0);
      spatial[2 * area + j] = static_cast<int16_t>(stone ? b.chain_size(p) : 0);
      spatial[3 * area + j] = ko[p];
    }
  }
  global[0] = game.previous_was_pass() ? 1.0f : 0.0f;
}

inline void encode_raw(const go::Game& game, int16_t* spatial, float* global) {
  go::PointMask ko;
  game.superko_mask(ko);
  encode_raw(game, ko, nullptr, spatial, global);
}

}  // namespace nn
