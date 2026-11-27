// Raw network input. Must match python/gonet/model.py and python/gonet/arch.py.
#pragma once

#include <array>
#include <cstdint>

#include "go/board.h"
#include "go/ladder.h"

namespace nn {

// Self-play records hold the first four planes: stone (0 empty, 1 own, 2 opponent), liberties,
// chain size and superko. The network input adds the ladder codes of go/ladder.h, which stay zero
// for networks that do not read them.
inline constexpr int kDataPlanes = 4;
inline constexpr int kRawPlanes = 5;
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

// The four data planes into spatial: [kDataPlanes][n*n], row-major. global: [kNumGlobal].
// If symmetry is given, the value for canonical point i is written at symmetry[i].
inline void encode_data_planes(const go::Game& game, const go::PointMask& ko, const uint16_t* symmetry,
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

// Network input: spatial is [kRawPlanes][n*n]. The ladder plane is filled only if ladder is set.
inline void encode_raw(const go::Game& game, const go::PointMask& ko, const uint16_t* symmetry,
                       int16_t* spatial, float* global, bool ladder = false) {
  encode_data_planes(game, ko, symmetry, spatial, global);
  const int area = game.board().size() * game.board().size();
  int16_t* codes = spatial + kDataPlanes * area;
  if (ladder) {
    go::ladder_plane(game.board(), game.to_move(), codes, symmetry);
  } else {
    for (int i = 0; i < area; ++i) codes[i] = 0;
  }
}

inline void encode_raw(const go::Game& game, int16_t* spatial, float* global, bool ladder = false) {
  go::PointMask ko;
  game.superko_mask(ko);
  encode_raw(game, ko, nullptr, spatial, global, ladder);
}

// A self-play record's planes: [kDataPlanes][n*n].
inline void encode_data(const go::Game& game, int16_t* spatial, float* global) {
  go::PointMask ko;
  game.superko_mask(ko);
  encode_data_planes(game, ko, nullptr, spatial, global);
}

}  // namespace nn
