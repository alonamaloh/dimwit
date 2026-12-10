// C interface to the capturing-race counts (src/go/race.h), so training computes the same planes as the
// engine (python/gonet/race.py loads it with ctypes).
#include <cstdint>

#include "go/board.h"
#include "go/race.h"

extern "C" {

// raw: [batch][planes][n*n] int16. Plane 0 holds stones: 0 empty, 1 the player to move, 2 the opponent.
// out: [batch][kRacePlanes][n*n]. Returns 0, or a negative number on bad input.
int dimwit_race_planes(const int16_t* raw, int batch, int planes, int n, int16_t* out) {
  if (n < 2 || n > go::kMaxSize || planes < 1 || batch < 0) return -1;
  const int area = n * n;
  for (int b = 0; b < batch; ++b) {
    const int16_t* stones = raw + static_cast<long>(b) * planes * area;
    go::Board board(n);
    // Placing the stones one by one never captures: every partial chain keeps a liberty.
    for (int y = 0, i = 0; y < n; ++y) {
      for (int x = 0; x < n; ++x, ++i) {
        if (stones[i] == 0) continue;
        const go::Color c = stones[i] == 1 ? go::kBlack : stones[i] == 2 ? go::kWhite : go::kBorder;
        const go::Point p = go::make_point(x, y);
        if (c == go::kBorder || !board.is_pseudo_legal(p, c)) return -2;
        if (board.play(p, c) != 0) return -3;
      }
    }
    go::race_planes(board, out + static_cast<long>(b) * go::kRacePlanes * area);
  }
  return 0;
}

int dimwit_race_plane_count() { return go::kRacePlanes; }

}  // extern "C"
