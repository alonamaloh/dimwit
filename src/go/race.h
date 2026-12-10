// Capturing-race counts for the network's input (the user's idea, 2026-12-10): per chain, liberties and
// second-order liberties split by how far they are from the enemy, the liberties the enemy cannot fill
// directly, and the liberties of the weakest adjacent enemy chain. Each count is written on every stone of
// its chain; empty points get zeros. python/gonet/race.py loads the same code through src/tools/race_lib.cpp.
#pragma once

#include <cstdint>

#include "go/board.h"

namespace go {

// Planes, each [n*n]:
//   0-2  liberties whose distance to the nearest enemy stone is 1, 2, or 3 or more, the distance being the
//        length of the shortest path through empty points (1: next to an enemy stone);
//   3-5  second-order liberties (empty points next to a liberty, not liberties themselves), same classes;
//   6    protected liberties: an enemy stone there would capture nothing and have at most one liberty;
//   7    the fewest liberties among the enemy chains touching the chain (0 when none touches it).
// "Enemy" is the colour opposite to the chain's. The counts do not depend on the player to move.
inline constexpr int kRacePlanes = 8;

// out: [kRacePlanes][n*n] row-major. If symmetry is given, the value for canonical point i is written at
// symmetry[i] (as nn::Symmetries maps).
void race_planes(const Board& board, int16_t* out, const uint16_t* symmetry = nullptr);

}  // namespace go
