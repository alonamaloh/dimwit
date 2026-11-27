// Ladder reading for the network's ladder input plane.
//
// A ladder search only lets the attacker play atari on a chain's liberties and the defender
// either extend from its last liberty or capture an adjacent attacker chain that is in atari.
// The defender escapes on reaching three liberties. Superko is ignored. A search that runs out
// of its node budget counts as unknown and marks nothing.
#pragma once

#include <cstdint>

#include "go/board.h"

namespace go {

// One code per point, from the point of view of the player to move ("me").
enum LadderCode : int16_t {
  kLadderNone = 0,
  kLadderMineDead = 1,         // My stone; its chain is in atari and cannot escape, though I move first.
  kLadderTheirsCapturable = 2, // Their stone; its two-liberty chain dies to a ladder I start now.
  kLadderMineThreatened = 3,   // My stone; its two-liberty chain would die to a ladder they started.
  kLadderWorkingMove = 4,      // Empty point; playing it starts a ladder that captures their chain.
  kLadderTheirsDead = 5,       // Their stone; its chain is in atari and could not escape moving first.
};
inline constexpr int kLadderCodes = 5;  // Codes 1..5.

// Writes the code of every point of an n x n board, row-major. If symmetry is given, the code of
// canonical point i is written at symmetry[i].
void ladder_plane(const Board& board, Color me, int16_t* out, const uint16_t* symmetry = nullptr);

// The individual searches, exposed for tests. If the node budget runs out, *unknown is set and
// the result means nothing.
// Attacker to move against the chain at target (at most two liberties): true if it is captured.
bool ladder_captures(const Board& board, Point target, bool* unknown = nullptr);
// Defender to move with the chain at target in atari: true if it escapes.
bool ladder_escapes(const Board& board, Point target, bool* unknown = nullptr);

}  // namespace go
