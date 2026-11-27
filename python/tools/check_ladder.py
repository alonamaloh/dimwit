#!/usr/bin/env python
"""Checks the engine's ladder reader (through python/gonet/ladder.py) against an independent
Python transcription with the same rules, order and node budget, code by code, on real self-play
positions and on ladder_probe.py's ladder shapes.

  python python/tools/check_ladder.py --run runs/main --generations 480 481 --limit 3000
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "tools"))

import train as T  # noqa: E402
from gonet.ladder import ladder_codes  # noqa: E402
from ladder_probe import place, variants  # noqa: E402
from nakade_probe import BLACK, EMPTY, N, WHITE, chain, neighbors  # noqa: E402


BUDGET = 400  # Searched positions per question, as in src/go/ladder.cpp.
DEPTH = 80


def order(points):
    """The engine's order: by row, then column."""
    return sorted(points, key=lambda q: (q[1], q[0]))


def legal(board, color, p):
    """Empty and not suicide (superko ignored), like Board::is_pseudo_legal."""
    return board[p[1]][p[0]] == EMPTY and bool(chain(place(board, color, p), *p)[1])


class Search:
    """A Python transcription of the engine's ladder search, node budget included."""

    def __init__(self):
        self.nodes, self.out = 0, False

    def spend(self):
        self.nodes += 1
        if self.nodes > BUDGET:
            self.out = True
        return not self.out

    def captures(self, board, target, depth):
        if not self.spend() or depth == 0:
            self.out = True
            return False
        _, libs = chain(board, *target)
        if len(libs) == 1:
            return True
        if len(libs) > 2:
            return False
        attacker = 3 - board[target[1]][target[0]]
        for lib in order(libs):
            if not legal(board, attacker, lib):
                continue
            escaped = self.escapes(place(board, attacker, lib), target, depth - 1)
            if self.out:
                return False
            if not escaped:
                return True
        return False

    def escapes(self, board, target, depth):
        if not self.spend():
            return True
        stones, libs = chain(board, *target)
        if len(libs) >= 2:
            return True
        defender = board[target[1]][target[0]]
        options = set(libs)
        for sx, sy in stones:
            for q in neighbors(sx, sy):
                if board[q[1]][q[0]] == 3 - defender:
                    _, attacker_libs = chain(board, *q)
                    if len(attacker_libs) == 1:
                        options |= attacker_libs
        for move in order(options):
            if not legal(board, defender, move):
                continue
            after = place(board, defender, move)
            count = len(chain(after, *target)[1])
            if count >= 3:
                return True
            if count == 2:
                captured = self.captures(after, target, depth)
                if self.out or not captured:
                    return True
        return False


def reference(board, me):
    """The five codes from the Python transcription. board[y][x]; me is the player to move."""
    code = np.zeros((N, N), np.int16)
    seen = set()
    for y in range(N):
        for x in range(N):
            c = board[y][x]
            if c == EMPTY or (x, y) in seen:
                continue
            stones, libs = chain(board, x, y)
            seen |= stones
            if len(libs) > 2:
                continue
            mark = 0
            if len(libs) == 1:
                search = Search()
                if not search.escapes(board, (x, y), DEPTH) and not search.out:
                    mark = 1 if c == me else 5
            elif c == me:
                search = Search()
                if search.captures(board, (x, y), DEPTH) and not search.out:
                    mark = 3
            else:
                for lib in order(libs):
                    if not legal(board, me, lib):
                        continue
                    search = Search()
                    if not search.escapes(place(board, me, lib), (x, y), DEPTH) and not search.out:
                        mark = 2
                        code[lib[1], lib[0]] = 4
            for sx, sy in stones if mark else ():
                code[sy, sx] = mark
    return code


def board_of(stones):
    """Plane 0 of a raw position (1 to move, 2 opponent) as a board with Black to move."""
    return [[BLACK if s == 1 else WHITE if s == 2 else EMPTY for s in row] for row in stones]


def raw_of(board, me):
    stones = np.array([[0 if c == EMPTY else 1 if c == me else 2 for c in row] for row in board], np.int16)
    return stones[None, None]


def show(code):
    return "\n".join(" ".join(".12345"[v] for v in row) for row in code)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "main")
    parser.add_argument("--generations", type=int, nargs="+", default=[480])
    parser.add_argument("--limit", type=int, default=3000)
    args = parser.parse_args()

    raws = []
    for g in args.generations:
        rows, _ = T.load_generation(args.run / "data" / f"gen_{g:05d}", g, np.random.default_rng(g))
        raws.append(np.array(rows["raw"]))
    raw = np.concatenate(raws)[: args.limit]
    started = time.time()
    fast = ladder_codes(raw)
    seconds = time.time() - started
    print(f"{len(raw)} positions, engine reader {1e6 * seconds / len(raw):.1f} us per position")
    counts = np.bincount(fast.ravel(), minlength=6)
    print("points per code 0-5:", counts.tolist())

    mismatches = 0
    for i in range(len(raw)):
        slow = reference(board_of(raw[i, 0]), BLACK)
        if not np.array_equal(slow, fast[i]):
            mismatches += 1
            if mismatches <= 3:
                print(f"position {i} differs\nstones:\n{show(raw[i, 0])}\nengine:\n{show(fast[i])}\n"
                      f"python:\n{show(slow)}")
    print(f"mismatches: {mismatches} of {len(raw)}")

    target, path, chase, run, cases = variants(3)
    for name, white_to_move, black_to_move in cases[:3]:
        for who, board in (("White", white_to_move), ("Black", black_to_move)):
            me = WHITE if who == "White" else BLACK
            got = ladder_codes(raw_of(board, me))[0]
            same = np.array_equal(got, reference(board, me))
            print(f"probe '{name}', {who} to move: {'matches' if same else 'DIFFERS'}\n{show(got)}")
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
