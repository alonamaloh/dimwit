#!/usr/bin/env python
"""Checks the engine's ladder reader (through python/gonet/ladder.py) against the Python reader
of ladder_probe.py, code by code, on real self-play positions and on the probe's ladder shapes.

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
from ladder_probe import captured, escapes, place, point, variants  # noqa: E402
from nakade_probe import BLACK, EMPTY, N, WHITE, chain  # noqa: E402


def reference(board, me):
    """The same five codes from the Python reader. board[y][x]; me is the player to move."""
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
                if not escapes(board, (x, y), 40):
                    mark = 1 if c == me else 5
            elif c == me:
                if captured(board, (x, y)):
                    mark = 3
            else:
                for lib in libs:
                    after = place(board, me, lib)
                    if not chain(after, *lib)[1]:
                        continue  # Suicide.
                    if not escapes(after, (x, y), 40):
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
