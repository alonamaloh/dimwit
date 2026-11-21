#!/usr/bin/env python
"""Validates self-play data against rules recomputed independently in Python."""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gonet.data import read_file  # noqa: E402


def neighbors(y, x, n):
    if y > 0:
        yield y - 1, x
    if y + 1 < n:
        yield y + 1, x
    if x > 0:
        yield y, x - 1
    if x + 1 < n:
        yield y, x + 1


def chain_stats(stone):
    """Exact liberties and chain size per point, by flood fill."""
    n = stone.shape[0]
    libs, sizes = np.zeros((n, n), int), np.zeros((n, n), int)
    seen = np.zeros((n, n), bool)
    for y in range(n):
        for x in range(n):
            if stone[y, x] == 0 or seen[y, x]:
                continue
            chain, liberties, stack = [], set(), [(y, x)]
            seen[y, x] = True
            while stack:
                cy, cx = stack.pop()
                chain.append((cy, cx))
                for q in neighbors(cy, cx, n):
                    if stone[q] == 0:
                        liberties.add(q)
                    elif stone[q] == stone[y, x] and not seen[q]:
                        seen[q] = True
                        stack.append(q)
            for p in chain:
                libs[p], sizes[p] = len(liberties), len(chain)
    return libs, sizes


def area_ownership(stone):
    """Tromp-Taylor owner per point: +1 stone 1, -1 stone 2, 0 neutral."""
    n = stone.shape[0]
    owner = np.zeros((n, n), int)
    owner[stone == 1], owner[stone == 2] = 1, -1
    seen = np.zeros((n, n), bool)
    for y in range(n):
        for x in range(n):
            if stone[y, x] != 0 or seen[y, x]:
                continue
            region, touching, stack = [], set(), [(y, x)]
            seen[y, x] = True
            while stack:
                p = stack.pop()
                region.append(p)
                for q in neighbors(*p, n):
                    if stone[q] != 0:
                        touching.add(int(stone[q]))
                    elif not seen[q]:
                        seen[q] = True
                        stack.append(q)
            if len(touching) == 1:
                value = 1 if 1 in touching else -1
                for p in region:
                    owner[p] = value
    return owner


def swapped(stone):
    out = stone.copy()
    out[stone == 1], out[stone == 2] = 2, 1
    return out


def check_position(r, n):
    stone, libs, size, ko = r["raw"]
    assert set(np.unique(stone)) <= {0, 1, 2}
    true_libs, true_size = chain_stats(stone)
    assert (libs == true_libs).all(), "liberties differ from flood fill"
    assert (size == true_size).all(), "chain sizes differ from flood fill"
    assert (libs[stone != 0] > 0).all(), "a chain on the board has no liberties"
    assert (ko[stone != 0] == 0).all(), "superko mask on an occupied point"
    visits = r["visits"]
    assert int(visits.sum()) == int(r["root_visits"]) - 1, "visits do not sum to root visits - 1"
    board_visits = visits[:-1].reshape(n, n)
    assert (board_visits[stone != 0] == 0).all(), "visits on an occupied point"
    assert (board_visits[ko != 0] == 0).all(), "visits on a superko-forbidden point"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dir")
    parser.add_argument("--opening-moves", type=int, default=5)
    args = parser.parse_args()

    files = sorted(Path(args.dir).glob("*.gosp"))
    if not files:
        sys.exit(f"no data files in {args.dir}")
    chunks, sizes = [], set()
    for path in files:
        n, data = read_file(path)
        sizes.add(n)
        chunks.append(data)
    assert len(sizes) == 1, "mixed board sizes"
    data = np.concatenate(chunks)

    games = defaultdict(list)
    for i, g in enumerate(data["game_id"]):
        games[int(g)].append(i)

    finished = capped = 0
    checked_final = 0
    for idx in games.values():
        rows = data[idx]
        order = np.argsort(rows["move_number"])
        rows = rows[order]
        numbers = rows["move_number"].astype(int)
        expected = np.arange(args.opening_moves, args.opening_moves + len(rows))
        assert (numbers == expected).all(), "move numbers are not contiguous after the opening"
        assert len(set(rows["capped"].tolist())) == 1, "capped flag differs within a game"

        # The final owner of each point is one fact, seen from alternating sides.
        signs = 1 - 2 * (numbers % 2)
        black_view = rows["ownership"].astype(int) * signs[:, None, None]
        assert (black_view == black_view[0]).all(), "ownership differs within a game"

        for a, b in zip(rows[:-1], rows[1:]):
            same = (swapped(a["raw"][0]) == b["raw"][0]).all()
            assert bool(b["prev_pass"]) == bool(same and b["prev_pass"]), "pass flag inconsistent"
            if b["prev_pass"]:
                assert same, "the board changed across a pass"

        if rows["capped"][0]:
            capped += 1
        else:
            finished += 1
            # The last search ended the game by passing after a pass.
            last = rows[-1]
            assert last["prev_pass"], "finished game whose last position does not follow a pass"
            assert (area_ownership(last["raw"][0]) == last["ownership"]).all(), \
                "final ownership is not the Tromp-Taylor area of the final board"
            checked_final += 1

    rng = np.random.default_rng(0)
    sample = rng.choice(len(data), size=min(3000, len(data)), replace=False)
    for i in sample:
        check_position(data[i], n)

    has_policy = data["has_policy"].astype(bool)
    assert (data["visits"][has_policy].sum(1) > 0).all()
    passes = data["visits"][:, -1].astype(float) / np.maximum(data["visits"].sum(1), 1)
    margin = data["ownership"].reshape(len(data), -1).sum(1).astype(float)
    error = data["search_score"] - margin
    print(f"{n}x{n}: {len(files)} file(s), {len(games)} games "
          f"({finished} finished by two passes, {capped} capped), {len(data)} positions, "
          f"{has_policy.mean():.1%} with policy targets")
    print(f"checked {len(sample)} positions by flood fill and {checked_final} final boards exactly")
    print(f"mean pass share of root visits: {passes.mean():.3f}; "
          f"RMS (search value - final margin): {np.sqrt((error ** 2).mean()):.1f} points")
    print("data check passed")


if __name__ == "__main__":
    main()
