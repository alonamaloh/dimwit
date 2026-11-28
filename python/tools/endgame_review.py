#!/usr/bin/env python
"""Why do self-play games end with capturable chains or neutral points left on the board?

A game ends after two passes. For both passes, this looks at the position the passing player saw:
whether an opponent chain was in atari with a legal capturing move, and whether a neutral point
could be filled. For each such pass it reports the search's visits on pass and on the best capture
or fill, the kind of search (full or cheap), and the search's score.

A capture left on the board is not necessarily a mistake by the second passer. In the games looked
at (2026-11-27), both sides usually had dead stones in each other's areas: Tromp-Taylor counts all
of them as alive once both pass, so the first capture invites the opponent to capture back, and
ending the game can be worth more than starting. src/tools/explain_search.cpp replays such
positions through the self-play search to see the values involved.

  python python/tools/endgame_review.py --run runs/main --generations 590 591 592
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from gonet.data import read_file  # noqa: E402

N = 9
PASS = N * N


def neighbors(p):
    x, y = p % N, p // N
    if x > 0:
        yield p - 1
    if x < N - 1:
        yield p + 1
    if y > 0:
        yield p - N
    if y < N - 1:
        yield p + N


def regions(stones):
    """Empty regions with the colors they touch: [(points, {colors})]."""
    seen, out = set(), []
    for p in range(N * N):
        if stones[p] or p in seen:
            continue
        todo, points, touch = [p], [], set()
        seen.add(p)
        while todo:
            q = todo.pop()
            points.append(q)
            for r in neighbors(q):
                if stones[r]:
                    touch.add(stones[r])
                elif r not in seen:
                    seen.add(r)
                    todo.append(r)
        out.append((points, touch))
    return out


def chain(stones, p):
    color, todo, members, libs = stones[p], [p], {p}, set()
    while todo:
        q = todo.pop()
        for r in neighbors(q):
            if stones[r] == 0:
                libs.add(r)
            elif stones[r] == color and r not in members:
                members.add(r)
                todo.append(r)
    return members, libs


def legal_not_suicide(stones, p, color):
    """Empty and not suicide (superko is not checked)."""
    if stones[p]:
        return False
    trial = stones.copy()
    trial[p] = color
    for r in neighbors(p):
        if trial[r] == 3 - color and not chain(trial, r)[1]:
            return True  # Captures.
    return bool(chain(trial, p)[1])


def review_position(record):
    """Capture and fill options for the player to move (stone code 1) in this record."""
    stones = record["raw"][0].reshape(-1).astype(np.int8)
    visits = record["visits"].astype(np.int64)
    captures, seen = [], set()
    for p in range(N * N):
        if stones[p] == 2 and p not in seen:
            members, libs = chain(stones, p)
            seen |= members
            if len(libs) == 1:
                lib = next(iter(libs))
                if legal_not_suicide(stones, lib, 1):
                    captures.append((len(members), lib))
    fills = []
    for points, touch in regions(stones):
        if touch == {1, 2}:
            fills += [q for q in points if any(stones[r] == 1 for r in neighbors(q)) and legal_not_suicide(stones, q, 1)]
    return stones, visits, captures, fills


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "main")
    parser.add_argument("--generations", type=int, nargs="+", required=True)
    parser.add_argument("--examples", type=int, default=4)
    args = parser.parse_args()

    totals = Counter()
    cap_cases, fill_cases = [], []
    for g in args.generations:
        data = np.concatenate([read_file(f)[1] for f in sorted((args.run / "data" / f"gen_{g:05d}").glob("*.gosp"))])
        data = data[data["capped"] == 0]
        order = np.lexsort((data["move_number"], data["game_id"]))
        data = data[order]
        ends = np.r_[np.flatnonzero(data["game_id"][1:] != data["game_id"][:-1]), len(data) - 1]
        for end in ends:
            totals["games"] += 1
            final = data[end]
            stones = final["raw"][0].reshape(-1)
            atari = sum(len(chain(stones, p)[1]) == 1 for p in range(N * N) if stones[p])
            neutral = sum(len(pts) for pts, touch in regions(stones) if touch == {1, 2})
            totals["games_with_atari_stones"] += atari > 0
            totals["games_with_neutral"] += neutral > 0
            # The two passes: the last position (second pass) and the one before (first pass).
            for which, index in (("second pass", end), ("first pass", end - 1)):
                if index < 0 or data["game_id"][index] != final["game_id"]:
                    continue
                record = data[index]
                stones_i, visits, captures, fills = review_position(record)
                if visits.argmax() != PASS:
                    continue  # Not actually a pass (should not happen for these two positions).
                kind = "full" if record["has_policy"] else "cheap"
                if captures:
                    size, lib = max(captures)
                    cap_cases.append({"which": which, "kind": kind, "size": size, "pass": int(visits[PASS]),
                                      "capture": int(visits[lib]), "total": int(record["root_visits"]),
                                      "score": float(record["search_score"]), "prev_pass": int(record["prev_pass"]),
                                      "record": record, "lib": lib})
                if fills:
                    best = max(fills, key=lambda q: visits[q])
                    fill_cases.append({"which": which, "kind": kind, "pass": int(visits[PASS]),
                                       "fill": int(visits[best]), "total": int(record["root_visits"]),
                                       "options": len(fills)})

    games = totals["games"]
    print(f"{games} games: {totals['games_with_atari_stones']} end with a chain in atari, "
          f"{totals['games_with_neutral']} with neutral points")
    for name, cases, key in (("CAPTURE available but passed", cap_cases, "capture"),
                             ("NEUTRAL POINT fillable but passed", fill_cases, "fill")):
        print(f"\n{name}: {len(cases)} passes")
        if not cases:
            continue
        by = Counter((c["which"], c["kind"]) for c in cases)
        print("  by pass and search kind:", dict(by))
        for kind in ("full", "cheap"):
            part = [c for c in cases if c["kind"] == kind]
            if not part:
                continue
            option = np.array([c[key] for c in part])
            pas = np.array([c["pass"] for c in part])
            total = np.array([c["total"] for c in part])
            print(f"  {kind}: visits on the {key} median {np.median(option):.0f} (zero in {np.mean(option == 0):.0%}), "
                  f"on pass median {np.median(pas):.0f}, root visits median {np.median(total):.0f}")
    for c in cap_cases[: args.examples]:
        stones = c["record"]["raw"][0]
        print(f"\nexample: {c['which']}, {c['kind']} search, capture of {c['size']} at "
              f"{'ABCDEFGHJ'[c['lib'] % N]}{N - c['lib'] // N}: visits capture {c['capture']}, pass {c['pass']} "
              f"of {c['total']}, search score {c['score']:+.1f}, opponent passed before: {c['prev_pass']}")
        for y in range(N):
            print("   " + " ".join(".XO"[v] if y * N + x != c["lib"] else "*" for x, v in enumerate(stones[y])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
