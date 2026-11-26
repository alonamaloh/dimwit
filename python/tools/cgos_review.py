#!/usr/bin/env python3
"""Reviews a bot's CGOS games: where its own evaluation turned in the games it lost or drew.

Reads the SGF files CGOS publishes, with the bot's analysis on its own moves (the "CC" property
written by cgos-genmove_analyze: win rate, score, visits, principal variation). For each game it
reports the bot's color, the opponent, the result from the bot's side, its win rate after the
opening, the largest drop in its win rate between two of its own moves (and the opponent move in
between), and the large captures it suffered. Standard library only.

  python3 python/tools/cgos_review.py runs/cgos/dimwit-375 dimwit-375 [--json out.json]
"""
import argparse
import json
import re
from pathlib import Path

N = 9
COLUMNS = "ABCDEFGHJ"
NODE = re.compile(r";([BW])\[([a-z]{0,2})\]((?:[A-Z]+\[(?:[^\]\\]|\\.)*\])*)")
PROP = re.compile(r"([A-Z]+)\[((?:[^\]\\]|\\.)*)\]")


def vertex(c):
    if not c:
        return "pass"
    return f"{COLUMNS[ord(c[0]) - 97]}{N - (ord(c[1]) - 97)}"


def neighbors(x, y):
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        if 0 <= x + dx < N and 0 <= y + dy < N:
            yield x + dx, y + dy


def chain(board, x, y):
    color, stones, libs, todo = board[y][x], {(x, y)}, set(), [(x, y)]
    while todo:
        for q in neighbors(*todo.pop()):
            c = board[q[1]][q[0]]
            if c == ".":
                libs.add(q)
            elif c == color and q not in stones:
                stones.add(q)
                todo.append(q)
    return stones, libs


def play(board, color, c):
    """Plays a move; returns the sizes of the opponent chains it captured."""
    if not c:
        return []
    x, y = ord(c[0]) - 97, ord(c[1]) - 97
    board[y][x] = color
    other = "W" if color == "B" else "B"
    captured = []
    for q in neighbors(x, y):
        if board[q[1]][q[0]] == other:
            stones, libs = chain(board, *q)
            if not libs:
                captured.append(len(stones))
                for sx, sy in stones:
                    board[sy][sx] = "."
    return captured


def parse(path, bot):
    text = path.read_text(errors="replace")
    start = text.find(";")
    head = dict(PROP.findall(text[start:text.find(";", start + 1)]))
    me = "B" if head.get("PB", "").startswith(bot) else "W" if head.get("PW", "").startswith(bot) else None
    if me is None:
        return None
    result = head.get("RE", "").strip()
    moves = []
    for color, coord, props in NODE.findall(text):
        info = None
        for key, value in PROP.findall(props):
            if key == "CC":
                try:
                    info = json.loads(value.replace("\\]", "]"))
                except json.JSONDecodeError:
                    info = None
        moves.append((color, coord, info))
    if result.startswith("Draw") or result.startswith("0"):
        outcome, margin = "draw", 0.0
    else:
        winner, how = result[0], result[2:]
        margin = float("inf") if how.lower().startswith("resign") else float(how) if how else float("nan")
        outcome = "win" if winner == me else "loss"
        if outcome == "loss":
            margin = -margin
    return {"file": path.name, "me": me, "opponent": head["PW"] if me == "B" else head["PB"],
            "opponent_rating": head.get("WR" if me == "B" else "BR", ""), "result": result,
            "outcome": outcome, "margin": margin, "moves": moves}


def review(game):
    board = [["."] * N for _ in range(N)]
    me = game["me"]
    curve = []  # (move number, our win rate, our score) after each of our moves' searches
    big_losses = []  # (move number, stones) for captures of our chains of 3+ stones
    for number, (color, coord, info) in enumerate(game["moves"], start=1):
        if color == me and info and "winrate" in info:
            curve.append((number, info["winrate"], info.get("score")))
        captured = play(board, color, coord)
        if color != me:
            big_losses += [(number, size) for size in captured if size >= 3]
    worst = None
    for (n0, w0, _), (n1, w1, _) in zip(curve, curve[1:]):
        drop = w0 - w1
        if worst is None or drop > worst[0]:
            between = game["moves"][n1 - 2]  # the opponent move just before our move n1
            worst = (drop, n0, n1, w0, w1, vertex(between[1]))
    after_opening = next((w for n, w, _ in curve if n >= 12), None)
    first_below = next((n for n, w, _ in curve if w < 0.25), None)
    return {"curve": curve, "worst_drop": worst, "after_opening": after_opening,
            "first_below_25": first_below, "big_losses": big_losses, "length": len(game["moves"])}


def phase(number):
    return "opening (1-15)" if number <= 15 else "middle (16-45)" if number <= 45 else "endgame (46+)"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("bot")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    games = [g for g in (parse(p, args.bot) for p in sorted(args.folder.glob("*.sgf"))) if g]
    rows = []
    for g in games:
        r = review(g)
        rows.append({k: v for k, v in g.items() if k != "moves"} | r)
    by = {o: [r for r in rows if r["outcome"] == o] for o in ("win", "draw", "loss")}
    print(f"{len(rows)} games: {len(by['win'])} wins, {len(by['draw'])} draws, {len(by['loss'])} losses")
    for o in ("loss", "draw"):
        part = by[o]
        if not part:
            continue
        print(f"\n{o.upper()}S ({len(part)})")
        opening = [r["after_opening"] for r in part if r["after_opening"] is not None]
        print(f"  our win rate after about move 12: median {sorted(opening)[len(opening) // 2]:.2f}, "
              f"below 0.35 in {sum(w < 0.35 for w in opening)} of {len(opening)}")
        phases = {}
        for r in part:
            if r["worst_drop"]:
                phases.setdefault(phase(r["worst_drop"][2]), []).append(r["worst_drop"][0])
        for name in ("opening (1-15)", "middle (16-45)", "endgame (46+)"):
            drops = phases.get(name, [])
            if drops:
                print(f"  largest win-rate drop in the {name}: {len(drops)} games, "
                      f"median drop {sorted(drops)[len(drops) // 2]:.2f}")
        lost_groups = [r for r in part if any(s >= 5 for _, s in r["big_losses"])]
        print(f"  games where we lost a chain of 5+ stones to capture: {len(lost_groups)}")
        if o == "loss":
            margins = sorted(-r["margin"] for r in part if r["margin"] == r["margin"] and abs(r["margin"]) != float("inf"))
            print(f"  counted losses: {len(margins)}, margins {margins}")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
