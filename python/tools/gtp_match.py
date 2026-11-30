#!/usr/bin/env python3
"""Plays two GTP engines against each other, one game at a time.

Only the engine to move is searching, so each gets the whole GPU on its turn.
Each random opening is played twice with colors swapped. The result is the mean
Tromp-Taylor margin per game for engine A, with its standard error over pairs.
"""
import argparse
import json
import math
import random
import shlex
import subprocess
import sys
import time
from pathlib import Path

COLUMNS = "ABCDEFGHJKLMNOPQRST"


class Engine:
    def __init__(self, command, stderr=subprocess.DEVNULL):
        self.process = subprocess.Popen(shlex.split(command), stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=stderr,
                                        text=True, bufsize=1)

    def ask(self, command, allow_error=False):
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()
        lines = []
        while True:
            line = self.process.stdout.readline()
            if line == "":
                raise RuntimeError(f"engine exited during: {command}")
            if line == "\n":
                break
            lines.append(line.rstrip("\n"))
        text = "\n".join(lines)
        if text.startswith("?"):
            if allow_error:
                return None
            raise RuntimeError(f"{command}: {text}")
        return text[1:].strip()

    def close(self):
        try:
            self.ask("quit")
            self.process.wait(timeout=20)
        except (RuntimeError, BrokenPipeError, subprocess.TimeoutExpired):
            self.process.kill()


def black_margin(score):
    if score == "0":
        return 0.0
    value = float(score[2:])
    return value if score[0] == "B" else -value


def make_opening(engine, size, moves, rng):
    """Random legal moves, checked by playing them on one engine."""
    engine.ask("clear_board")
    opening = []
    while len(opening) < moves:
        vertex = f"{COLUMNS[rng.randrange(size)]}{rng.randrange(size) + 1}"
        color = "B" if len(opening) % 2 == 0 else "W"
        if engine.ask(f"play {color} {vertex}", allow_error=True) is not None:
            opening.append(vertex)
    return opening


def play_game(black, white, opening, size, scorer=None):
    """Returns (Black's margin, plies, finished by passes or resignation, resigned)."""
    for engine in (black, white):
        engine.ask("clear_board")
        for i, vertex in enumerate(opening):
            engine.ask(f"play {'B' if i % 2 == 0 else 'W'} {vertex}")
    passes = 0
    ply = len(opening)
    limit = 3 * size * size
    while passes < 2 and ply < limit:
        color = "B" if ply % 2 == 0 else "W"
        mover, other = (black, white) if color == "B" else (white, black)
        move = mover.ask(f"genmove {color}")
        if move.lower() == "resign":
            # Counts as a win by the smallest margin, since no final board exists.
            return (-1.0 if color == "B" else 1.0), ply, True, True
        other.ask(f"play {color} {move}")
        passes = passes + 1 if move.lower() == "pass" else 0
        ply += 1
    if scorer is not None:
        return black_margin(scorer.ask("final_score")), ply, passes == 2, False
    score_black, score_white = black.ask("final_score"), white.ask("final_score")
    if score_black != score_white:
        raise RuntimeError(f"engines disagree on the score: {score_black} and {score_white}")
    return black_margin(score_black), ply, passes == 2, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", required=True, help="command line for engine A")
    parser.add_argument("--b", required=True, help="command line for engine B")
    parser.add_argument("--label", default="A vs B")
    parser.add_argument("--pairs", type=int, default=50)
    parser.add_argument("--size", type=int, default=9)
    parser.add_argument("--opening-moves", type=int, default=5)
    parser.add_argument("--komi", type=float, required=True)
    parser.add_argument("--score-with-a", action="store_true",
                        help="use only engine A's final_score, for opponents that judge dead stones")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    a, b = Engine(args.a), Engine(args.b)
    started = time.time()
    pair_rates = []  # A's win rate in each pair, with draws as half a win.
    pair_means, wins, losses, draws, plies, capped, resigned = [], 0, 0, 0, 0, 0, 0
    black_wins_a = white_wins_a = 0
    try:
        for engine in (a, b):
            engine.ask(f"boardsize {args.size}")
            engine.ask(f"komi {args.komi:g}")
        for pair in range(args.pairs):
            opening = make_opening(a, args.size, args.opening_moves, rng)
            margins = []
            for a_is_black in (True, False):
                black, white = (a, b) if a_is_black else (b, a)
                margin, ply, finished, resign = play_game(black, white, opening, args.size,
                                                          a if args.score_with_a else None)
                margin = margin if a_is_black else -margin
                resigned += resign
                black_wins_a += a_is_black and margin > 0
                white_wins_a += (not a_is_black) and margin > 0
                margins.append(margin)
                wins += margin > 0
                losses += margin < 0
                draws += margin == 0
                plies += ply
                capped += not finished
            pair_means.append(sum(margins) / 2)
            pair_rates.append(sum((m > 0) + 0.5 * (m == 0) for m in margins) / 2)
            if (pair + 1) % 10 == 0 or pair + 1 == args.pairs:
                count = len(pair_means)
                mean = sum(pair_means) / count
                se = math.sqrt(sum((x - mean) ** 2 for x in pair_means) / max(count - 1, 1) / count)
                print(f"{args.label}: {count} pairs, {mean:+.2f} +/- {se:.2f} points per game, "
                      f"W-L-D {wins}-{losses}-{draws}, {(time.time() - started) / 60:.1f} min",
                      flush=True)
    finally:
        a.close()
        b.close()

    count = len(pair_means)
    mean = sum(pair_means) / count
    se = math.sqrt(sum((x - mean) ** 2 for x in pair_means) / max(count - 1, 1) / count)
    result = {"label": args.label, "pairs": count, "mean_margin_a": mean, "standard_error": se,
              "wins_a": wins, "wins_b": losses, "draws": draws, "mean_plies": plies / (2 * count),
              "capped": capped, "resigned": resigned, "wins_a_as_black": black_wins_a,
              "wins_a_as_white": white_wins_a, "pair_margins": pair_means, "pair_win_rates": pair_rates,
              "minutes": (time.time() - started) / 60}
    if args.json:
        with open(args.json, "a") as f:
            f.write(json.dumps(result) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
