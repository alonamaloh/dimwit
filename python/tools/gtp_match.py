#!/usr/bin/env python3
"""Plays two GTP engines against each other, one game at a time.

Only the engine to move is searching, so each gets the whole GPU on its turn.
Each random opening is played twice with colors swapped. The result is the mean
Tromp-Taylor margin per game for engine A, with its standard error over pairs, and A's
win rate as Elo, with its standard error over pairs.

With --main-time S each side has S seconds for the whole game (sudden death): the engines
get time_settings and, before each genmove, time_left from this controller's own clock,
and a side whose genmove takes it more than --time-grace seconds past zero loses on time. A
lenient grace measures the networks rather than time management at tight controls (the user,
2026-12-11): past zero an engine is told it has 0 seconds and plays at its fastest. Overtime
used is reported.

With --human-scoring (engines started with --human-scoring 1), games end as on the play pages:
the engines pass when people would, and after two passes the game is scored with the stones the
network judges dead removed. If the two engines' scores differ, that is a dispute, handled as
the page handles one: the two passes are taken back and play goes on under Tromp-Taylor rules.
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


def play_game(black, white, opening, size, scorer=None, main_time=0, outcome=None, grace=0.0, human_scoring=False):
    """Returns (Black's margin, plies, finished by passes or resignation, resigned). With main_time, each side's
    clock starts at main_time seconds; outcome (a dict) gets "time_loss" (the color that lost on time, or None) and
    "disagreements" (1 when the engines' final scores differ; Black's engine's score is used)."""
    outcome = {} if outcome is None else outcome
    outcome.update(time_loss=None, disagreements=0, overtime={"B": 0.0, "W": 0.0}, disputes=0)
    strict = False
    left = {"B": float(main_time), "W": float(main_time)}
    for engine in (black, white):
        if human_scoring:
            engine.ask("dimwit-human_scoring on")
        engine.ask("clear_board")
        if main_time > 0:
            engine.ask(f"time_settings {main_time:g} 0 0")
        for i, vertex in enumerate(opening):
            engine.ask(f"play {'B' if i % 2 == 0 else 'W'} {vertex}")
    passes = 0
    ply = len(opening)
    limit = 3 * size * size
    while ply < limit:
        if passes >= 2:
            if not human_scoring or strict or scorer is not None:
                break
            score_black, score_white = black.ask("final_score"), white.ask("final_score")
            if score_black == score_white:
                break
            # A dispute: take the two passes back and play on under Tromp-Taylor rules.
            outcome["disputes"] += 1
            strict = True
            for engine in (black, white):
                engine.ask("dimwit-human_scoring off")
                engine.ask("undo")
                engine.ask("undo")
            ply -= 2
            passes = 0
        color = "B" if ply % 2 == 0 else "W"
        mover, other = (black, white) if color == "B" else (white, black)
        if main_time > 0:
            mover.ask(f"time_left {color} {max(0, int(left[color]))} 0")
        t0 = time.time()
        move = mover.ask(f"genmove {color}")
        if main_time > 0:
            left[color] -= time.time() - t0
            outcome["overtime"][color] = max(0.0, -left[color])
            if left[color] < -grace:
                # Loses on time: a win by the smallest margin for the other side, as a resignation.
                outcome["time_loss"] = color
                return (-1.0 if color == "B" else 1.0), ply, True, False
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
        if main_time <= 0:
            raise RuntimeError(f"engines disagree on the score: {score_black} and {score_white}")
        print(f"engines disagree on the score: {score_black} and {score_white}; using Black's", flush=True)
        outcome["disagreements"] = 1
    return black_margin(score_black), ply, passes == 2, False


def elo(rates):
    """Elo of A's mean score over pairs (draws half), and its standard error over pairs (delta method)."""
    n = len(rates)
    p = sum(rates) / n
    se = math.sqrt(sum((x - p) ** 2 for x in rates) / max(n - 1, 1) / n)
    q = min(max(p, 0.5 / (2 * n)), 1 - 0.5 / (2 * n))  # Finite at 0% or 100%.
    return 400 * math.log10(q / (1 - q)), 400 / math.log(10) / (q * (1 - q)) * se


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
    parser.add_argument("--main-time", type=float, default=0,
                        help="seconds per side for the whole game (sudden death); 0: no clock")
    parser.add_argument("--time-grace", type=float, default=0,
                        help="with --main-time: seconds past zero a side may use before it loses on time")
    parser.add_argument("--human-scoring", action="store_true",
                        help="the play pages' game end (start the engines with --human-scoring 1); disputes as there")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    a, b = Engine(args.a), Engine(args.b)
    started = time.time()
    pair_rates = []  # A's win rate in each pair, with draws as half a win.
    pair_means, wins, losses, draws, plies, capped, resigned = [], 0, 0, 0, 0, 0, 0
    black_wins_a = white_wins_a = 0
    time_losses_a = time_losses_b = disagreements = disputes = 0
    overtime_a, overtime_b = [], []  # Seconds past zero, per game.
    try:
        for engine in (a, b):
            engine.ask(f"boardsize {args.size}")
            engine.ask(f"komi {args.komi:g}")
        for pair in range(args.pairs):
            opening = make_opening(a, args.size, args.opening_moves, rng)
            margins = []
            for a_is_black in (True, False):
                black, white = (a, b) if a_is_black else (b, a)
                outcome = {}
                margin, ply, finished, resign = play_game(black, white, opening, args.size,
                                                          a if args.score_with_a else None, args.main_time, outcome,
                                                          args.time_grace, args.human_scoring)
                disputes += outcome["disputes"]
                a_color = "B" if a_is_black else "W"
                overtime_a.append(outcome["overtime"][a_color])
                overtime_b.append(outcome["overtime"]["W" if a_is_black else "B"])
                if outcome["time_loss"]:
                    a_lost = (outcome["time_loss"] == "B") == a_is_black
                    time_losses_a += a_lost
                    time_losses_b += not a_lost
                disagreements += outcome["disagreements"]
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
                e, e_se = elo(pair_rates)
                print(f"{args.label}: {count} pairs, {mean:+.2f} +/- {se:.2f} points per game, "
                      f"W-L-D {wins}-{losses}-{draws}, Elo {e:+.0f} +/- {e_se:.0f}, "
                      f"lost on time A {time_losses_a} B {time_losses_b}, games in overtime A "
                      f"{sum(x > 0 for x in overtime_a)} B {sum(x > 0 for x in overtime_b)}, "
                      f"{(time.time() - started) / 60:.1f} min",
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
              "elo_a": elo(pair_rates)[0], "elo_se": elo(pair_rates)[1], "main_time": args.main_time,
              "time_losses_a": time_losses_a, "time_losses_b": time_losses_b,
              "time_grace": args.time_grace, "overtime_a": overtime_a, "overtime_b": overtime_b, "score_disagreements": disagreements, "disputes": disputes, "human_scoring": args.human_scoring,
              "minutes": (time.time() - started) / 60}
    if args.json:
        with open(args.json, "a") as f:
            f.write(json.dumps(result) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
