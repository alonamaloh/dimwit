#!/usr/bin/env python3
"""Round-robin between clock-management strategies, played on real clocks.

Each round plays every pairing on its own random opening, once with each color.
One game runs at a time, and only the engine to move is searching, so each gets the
whole GPU on its turn. Clocks are sudden death, and the time to process the opponent's
move is charged to the player who receives it. Unlike CGOS, the clock is reported to
the millisecond, because on a clock this short whole seconds would look like lag.

Standings and effects come from the mean margin of each color-swapped pair. Every
error shown is one standard error. Touch OUT/STOP to end cleanly after the current
game. Running the same command again resumes from OUT/games.jsonl.
"""
import argparse
import itertools
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gtp_match import Engine, black_margin, make_opening  # noqa: E402


class Arm(NamedTuple):
    label: str
    moves_to_plan: int
    extension: float


def make_arms(extension):
    return [Arm("1/12", 12, 1), Arm("1/12+ext", 12, extension),
            Arm("1/18", 18, 1), Arm("1/18+ext", 18, extension)]


PAIRINGS = list(itertools.combinations(range(4), 2))
# Weights on the four arms, in make_arms order.
EFFECTS = {
    "1/12 over 1/18": (0.5, 0.5, -0.5, -0.5),
    "extension over none": (-0.5, 0.5, -0.5, 0.5),
    "extra extension gain at 1/12 vs 1/18": (-1, 1, 1, -1),
}


class Display:
    """A GoGui window following the current game. Closing it never stops the tournament."""

    def __init__(self, command, size, komi):
        self.engine = Engine(command)
        self.send(f"boardsize {size}", f"komi {komi:g}")

    def send(self, *commands):
        if self.engine is None:
            return
        try:
            for command in commands:
                self.engine.ask(command, allow_error=True)
        except (RuntimeError, OSError):
            print("display window closed; the tournament continues", flush=True)
            self.engine = None

    def close(self):
        if self.engine is not None:
            self.engine.close()


def play_game(black, white, black_arm, white_arm, opening, args, display):
    """Plays one game. Returns its record, with turns as [arm, clock before, seconds spent]."""
    area = args.size * args.size
    for engine in (black, white):
        engine.ask("clear_board")
        engine.ask(f"time_settings {args.clock} 0 0")
        for i, vertex in enumerate(opening):
            engine.ask(f"play {'B' if i % 2 == 0 else 'W'} {vertex}")
    if display:
        display.send("clear_board", *(f"play {'B' if i % 2 == 0 else 'W'} {v}" for i, v in enumerate(opening)))

    clock_ms = {"B": args.clock * 1000, "W": args.clock * 1000}
    received = {"B": 0.0, "W": 0.0}  # Seconds spent processing the opponent's last move.
    turns = []
    passes, ply, flagged = 0, len(opening), None
    started_game = time.monotonic()
    while passes < 2 and ply < 3 * area:
        color, other = ("B", "W") if ply % 2 == 0 else ("W", "B")
        mover, receiver = (black, white) if color == "B" else (white, black)
        before_ms = clock_ms[color]
        visible_ms = before_ms - int(received[color] * 1000)
        started = time.monotonic()
        mover.ask(f"time_left {color} {max(0, visible_ms) / 1000:.3f} 0")
        move = mover.ask(f"genmove {color}")
        spent = received[color] + time.monotonic() - started
        clock_ms[color] = before_ms - int(spent * 1000)
        turns.append([black_arm if color == "B" else white_arm, before_ms / 1000, round(spent, 3)])
        if move.lower() == "resign":
            raise RuntimeError("the engine resigned, which it should never do")
        if clock_ms[color] < 0:
            flagged = color
            break
        started = time.monotonic()
        receiver.ask(f"play {color} {move}")
        received[other] = time.monotonic() - started
        if display:  # Between the two timed intervals, so it costs neither player any clock.
            display.send(f"play {color} {move}")
        passes = passes + 1 if move.lower() == "pass" else 0
        ply += 1
    game_seconds = time.monotonic() - started_game
    if display:
        time.sleep(1)  # Leaves the final board on screen.

    if flagged is not None:
        margin = float(area if flagged == "W" else -area)  # The worst result on the board.
    else:
        score_black, score_white = black.ask("final_score"), white.ask("final_score")
        if score_black != score_white:
            raise RuntimeError(f"engines disagree on the score: {score_black} and {score_white}")
        margin = black_margin(score_black)
    return {"margin_black": margin, "plies": ply, "finished": flagged is None and passes == 2,
            "time_loss": flagged, "clock_left": {c: v / 1000 for c, v in clock_ms.items()},
            "seconds": round(game_seconds, 2), "turns": turns}


def mean_and_variance_of_mean(values):
    mean = sum(values) / len(values)
    return mean, sum((x - mean) ** 2 for x in values) / (len(values) - 1) / len(values)


def pair_results(games):
    """For each pairing, (margin, win share) of its first arm over each complete color swap."""
    grouped = {}
    for game in games:
        grouped.setdefault((game["round"], game["pairing"]), {})[game["first_black"]] = game
    results = {p: [] for p in range(len(PAIRINGS))}
    for (_, pairing), both in sorted(grouped.items()):
        if len(both) != 2:
            continue
        margins = [both[True]["margin_black"], -both[False]["margin_black"]]
        wins = [1.0 if m > 0 else 0.0 if m < 0 else 0.5 for m in margins]
        results[pairing].append((sum(margins) / 2, sum(wins) / 2 - 0.5))  # Zero between equals.
    return results


def contrast(weights, stats):
    """A linear contrast of arm strengths in a balanced round-robin of four."""
    estimate = variance = 0.0
    for p, (i, j) in enumerate(PAIRINGS):
        coefficient = (weights[i] - weights[j]) / 4
        estimate += coefficient * stats[p][0]
        variance += coefficient ** 2 * stats[p][1]
    return estimate, math.sqrt(variance)


def log_counts(path):
    """Moves searched, extended and stopped early, from one engine's log. Logs from before 2026-12-01 mark the
    searches that stopped early; newer ones mark those that used their full budget instead."""
    total = extended = stopped = full = visits = 0
    if path.exists():
        pattern = re.compile(r"^[BW] \S+: (\d+) visits")
        with path.open(errors="replace") as log:
            for line in log:
                found = pattern.match(line)
                if found:
                    total += 1
                    visits += int(found.group(1))
                    extended += ", extended" in line
                    stopped += ", stopped early" in line
                    full += ", full budget" in line
    if not stopped:  # A newer log (an older one with no early stop at all is very unlikely).
        stopped = total - full
    return total, extended, stopped, visits


def summarize(games, arms, out):
    results = pair_results(games)
    report = {"games": len(games), "color_swapped_pairs": sum(len(v) for v in results.values()),
              "time_losses": sum(g["time_loss"] is not None for g in games), "arms": {}, "effects": {}}

    for index, arm in enumerate(arms):
        spent = [(s, c) for g in games for a, c, s in g["turns"] if a == index]
        record = [0, 0, 0]
        used = []
        for game in games:
            first, second = PAIRINGS[game["pairing"]]
            if index not in (first, second):
                continue
            is_black = game["first_black"] == (index == first)
            margin = game["margin_black"] if is_black else -game["margin_black"]
            record[0 if margin > 0 else 1 if margin < 0 else 2] += 1
            used.append(sum(s for a, _, s in game["turns"] if a == index))
        total, extended, stopped, visits = log_counts(out / "logs" / f"arm{index}.log")
        report["arms"][arm.label] = {
            "wins": record[0], "losses": record[1], "draws": record[2],
            "mean_share_of_clock_per_move": sum(s / max(c, 1e-9) for s, c in spent) / max(len(spent), 1),
            "mean_seconds_per_game": sum(used) / max(len(used), 1),
            "longest_move": max((s for s, _ in spent), default=0.0),
            "lowest_clock": min((c - s for s, c in spent), default=0.0),
            "share_of_moves_extended": extended / max(total, 1),
            "share_of_moves_stopped_early": stopped / max(total, 1),
            "mean_root_visits": visits / max(total, 1),
        }

    if all(len(values) >= 2 for values in results.values()):
        for name, column in (("margin", 0), ("win_share", 1)):
            stats = {p: mean_and_variance_of_mean([v[column] for v in values]) for p, values in results.items()}
            for index, arm in enumerate(arms):
                weights = [(1 if k == index else 0) - 0.25 for k in range(4)]
                estimate, error = contrast(weights, stats)
                report["arms"][arm.label][f"{name}_vs_field"] = estimate
                report["arms"][arm.label][f"{name}_vs_field_se"] = error
            for label, weights in EFFECTS.items():
                estimate, error = contrast(weights, stats)
                report["effects"].setdefault(label, {})[name] = estimate
                report["effects"][label][f"{name}_se"] = error
    (out / "summary.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def print_report(report):
    print(f"\n{report['games']} games, {report['color_swapped_pairs']} color-swapped pairs, "
          f"{report['time_losses']} lost on time", flush=True)
    for label, row in report["arms"].items():
        strength = (f"{row['margin_vs_field']:+.2f} +/- {row['margin_vs_field_se']:.2f} points"
                    if "margin_vs_field" in row else "too few games")
        print(f"  {label:9s} {strength}, W-L-D {row['wins']}-{row['losses']}-{row['draws']}, "
              f"1/{1 / max(row['mean_share_of_clock_per_move'], 1e-9):.1f} of clock per move, "
              f"{row['mean_seconds_per_game']:.1f}s per game, "
              f"{100 * row['share_of_moves_extended']:.0f}% extended", flush=True)
    for label, row in report["effects"].items():
        print(f"  {label}: {row['margin']:+.2f} +/- {row['margin_se']:.2f} points, "
              f"{100 * row['win_share']:+.1f} +/- {100 * row['win_share_se']:.1f}% win rate", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clock", type=int, default=10, help="seconds per side")
    parser.add_argument("--reserve", type=float, default=0.5, help="seconds never planned for")
    parser.add_argument("--rounds", type=int, default=50, help="each round is 12 games")
    parser.add_argument("--extension", type=float, default=3.0)
    parser.add_argument("--size", type=int, default=9)
    parser.add_argument("--komi", type=float, default=7.0)
    parser.add_argument("--opening-moves", type=int, default=5)
    parser.add_argument("--max-tree-gb", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--display", default="", help="GTP display command, such as gogui-display")
    parser.add_argument("--report", action="store_true", help="summarize existing games and exit")
    args = parser.parse_args()

    arms = make_arms(args.extension)
    (args.out / "logs").mkdir(parents=True, exist_ok=True)
    games_path = args.out / "games.jsonl"
    games = []
    if games_path.exists():
        games = [json.loads(line) for line in games_path.read_text().splitlines()]
    if args.report:
        print_report(summarize(games, arms, args.out))
        return 0
    played = {(g["round"], g["pairing"], g["first_black"]): g for g in games}

    logs = [open(args.out / "logs" / f"arm{i}.log", "a") for i in range(len(arms))]
    engines = []
    display = None
    try:
        if args.display:
            display = Display(args.display, args.size, args.komi)
        for i, arm in enumerate(arms):
            engines.append(Engine(f"{args.binary} --weights {args.weights} --size {args.size} "
                                  f"--komi {args.komi:g} --seed {args.seed + i} --quiet 0 "
                                  f"--max-tree-gb {args.max_tree_gb:g} --clock-reserve {args.reserve:g} "
                                  f"--moves-to-plan {arm.moves_to_plan} "
                                  f"--unsettled-extension {arm.extension:g}", stderr=logs[i]))
        for engine in engines:
            engine.ask(f"boardsize {args.size}")
            engine.ask(f"komi {args.komi:g}")

        for round_number in range(args.rounds):
            order = list(range(len(PAIRINGS)))
            random.Random(f"{args.seed}:order:{round_number}").shuffle(order)
            new_games = False
            for pairing in order:
                first, second = PAIRINGS[pairing]
                earlier = played.get((round_number, pairing, True)) or played.get((round_number, pairing, False))
                opening = earlier["opening"] if earlier else make_opening(
                    engines[first], args.size, args.opening_moves,
                    random.Random(f"{args.seed}:{round_number}:{pairing}"))
                for first_black in (True, False):
                    if (round_number, pairing, first_black) in played:
                        continue
                    if (args.out / "STOP").exists():
                        print("stopped by the STOP file", flush=True)
                        print_report(summarize(games, arms, args.out))
                        return 0
                    black, white = (first, second) if first_black else (second, first)
                    game = play_game(engines[black], engines[white], black, white, opening, args, display)
                    game.update({"round": round_number, "pairing": pairing, "first_black": first_black,
                                 "black": arms[black].label, "white": arms[white].label, "opening": opening})
                    with games_path.open("a") as out:
                        out.write(json.dumps(game) + "\n")
                    games.append(game)
                    played[(round_number, pairing, first_black)] = game
                    new_games = True
                    print(f"round {round_number + 1}: {arms[black].label} (B) vs {arms[white].label} (W), "
                          f"Black {game['margin_black']:+g}, {game['plies']} plies, {game['seconds']:.0f}s"
                          + (f", {game['time_loss']} lost on time" if game["time_loss"] else ""), flush=True)
            if new_games:
                print_report(summarize(games, arms, args.out))
    finally:
        for engine in engines:
            engine.close()
        if display:
            display.close()
        for log in logs:
            log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
