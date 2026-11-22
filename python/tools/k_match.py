#!/usr/bin/env python3
"""Tests the win-maximizing engine against its control, on real clocks.

Three players, all using 1/12 of the clock with no extension:
  control      the fine-tune without a win head, maximizing score
  win-net K=0  the fine-tune with a win head, still maximizing score
  win-net K    the same network, maximizing (margin + K * win) * C / (K + C)

Each round plays all three pairings on their own random opening, once with each color.
The first pairing is the main result. The other two separate the effect of K from the
effect of training with a win head. Every error shown is one standard error. Touch
OUT/STOP to end cleanly after the current game. The same command resumes from OUT/games.jsonl.
"""
import argparse
import json
import random
import sys
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gtp_match import Engine, make_opening  # noqa: E402
from time_tournament import Display, log_counts, mean_and_variance_of_mean, play_game  # noqa: E402


class Arm(NamedTuple):
    label: str
    weights: Path
    win_weight: float


# (first, second): results are reported from the first player's side.
PAIRINGS = [(2, 0), (2, 1), (1, 0)]


def summarize(games, arms, out, chosen):
    games = [g for g in games if g["pairing"] in chosen]
    report = {"games": len(games), "time_losses": sum(g["time_loss"] is not None for g in games),
              "pairings": {}, "arms": {}}
    for pairing in chosen:
        first, second = PAIRINGS[pairing]
        grouped = {}
        record = [0, 0, 0]
        for game in games:
            if game["pairing"] != pairing:
                continue
            margin = game["margin_black"] if game["first_black"] else -game["margin_black"]
            record[0 if margin > 0 else 1 if margin < 0 else 2] += 1
            grouped.setdefault(game["round"], {})[game["first_black"]] = margin
        margins, shares = [], []
        for both in grouped.values():
            if len(both) == 2:
                values = list(both.values())
                margins.append(sum(values) / 2)
                shares.append(sum(1.0 if m > 0 else 0.0 if m < 0 else 0.5 for m in values) / 2)
        row = {"wins": record[0], "losses": record[1], "draws": record[2], "pairs": len(margins)}
        if len(margins) >= 2:
            margin, margin_var = mean_and_variance_of_mean(margins)
            share, share_var = mean_and_variance_of_mean(shares)
            row.update(margin=margin, margin_se=margin_var ** 0.5, win_rate=share, win_rate_se=share_var ** 0.5)
        report["pairings"][f"{arms[first].label} vs {arms[second].label}"] = row

    for index, arm in enumerate(arms):
        if not any(index in PAIRINGS[p] for p in chosen):
            continue
        spent = [(s, c) for g in games for a, c, s in g["turns"] if a == index]
        total, _, stopped, visits = log_counts(out / "logs" / f"arm{index}.log")
        report["arms"][arm.label] = {
            "mean_share_of_clock_per_move": sum(s / max(c, 1e-9) for s, c in spent) / max(len(spent), 1),
            "lowest_clock": min((c - s for s, c in spent), default=0.0),
            "share_of_moves_stopped_early": stopped / max(total, 1),
            "mean_root_visits": visits / max(total, 1),
        }
    (out / "summary.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def print_report(report):
    print(f"\n{report['games']} games, {report['time_losses']} lost on time", flush=True)
    for label, row in report["pairings"].items():
        result = (f"win rate {100 * row['win_rate']:.1f} +/- {100 * row['win_rate_se']:.1f}%, "
                  f"margin {row['margin']:+.2f} +/- {row['margin_se']:.2f}" if "margin" in row else "too few games")
        print(f"  {label}: {result}, W-L-D {row['wins']}-{row['losses']}-{row['draws']}, "
              f"{row['pairs']} pairs", flush=True)
    for label, row in report["arms"].items():
        print(f"  {label}: 1/{1 / max(row['mean_share_of_clock_per_move'], 1e-9):.1f} of clock per move, "
              f"{row['mean_root_visits']:,.0f} visits per move, lowest clock {row['lowest_clock']:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True, help="weights of the control fine-tune")
    parser.add_argument("--win-net", type=Path, required=True, help="weights of the win-head fine-tune")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--win-weight", type=float, default=20)
    parser.add_argument("--clock", type=int, default=10, help="seconds per side")
    parser.add_argument("--reserve", type=float, default=0.5, help="seconds never planned for")
    parser.add_argument("--rounds", type=int, default=60, help="each round plays every chosen pairing twice")
    parser.add_argument("--pairings", default="0,1,2",
                        help="which to play and report: 0 is K vs control, 1 is K vs K=0, 2 is K=0 vs control")
    parser.add_argument("--size", type=int, default=9)
    parser.add_argument("--komi", type=float, default=7.0)
    parser.add_argument("--opening-moves", type=int, default=5)
    parser.add_argument("--max-tree-gb", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--display", default="", help="GTP display command, such as gogui-display")
    parser.add_argument("--report", action="store_true", help="summarize existing games and exit")
    args = parser.parse_args()
    chosen = sorted({int(p) for p in args.pairings.split(",")})
    if not chosen or chosen[0] < 0 or chosen[-1] >= len(PAIRINGS):
        parser.error("--pairings must be a comma-separated subset of 0,1,2")

    arms = [Arm("control", args.control, 0), Arm("win-net K=0", args.win_net, 0),
            Arm(f"win-net K={args.win_weight:g}", args.win_net, args.win_weight)]
    (args.out / "logs").mkdir(parents=True, exist_ok=True)
    games_path = args.out / "games.jsonl"
    games = [json.loads(line) for line in games_path.read_text().splitlines()] if games_path.exists() else []
    if args.report:
        print_report(summarize(games, arms, args.out, chosen))
        return 0
    played = {(g["round"], g["pairing"], g["first_black"]): g for g in games}

    logs = [open(args.out / "logs" / f"arm{i}.log", "a") for i in range(len(arms))]
    needed = {arm for p in chosen for arm in PAIRINGS[p]}
    engines = [None] * len(arms)
    display = None
    try:
        if args.display:
            display = Display(args.display, args.size, args.komi)
        for i, arm in enumerate(arms):
            if i not in needed:
                continue
            engines[i] = Engine(f"{args.binary} --weights {arm.weights} --size {args.size} "
                                f"--komi {args.komi:g} --seed {args.seed + i} --quiet 0 "
                                f"--max-tree-gb {args.max_tree_gb:g} --clock-reserve {args.reserve:g} "
                                f"--win-weight {arm.win_weight:g}", stderr=logs[i])
            engines[i].ask(f"boardsize {args.size}")
            engines[i].ask(f"komi {args.komi:g}")

        for round_number in range(args.rounds):
            order = list(chosen)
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
                        print_report(summarize(games, arms, args.out, chosen))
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
                print_report(summarize(games, arms, args.out, chosen))
    finally:
        for engine in engines:
            if engine is not None:
                engine.close()
        if display:
            display.close()
        for log in logs:
            log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
