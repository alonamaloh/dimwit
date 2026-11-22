#!/usr/bin/env python3
"""Plays engine configurations against each other on real clocks.

Each arm is "label|weights|extra engine flags". Each round plays every chosen pairing on its
own random opening, once with each color. One game runs at a time, and only the engine to move
searches. Results come from the mean margin of each color-swapped pair, with one standard error.
Touch OUT/STOP to end after the current game. The same command resumes from OUT/games.jsonl.

  python python/tools/clock_match.py --binary build/gtp --out runs/clock/a --clock 10 \
      --arm "new|net_a.bin|--inflight 512 --batch 256" --arm "old|net_b.bin|"
"""
import argparse
import itertools
import json
import random
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gtp_match import Engine, make_opening  # noqa: E402
from time_tournament import log_counts, mean_and_variance_of_mean, play_game  # noqa: E402


def summarize(games, labels, pairings, out):
    report = {"games": len(games), "time_losses": sum(g["time_loss"] is not None for g in games),
              "pairings": {}, "arms": {}}
    for pairing, (first, second) in enumerate(pairings):
        grouped, record = {}, [0, 0, 0]
        for game in games:
            if game["pairing"] != pairing:
                continue
            margin = game["margin_black"] if game["first_black"] else -game["margin_black"]
            record[0 if margin > 0 else 1 if margin < 0 else 2] += 1
            grouped.setdefault(game["round"], {})[game["first_black"]] = margin
        margins, shares = [], []
        for both in grouped.values():
            if len(both) == 2:
                margins.append(sum(both.values()) / 2)
                shares.append(sum(1.0 if m > 0 else 0.0 if m < 0 else 0.5 for m in both.values()) / 2)
        row = {"wins": record[0], "losses": record[1], "draws": record[2], "pairs": len(margins)}
        if len(margins) >= 2:
            margin, margin_var = mean_and_variance_of_mean(margins)
            share, share_var = mean_and_variance_of_mean(shares)
            row.update(margin=margin, margin_se=margin_var ** 0.5, win_rate=share, win_rate_se=share_var ** 0.5)
        report["pairings"][f"{labels[first]} vs {labels[second]}"] = row
    for index, label in enumerate(labels):
        total, _, _, visits = log_counts(out / "logs" / f"arm{index}.log")
        spent = [c - s for g in games for a, c, s in g["turns"] if a == index]
        report["arms"][label] = {"mean_visits": visits / max(total, 1), "lowest_clock": min(spent, default=0.0)}
    (out / "summary.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def print_report(report):
    print(f"\n{report['games']} games, {report['time_losses']} lost on time", flush=True)
    for label, row in report["pairings"].items():
        result = (f"margin {row['margin']:+.2f} +/- {row['margin_se']:.2f}, "
                  f"win rate {100 * row['win_rate']:.1f} +/- {100 * row['win_rate_se']:.1f}%"
                  if "margin" in row else "too few games")
        print(f"  {label}: {result}, W-L-D {row['wins']}-{row['losses']}-{row['draws']}", flush=True)
    for label, row in report["arms"].items():
        print(f"  {label}: {row['mean_visits']:,.0f} visits per move, lowest clock {row['lowest_clock']:.2f}s",
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--arm", action="append", required=True, help="label|weights|extra engine flags")
    parser.add_argument("--pairings", default="", help="such as 0-1,0-2; the default is every pair")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clock", type=int, default=10, help="seconds per side")
    parser.add_argument("--reserve", type=float, default=0.5, help="seconds never planned for")
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--size", type=int, default=9)
    parser.add_argument("--komi", type=float, default=7.0)
    parser.add_argument("--opening-moves", type=int, default=5)
    parser.add_argument("--max-tree-gb", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--report", action="store_true", help="summarize existing games and exit")
    args = parser.parse_args()

    arms = [spec.split("|", 2) for spec in args.arm]
    if any(len(arm) != 3 for arm in arms):
        parser.error('each --arm must be "label|weights|flags"')
    labels = [arm[0] for arm in arms]
    pairings = ([tuple(int(i) for i in text.split("-")) for text in args.pairings.split(",")] if args.pairings
                else list(itertools.combinations(range(len(arms)), 2)))

    (args.out / "logs").mkdir(parents=True, exist_ok=True)
    games_path = args.out / "games.jsonl"
    games = [json.loads(line) for line in games_path.read_text().splitlines()] if games_path.exists() else []
    if args.report:
        print_report(summarize(games, labels, pairings, args.out))
        return 0
    played = {(g["round"], g["pairing"], g["first_black"]): g for g in games}

    logs = [open(args.out / "logs" / f"arm{i}.log", "a") for i in range(len(arms))]
    engines = []
    try:
        for i, (_, weights, flags) in enumerate(arms):
            command = (f"{shlex.quote(str(args.binary))} --weights {shlex.quote(weights)} --size {args.size} "
                       f"--komi {args.komi:g} --seed {args.seed + i} --quiet 0 --max-tree-gb {args.max_tree_gb:g} "
                       f"--clock-reserve {args.reserve:g} --win-weight 0 {flags}")
            engine = Engine(command, stderr=logs[i])
            engines.append(engine)
            engine.ask(f"boardsize {args.size}")
            engine.ask(f"komi {args.komi:g}")

        for round_number in range(args.rounds):
            order = list(range(len(pairings)))
            random.Random(f"{args.seed}:order:{round_number}").shuffle(order)
            new_games = False
            for pairing in order:
                first, second = pairings[pairing]
                earlier = played.get((round_number, pairing, True)) or played.get((round_number, pairing, False))
                opening = earlier["opening"] if earlier else make_opening(
                    engines[first], args.size, args.opening_moves,
                    random.Random(f"{args.seed}:{round_number}:{pairing}"))
                for first_black in (True, False):
                    if (round_number, pairing, first_black) in played:
                        continue
                    if (args.out / "STOP").exists():
                        print("stopped by the STOP file", flush=True)
                        print_report(summarize(games, labels, pairings, args.out))
                        return 0
                    black, white = (first, second) if first_black else (second, first)
                    game = play_game(engines[black], engines[white], black, white, opening, args, None)
                    game.update({"round": round_number, "pairing": pairing, "first_black": first_black,
                                 "black": labels[black], "white": labels[white], "opening": opening})
                    with games_path.open("a") as out:
                        out.write(json.dumps(game) + "\n")
                    games.append(game)
                    played[(round_number, pairing, first_black)] = game
                    new_games = True
            if new_games:
                print(f"after round {round_number + 1}:", flush=True)
                print_report(summarize(games, labels, pairings, args.out))
    finally:
        for engine in engines:
            engine.close()
        for log in logs:
            log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
