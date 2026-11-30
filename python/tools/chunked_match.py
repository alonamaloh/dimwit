#!/usr/bin/env python3
"""Plays a match in chunks of games and prints the pooled result after each chunk.

Each chunk is one run of the match binary with its own seed, saved as chunk_NN.json in --out, so a
stopped match resumes where it left off. Creating the file STOP in --out ends the match at the next
chunk boundary. summary.json holds the pooled result and the search speed (visits per second).
Standard library only.

  python3 python/tools/chunked_match.py --a A.bin --b B.bin --visits 560 --visits-b 800 \
      --chunks 8 --out runs/offline/matches/c192_vs_433
"""
import argparse
import json
import math
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def pooled(results, visits, visits_b):
    games = sum(r["games"] for r in results)
    mean = sum(r["games"] * r["mean_margin_a"] for r in results) / games
    error = math.sqrt(sum((r["games"] * r["standard_error"]) ** 2 for r in results)) / games
    moves = sum(r["games"] * r["mean_moves"] for r in results)
    seconds = sum(r["seconds"] for r in results)
    extra = {}
    if all("win_rate_a" in r for r in results):  # Draws count as half a win.
        extra = {"win_rate_a": sum(r["games"] * r["win_rate_a"] for r in results) / games,
                 "win_rate_error": math.sqrt(sum((r["games"] * r["win_rate_error"]) ** 2 for r in results)) / games}
    return {**extra, "games": games, "mean_margin_a": mean, "standard_error": error,
            "wins_a": sum(r["wins_a"] for r in results), "wins_b": sum(r["wins_b"] for r in results),
            "draws": sum(r["draws"] for r in results), "capped": sum(r["capped"] for r in results),
            "seconds": seconds, "visits_per_second": moves * (visits + visits_b) / 2 / seconds}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--visits", type=int, default=800)
    parser.add_argument("--visits-b", type=int)
    parser.add_argument("--chunks", type=int, default=8)
    parser.add_argument("--pairs-per-chunk", type=int, default=25, help="each pair is two games, colors swapped")
    parser.add_argument("--seed", type=int, default=7000, help="chunk k uses seed + k")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--policy-temperature", type=float, default=1.4)
    parser.add_argument("--uniform-prior", type=float, default=0.02)
    parser.add_argument("--fpu-reduction", type=float, help="engine default (0.5) if not given")
    parser.add_argument("--fpu-reduction-b", type=float, help="default: the same as --fpu-reduction")
    parser.add_argument("--win-weight", type=float, help="K, as in gtp; needs win heads and a match binary with the flag")
    parser.add_argument("--komi", type=float, help="decides the wins; used by the search when K > 0")
    parser.add_argument("--match", type=Path, default=ROOT / "build-play" / "match")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    visits_b = args.visits if args.visits_b is None else args.visits_b
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for k in range(args.chunks):
        path = args.out / f"chunk_{k:02d}.json"
        if not path.exists():
            if (args.out / "STOP").exists():
                print("STOP file found, ending the match", flush=True)
                break
            tmp = path.with_suffix(".tmp")
            command = [args.match, "--a", args.a, "--b", args.b, "--size", 9, "--pairs", args.pairs_per_chunk,
                       "--visits", args.visits, "--visits-b", visits_b, "--workers", args.workers,
                       "--batch", args.batch, "--seed", args.seed + k,
                       "--policy-temperature", args.policy_temperature, "--uniform-prior", args.uniform_prior,
                       "--json", tmp]
            if args.fpu_reduction is not None:
                command += ["--fpu-reduction", args.fpu_reduction]
            for flag, value in (("--win-weight", args.win_weight), ("--komi", args.komi)):
                if value is not None:
                    command += [flag, value]
            if args.fpu_reduction_b is not None:
                command += ["--fpu-reduction-b", args.fpu_reduction_b]
            with open(args.out / f"chunk_{k:02d}.log", "w") as log:
                subprocess.run(list(map(str, command)), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            os.replace(tmp, path)
        results.append(json.loads(path.read_text()))
        total = pooled(results, args.visits, visits_b)
        last = results[-1]
        summary = {"a": str(args.a), "b": str(args.b), "visits": args.visits, "visits_b": visits_b,
                   "chunks_done": len(results), **total}
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(f"chunk {k + 1}/{args.chunks}: {last['mean_margin_a']:+.2f} ({last['wins_a']}-{last['wins_b']}-"
              f"{last['draws']}); total {total['games']} games {total['mean_margin_a']:+.2f} +/- "
              f"{total['standard_error']:.2f}, {total['wins_a']}-{total['wins_b']}-{total['draws']}, "
              f"{total['visits_per_second']:.0f} visits/s", flush=True)


if __name__ == "__main__":
    main()
