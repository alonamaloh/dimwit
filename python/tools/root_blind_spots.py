#!/usr/bin/env python
"""How often does the self-play root search miss the best move, and does a root FPU rule help?

Samples full-search positions from a generation and runs the self-play search on them
(build-ladder/explain_search, root noise on, forced playouts, the run's prior settings):

  - two references with many visits, one per root FPU rule; only positions where both agree on
    the best move are scored, so neither rule is favored by its own reference;
  - the normal self-play search (400 visits) with the current rule (blend the tried moves' value
    into the first-play value) and with --root-fpu-net 1 (the network's value of the root alone).

For each rule: the policy-target share (pruned visits) on the reference's best move, how often that
move got at most one visit, and how often it was the search's choice; overall and on positions
where the raw network's favorite is not the reference's best (where the network is wrong).

  python python/tools/root_blind_spots.py --run runs/main --generation 659 --positions 120
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from gonet.data import read_file  # noqa: E402

N = 9
LINE = re.compile(r"\s+(\S+)\s+prior (\S+) visits\s+(\d+) value\s+(\S+) target\s+(\d+)")


def run(binary, weights, positions, visits, repeat, root_fpu_net, seed, log):
    command = [str(binary), "--weights", str(weights), "--positions", str(positions), "--visits", str(visits),
               "--noise", "1", "--repeat", str(repeat), "--root-fpu-net", str(root_fpu_net), "--show", "999",
               "--seed", str(seed)]
    return subprocess.Popen(command, stdout=open(log, "w"), stderr=subprocess.STDOUT)


def parse(path):
    """{label: [ {move: (prior, visits, value, target)} per run ]}"""
    out, label, current = {}, None, None
    for line in open(path):
        if line.startswith("== "):
            label = line.split()[1]
            out[label] = []
        elif line.startswith("  run "):
            current = {}
            out[label].append(current)
        else:
            m = LINE.match(line)
            if m and current is not None:
                current[m.group(1)] = (float(m.group(2)), int(m.group(3)), float(m.group(4)), int(m.group(5)))
    return out


def best(moves):
    return max(moves, key=lambda k: moves[k][1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "main")
    parser.add_argument("--generation", type=int, required=True)
    parser.add_argument("--weights", type=Path, help="default: the newest net in the run's nets/")
    parser.add_argument("--positions", type=int, default=120)
    parser.add_argument("--visits", type=int, default=400)
    parser.add_argument("--reference-visits", type=int, default=3200)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--binary", type=Path, default=ROOT / "build-ladder" / "explain_search")
    parser.add_argument("--work", type=Path, required=True, help="directory for positions and logs")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    weights = args.weights or sorted((args.run / "nets").glob("net_*.bin"))[-1]
    args.work.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    data = np.concatenate([read_file(f)[1] for f in sorted((args.run / "data" / f"gen_{args.generation:05d}").glob("*.gosp"))])
    data = data[(data["has_policy"] == 1) & (data["capped"] == 0)]
    data = data[rng.permutation(len(data))[: args.positions]]
    positions = args.work / "positions.txt"
    with open(positions, "w") as f:
        for i, r in enumerate(data):
            board = "".join(".XO"[v] for v in r["raw"][0].reshape(-1))
            f.write(f"p{i} {board} {int(r['prev_pass'])}\n")

    jobs = {"ref_blend": (args.reference_visits, 1, 0), "ref_net": (args.reference_visits, 1, 1),
            "blend": (args.visits, args.repeat, 0), "net": (args.visits, args.repeat, 1)}
    procs = {name: run(args.binary, weights, positions, v, rep, fpu, args.seed + k, args.work / f"{name}.log")
             for k, (name, (v, rep, fpu)) in enumerate(jobs.items())}
    for name, p in procs.items():
        if p.wait() != 0:
            sys.exit(f"{name} failed: see {args.work / (name + '.log')}")
    results = {name: parse(args.work / f"{name}.log") for name in jobs}

    print(f"{len(data)} positions from generation {args.generation}, {weights.name}; references "
          f"{args.reference_visits} visits, searches {args.visits} visits x {args.repeat} runs, root noise on")
    agreed = [label for label in results["ref_blend"]
              if results["ref_blend"][label] and results["ref_net"].get(label)
              and best(results["ref_blend"][label][0]) == best(results["ref_net"][label][0])]
    print(f"references agree on the best move in {len(agreed)} of {len(results['ref_blend'])} positions")
    for subset_name, subset in (("all agreed positions", agreed),
                                ("network's favorite is not the best", None)):
        rows = {}
        for rule in ("blend", "net"):
            share, blind, chosen, count = [], [], [], 0
            for label in agreed:
                ref = results["ref_blend"][label][0]
                target_move = best(ref)
                # The network's favorite: the highest prior averaged over every run, so that the
                # root noise (different in each run) mostly averages out.
                every = [m for name in results for m in results[name].get(label, [])]
                network_favorite = max(ref, key=lambda k: np.mean([m.get(k, (0,))[0] for m in every]))
                runs = results[rule].get(label, [])
                if subset is None and network_favorite == target_move:
                    continue
                count += 1
                for moves in runs:
                    total = sum(m[3] for m in moves.values()) or 1
                    prior, visits, value, target = moves.get(target_move, (0, 0, 0, 0))
                    share.append(target / total)
                    blind.append(visits <= 1)
                    chosen.append(best(moves) == target_move)
            rows[rule] = (count, np.mean(share), np.mean(blind), np.mean(chosen))
        print(f"\n{subset_name}:")
        print(f"  {'root FPU rule':34} {'positions':>9} {'target share':>13} {'<=1 visit':>10} {'chosen':>7}")
        for rule, label in (("blend", "current (blend tried moves' value)"), ("net", "network's root value")):
            count, share, blind, chosen = rows[rule]
            print(f"  {label:34} {count:9d} {share:13.3f} {blind:10.3f} {chosen:7.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
