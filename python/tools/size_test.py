#!/usr/bin/env python
"""Compares larger networks with the ladder's current size, on the ladder's games.

Waits for the ladder to stop after --through, trains every network from scratch on the same games,
measures their search speed, and plays every pairing at equal visits and at equal time. Equal time
gives each network visits in proportion to its measured speed. The first arm is the control. The
ladder then restarts on its current network (with --resume on-failure, only if a step failed).
Running the command again skips finished steps.

  python python/tools/size_test.py --run runs/main --out runs/size_test --through 344
  python python/tools/size_test.py --out runs/size_test2 --through 393 --holdout-from 358 \
      --arms control=swiglu_b14_h144_chain_reply_score,deeper=swiglu_b20_h144_chain_reply_score \
      --parallel-train --policy-temperature 1.4 --uniform-prior 0.02 --resume on-failure
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from gonet.arch import VARIANTS, ArchNet, export_gated  # noqa: E402

DEFAULT_ARMS = ("control=swiglu_b8_h144_chain_reply_score,wider=swiglu_b8_c128_h192_chain_reply_score,"
                "deeper=swiglu_b14_h144_chain_reply_score")
DEFAULT_LADDER_ARGS = "--full-visits 1600 --cheap-visits 320 --policy-temperature 1.4 --uniform-prior 0.02"
LADDER_PATTERN = r"^\.venv/bin/python -u python/train\.py"


def ladder_running():
    return subprocess.run(["pgrep", "-f", LADDER_PATTERN], capture_output=True).returncode == 0


def wait_for_ladder(run, through):
    while True:
        state = json.loads((run / "state.json").read_text())
        if state["generation"] > through and not ladder_running():
            return
        if not ladder_running():
            raise RuntimeError(f"the ladder stopped at generation {state['generation']}, before {through}")
        time.sleep(5)


def parse_arms(text):
    arms = dict(item.split("=", 1) for item in text.split(","))
    unknown = [variant for variant in arms.values() if variant not in VARIANTS]
    if unknown or len(arms) < 2:
        raise SystemExit(f"--arms needs at least two known variants (unknown: {unknown})")
    return arms


def pairings(names):
    """Every candidate against the control, then the candidates against each other."""
    control, *candidates = names
    return [(name, control) for name in candidates] + [
        (a, b) for i, a in enumerate(candidates) for b in candidates[i + 1:]]


def resume_ladder(args):
    run = args.run
    if ladder_running():
        return
    (run / "STOP").unlink(missing_ok=True)
    with open(run / "train.log", "a") as log:
        subprocess.Popen([".venv/bin/python", "-u", "python/train.py", "--run", str(run.resolve().relative_to(ROOT)),
                          *args.ladder_args.split()],
                         cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    print("ladder restarted", flush=True)


def train_command(args, name):
    return [sys.executable, "-u", ROOT / "python" / "tools" / "aux_replay.py", "--source", args.run,
            "--variant", args.arms[name], "--out", args.out / name, "--first-gen", args.first_gen,
            "--through", args.through, "--holdout-from", args.holdout_from, "--min-rows", args.min_rows,
            "--seed", args.seed]


def train_all(args):
    """Trains the arms that have no net.pt yet, one after another or all at once."""
    todo = [name for name in args.arms if not (args.out / name / "net.pt").exists()]
    running = []
    for name in todo:
        print(f"training {name}", flush=True)
        log = open(args.out / f"{name}.log", "w")
        process = subprocess.Popen(list(map(str, train_command(args, name))), cwd=ROOT, stdout=log,
                                   stderr=subprocess.STDOUT)
        running.append((name, process, log))
        if not args.parallel_train:
            process.wait()
    failed = []
    for name, process, log in running:
        if process.wait() != 0:
            failed.append(name)
        log.close()
    if failed:
        raise RuntimeError(f"training failed for {failed}")


def export(args, name):
    path = args.out / "bins" / f"{name}.bin"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        checkpoint = torch.load(args.out / name / "net.pt", map_location="cpu", weights_only=False)
        model = ArchNet(VARIANTS[checkpoint["variant"]])
        model.load_state_dict(checkpoint["ema"])
        tmp = path.with_suffix(".tmp")
        export_gated(model, tmp)
        os.replace(tmp, path)
    return path


def play(args, label, a, b, visits_a, visits_b, seed):
    folder = args.out / "matches"
    folder.mkdir(exist_ok=True)
    path = folder / f"{label}.json"
    if path.exists():
        return json.loads(path.read_text())
    tmp = path.with_suffix(".tmp")
    command = [args.match, "--a", a, "--b", b, "--size", 9, "--pairs", args.speed_pairs if label.startswith("speed_")
               else args.pairs, "--visits", visits_a, "--visits-b", visits_b, "--workers", args.workers,
               "--batch", args.batch, "--seed", seed, "--policy-temperature", args.policy_temperature,
               "--uniform-prior", args.uniform_prior, "--json", tmp]
    with open(folder / f"{label}.log", "w") as log:
        subprocess.run(list(map(str, command)), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    os.replace(tmp, path)
    return json.loads(path.read_text())


def speed(args, name, weights):
    """Visits per second with the network playing itself."""
    r = play(args, f"speed_{name}", weights, weights, args.speed_visits, args.speed_visits, args.seed)
    return r["games"] * r["mean_moves"] * args.speed_visits / r["seconds"]


def run_test(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if args.wait:
        print(f"waiting for the ladder to finish generation {args.through}", flush=True)
        wait_for_ladder(args.run, args.through)
    train_all(args)
    control = next(iter(args.arms))
    bins = {name: export(args, name) for name in args.arms}
    rates = {name: speed(args, name, bins[name]) for name in args.arms}
    timed = {name: max(1, round(args.visits * rates[name] / rates[control])) for name in args.arms}
    print("visits/s", {k: round(v) for k, v in rates.items()}, "equal-time visits", timed, flush=True)

    report = {"through": args.through, "visits": args.visits, "visits_per_second": rates, "equal_time_visits": timed,
              "priors": {"temperature": args.policy_temperature, "uniform": args.uniform_prior},
              "networks": {}, "matches": {}}
    for name, variant in args.arms.items():
        result = json.loads((args.out / name / "result.json").read_text())
        report["networks"][name] = {"variant": variant, **result}
    for index, (a, b) in enumerate(pairings(list(args.arms))):
        seed = args.seed * 1000 + index
        for kind, visits_a, visits_b in (("equal_visits", args.visits, args.visits),
                                         ("equal_time", timed[a], timed[b])):
            label = f"{a}_vs_{b}_{kind}"
            result = play(args, label, bins[a], bins[b], visits_a, visits_b, seed)
            report["matches"][label] = {"visits_a": visits_a, "visits_b": visits_b, **result}
            print(f"{label} ({visits_a} vs {visits_b} visits): {result['mean_margin_a']:+.2f} +/- "
                  f"{result['standard_error']:.2f}, {result['wins_a']}-{result['wins_b']}-{result['draws']}",
                  flush=True)
            (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print("finished", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "main")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "size_test")
    parser.add_argument("--through", type=int, default=344)
    parser.add_argument("--first-gen", type=int, default=10)
    parser.add_argument("--holdout-from", type=int, default=309)
    parser.add_argument("--min-rows", type=int, default=100_000)
    parser.add_argument("--match", type=Path, default=ROOT / "build-play" / "match")
    parser.add_argument("--pairs", type=int, default=200)
    parser.add_argument("--visits", type=int, default=800)
    parser.add_argument("--speed-pairs", type=int, default=30)
    parser.add_argument("--speed-visits", type=int, default=400)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--arms", default=DEFAULT_ARMS, help="name=variant,...; the first is the control")
    parser.add_argument("--parallel-train", action="store_true", help="train all arms at once")
    parser.add_argument("--policy-temperature", type=float, default=1.0)
    parser.add_argument("--uniform-prior", type=float, default=0.0)
    parser.add_argument("--ladder-args", default=DEFAULT_LADDER_ARGS, help="train.py flags for the restart")
    parser.add_argument("--no-wait", dest="wait", action="store_false")
    parser.add_argument("--resume", choices=("always", "on-failure", "never"), default="always",
                        help="when to restart the ladder afterwards")
    args = parser.parse_args()
    args.run, args.out = args.run.resolve(), args.out.resolve()
    args.arms = parse_arms(args.arms)
    finished = False
    try:
        run_test(args)
        finished = True
    finally:
        if args.resume == "always" or (args.resume == "on-failure" and not finished):
            resume_ladder(args)


if __name__ == "__main__":
    main()
