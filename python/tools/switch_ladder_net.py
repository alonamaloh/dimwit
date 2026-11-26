#!/usr/bin/env python
"""Moves a stopped ladder onto a network trained by arch_replay or aux_replay.

The network first trains on the generations it has not seen, at the ladder's usual rate, then
plays the usual gate against the ladder's best network. The run changes only if it passes. The
previous training state stays in latest_before_<variant>.pt.

  python python/tools/switch_ladder_net.py --run runs/main --lr 0.0125 \
      --net runs/chain_replay/swiglu_b8_h144_chain/net.pt
"""
import argparse
import copy
import json
import shutil
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import train as T  # noqa: E402


def report(label, result):
    print(f"{label}: policy KL {result['policy_kl']:.4f}, ownership {result['ownership_ce']:.4f}, "
          f"score RMSE {result['score_rmse']:.3f} on {result['rows']:,} held-out positions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--net", type=Path, required=True, help="net.pt from arch_replay or aux_replay")
    parser.add_argument("--size", type=int, default=9)
    parser.add_argument("--min-rows", type=int, default=100_000)
    parser.add_argument("--match-pairs", type=int, default=100)
    parser.add_argument("--match-visits", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--policy-temperature", type=float, default=1.0, help="the ladder's gate setting")
    parser.add_argument("--uniform-prior", type=float, default=0.0, help="the ladder's gate setting")
    parser.add_argument("--lr", type=float, required=True,
                        help="the ladder's learning rate (train.py --lr), for the catch-up training")
    args = parser.parse_args()
    T.LR = args.lr  # train_steps reads it each step; the ladder is past warm-up.

    run = args.run
    if not (run / "STOP").exists():
        sys.exit(f"{run} has no STOP file, so the ladder may be running")
    device = "cuda"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed + 977)

    old = torch.load(run / "latest.pt", map_location=device, weights_only=False)
    state = old["state"]
    new = torch.load(args.net, map_location=device, weights_only=False)
    variant = new["variant"]
    if state.get("variant") == variant:
        sys.exit(f"{run} already uses {variant}")
    backup = run / f"latest_before_{variant}.pt"
    if backup.exists():
        sys.exit(f"{backup} already exists")

    model = T.build_model(variant).to(device)
    model.load_state_dict(new["ema"])
    ema = copy.deepcopy(model)
    optimizer = torch.optim.SGD(T.param_groups(model), lr=T.LR, momentum=T.MOMENTUM, nesterov=True)
    grad_norms = deque(maxlen=1000)

    # Rebuild the replay window as it stood when this network stopped training.
    window = T.window_size(state["rows_total"], args.min_rows)
    replay = T.Replay(args.size, T.WINDOW_MAX)
    holdout = T.Replay(args.size, T.HOLDOUT_CAPACITY)
    first_unseen = new["through"] + 1
    loaded = T.reload_replay(run, replay, holdout, {"rows_total": state["rows_total"], "generation": first_unseen},
                             args.min_rows, rng)
    print(f"{variant}: loaded {loaded:,} rows through generation {new['through']}", flush=True)

    counters = {"steps": state["steps"], "samples_trained": state["samples_trained"]}
    for generation in range(first_unseen, state["generation"]):
        path = run / "data" / f"gen_{generation:05d}"
        rows, held = T.load_generation(path, generation, rng)
        replay.add(rows, T.next_visits(path, rows))
        holdout.add(held)
        steps = T.TRAIN_SAMPLES_PER_ROW * len(rows) // T.BATCH
        info = T.train_steps(model, ema, optimizer, replay, window, steps, counters, grad_norms, rng, device)
        print(f"caught up on generation {generation}: {steps} steps, clip rate {info['clip_rate']:.3f}", flush=True)

    rows = T.holdout_rows(holdout, rng)
    previous = T.build_model(state.get("variant")).to(device)
    previous.load_state_dict(old["ema"])
    report("previous network", T.evaluate(previous, rows, device))
    report(variant, T.evaluate(ema, rows, device))

    candidate_number = state["candidate"] + 1
    candidate = run / "nets" / f"net_{candidate_number:05d}.bin"
    T.export_net(ema, candidate)
    gate = T.play_match(run, candidate, state["best"], args, args.seed * 13 + state["generation"])
    margin, error = gate["mean_margin_a"], gate["standard_error"]
    print(f"gate against {Path(state['best']).name}: {margin:+.2f} +/- {error:.2f}", flush=True)
    if margin < -2 * error:
        sys.exit("the new network failed the gate, so the run is unchanged")

    shutil.copy2(run / "latest.pt", backup)
    state.update(variant=variant, candidate=candidate_number, net_version=state["net_version"] + 1,
                 best=str(candidate), rating_points=state["rating_points"] + margin, **counters)
    state["best_history"].append(str(candidate))
    T.save_state(run, model, ema, optimizer, state, grad_norms)
    # These gates run outside a generation, so the progress charts read them from here.
    with open(run / "network_switches.jsonl", "a") as f:
        f.write(json.dumps({"generation": state["generation"], "variant": variant, "gate": gate}) + "\n")
    print(f"{run} now uses {variant}, net {state['net_version']}, at generation {state['generation']}", flush=True)


if __name__ == "__main__":
    main()
