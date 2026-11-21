#!/usr/bin/env python
"""Tests learning rates by continuing a run's checkpoint on its current replay window.

Every arm starts from the same checkpoint and trains the same number of steps.
The source run is only read, and it can keep running.
"""
import argparse
import copy
import json
import subprocess
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import train as T  # noqa: E402
from gonet.model import Config, Net, export_weights  # noqa: E402


def match(a, b, out, pairs, visits, seed):
    path = out / "match.json"
    subprocess.run([str(ROOT / "build" / "match"), "--a", str(a), "--b", str(b), "--pairs", str(pairs),
                    "--visits", str(visits), "--seed", str(seed), "--json", str(path)],
                   check=True, capture_output=True, text=True)
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "runs" / "main")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lrs", type=float, nargs="+", default=[0.05, 0.0125])
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--min-rows", type=int, default=100_000)
    parser.add_argument("--pairs", type=int, default=300)
    parser.add_argument("--visits", type=int, default=100)
    parser.add_argument("--seed", type=int, default=21)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    ckpt = torch.load(args.source / "latest.pt", map_location=device, weights_only=False)
    state = ckpt["state"]
    base = args.source / "nets" / Path(state["best"]).name
    rng = np.random.default_rng(args.seed)
    replay = T.Replay(state["size"], T.WINDOW_MAX)
    holdout = T.Replay(state["size"], T.HOLDOUT_CAPACITY)
    T.reload_replay(args.source, replay, holdout, state, args.min_rows, rng)
    window = T.window_size(state["rows_total"], args.min_rows)
    print(f"checkpoint at generation {state['generation']}, current best {base.name}, window {window:,}", flush=True)

    results, paths = {}, {}
    for lr in args.lrs:
        torch.manual_seed(args.seed)
        arm_rng = np.random.default_rng(args.seed)
        model = Net(Config()).to(device)
        ema = copy.deepcopy(model)
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        optimizer = torch.optim.SGD(T.param_groups(model), lr=lr, momentum=T.MOMENTUM, nesterov=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        T.LR = lr
        progress = {"steps": state["steps"], "samples_trained": state["samples_trained"]}
        norms = deque(ckpt.get("grad_norms", []), maxlen=1000)
        info = T.train_steps(model, ema, optimizer, replay, window, args.steps, progress, norms, arm_rng, device)
        T.reestimate_batch_norm(ema, replay, window, arm_rng, device)
        held = T.evaluate(ema, T.holdout_rows(holdout, np.random.default_rng(1)), device)
        path = args.out / f"lr_{lr:g}.bin"
        export_weights(ema, path)
        paths[lr] = path
        versus = match(path, base, args.out, args.pairs, args.visits, args.seed + 100)
        results[str(lr)] = {"train": info, "holdout": held, "vs_current_best": versus}
        print(f"lr {lr:g}: train policy CE {info['train_policy_ce']:.4f}, ownership CE {info['train_ownership_ce']:.4f}; "
              f"holdout KL {held['policy_kl']:.4f}, ownership {held['ownership_ce']:.4f}; "
              f"vs {base.name}: {versus['mean_margin_a']:+.2f} +/- {versus['standard_error']:.2f}", flush=True)

    if len(args.lrs) == 2:
        low, high = sorted(args.lrs)
        head = match(paths[low], paths[high], args.out, args.pairs, args.visits, args.seed + 200)
        results["head_to_head"] = {"a": low, "b": high, **head}
        print(f"lr {low:g} vs lr {high:g}: {head['mean_margin_a']:+.2f} +/- {head['standard_error']:.2f}", flush=True)
    (args.out / "result.json").write_text(json.dumps(results, indent=1) + "\n")
    print("learning-rate test finished", flush=True)


if __name__ == "__main__":
    main()
