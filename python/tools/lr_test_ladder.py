#!/usr/bin/env python
"""Tests learning rates for a running ladder, including its current network variant (13x13 and up).

Every arm starts from the same saved checkpoint, trains the same number of steps on the same batches
from the ladder's current replay window (weighted the way the ladder weights it), and is exported
the way the ladder exports a candidate. Then the arms play one head-to-head match with the ladder's
match settings. The source run is only read; stop its trainer first so latest.pt is not being
written (and so the GPU is free).

  python3 python/tools/lr_test_ladder.py --source runs/main13 --out runs/main13/lr_test \\
      --lrs 0.0125 0.004 --steps 3830 --pairs 800
"""
import argparse
import copy
import json
import shutil
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import train as T  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lrs", type=float, nargs=2, default=[0.0125, 0.004])
    parser.add_argument("--steps", type=int, default=3830, help="about ten generations of the 13x13 ladder")
    parser.add_argument("--min-rows", type=int, default=100_000)
    parser.add_argument("--surprise-weight", type=float, default=0.5)
    parser.add_argument("--win-komi", type=float, default=7.0)
    parser.add_argument("--pairs", type=int, default=800)
    parser.add_argument("--visits", type=int, default=100)
    parser.add_argument("--exploration", type=float, default=3.5)
    parser.add_argument("--policy-temperature", type=float, default=1.4)
    parser.add_argument("--uniform-prior", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=21)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    shutil.copy(args.source / "latest.pt", args.out / "start.pt")  # The exact starting point, kept.
    ckpt = torch.load(args.out / "start.pt", map_location=device, weights_only=False)
    state = ckpt["state"]
    size, variant = state["size"], state.get("variant")

    # The replay window as the ladder rebuilds it after a restart, surprise weights included.
    base_ema = T.build_model(variant).to(device)
    base_ema.load_state_dict(ckpt["ema"])
    weigh = None
    if args.surprise_weight > 0:
        def weigh(rows):
            return T.surprise_weights(T.policy_surprise(base_ema, rows, device), args.surprise_weight)
    replay = T.Replay(size, T.WINDOW_MAX)
    holdout = T.Replay(size, T.HOLDOUT_CAPACITY)
    rows = T.reload_replay(args.source, replay, holdout, state, args.min_rows, np.random.default_rng(args.seed), weigh)
    window = T.window_size(state["rows_total"], args.min_rows)
    recent_held = deque(maxlen=T.SCALE_GENERATIONS)
    for generation in range(max(0, state["generation"] - T.SCALE_GENERATIONS), state["generation"]):
        path = args.source / "data" / f"gen_{generation:05d}"
        if path.exists():
            recent_held.append(T.load_generation(path, generation, np.random.default_rng(generation))[1])
    print(f"checkpoint at generation {state['generation']} (best {Path(state['best']).name}); {rows:,} rows "
          f"reloaded, window {window:,}; {args.steps} steps per arm", flush=True)

    results, paths = {"start_generation": state["generation"], "steps": args.steps, "window": window}, {}
    for lr in args.lrs:
        torch.manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)  # The same batches for every arm.
        model = T.build_model(variant).to(device)
        ema = copy.deepcopy(model)
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        optimizer = torch.optim.SGD(T.param_groups(model), lr=lr, momentum=T.MOMENTUM, nesterov=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        T.LR = lr  # train_steps reads it each step (past warm-up, it is the rate used).
        progress = {"steps": state["steps"], "samples_trained": state["samples_trained"]}
        norms = deque(ckpt.get("grad_norms", []), maxlen=1000)
        info = T.train_steps(model, ema, optimizer, replay, window, args.steps, progress, norms, rng, device)
        T.reestimate_batch_norm(ema, replay, window, rng, device)
        held = T.evaluate(ema, T.holdout_rows(holdout, np.random.default_rng(1)), device)
        path = args.out / f"lr_{lr:g}.bin"
        scale = T.export_scale(ema, recent_held, args.win_komi, device)
        T.export_net(ema, path, scale, size)
        paths[lr] = path
        results[f"lr_{lr:g}"] = {"train": info, "holdout": held, "win_scale": scale}
        print(f"lr {lr:g}: train policy CE {info['train_policy_ce']:.4f}; holdout {json.dumps(held)}", flush=True)
        del model, ema, optimizer
        torch.cuda.empty_cache()

    low, high = sorted(args.lrs)
    match_args = SimpleNamespace(size=size, match_visits=args.visits, exploration=args.exploration,
                                 policy_temperature=args.policy_temperature, uniform_prior=args.uniform_prior)
    head = T.play_match(args.out, paths[low], paths[high], match_args, args.seed * 1000 + 7, args.pairs, progress=100)
    results["head_to_head"] = {"a": low, "b": high, **head}
    print(f"lr {low:g} vs lr {high:g}: {head['mean_margin_a']:+.2f} +/- {head['standard_error']:.2f} points, "
          f"{head['wins_a']}-{head['wins_b']}-{head['draws']}", flush=True)
    (args.out / "result.json").write_text(json.dumps(results, indent=1) + "\n")
    print("learning-rate test finished", flush=True)


if __name__ == "__main__":
    main()
