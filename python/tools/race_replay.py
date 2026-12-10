#!/usr/bin/env python
"""Redoes Halfwit's training on the games it played, optionally with the capturing-race input planes grafted on
(gonet/race.py; the user's experiment, 2026-12-10).

Mirrors python/mixed_ladder.py for a single-size run with no gates: the same starting network and optimizer
(--init), the same seed window (plan_load over --seed-run, surprise weights from the cached values the ladder used),
then for every generation in order its games with surprise weights from the network being trained, the recorded
number of steps on the recorded window, and the batch-norm re-estimate. Only the training is redone; the self-play
games are the run's. With --race 1 the race planes start at zero weight, so the network starts out unchanged.

Saves the weight average after each generation in --save-at to OUT/ema_NNNNN.pt (generation NNNNN's training done,
the equivalent of RUN/checkpoints/gen_NNNNN.pt) and logs a line per generation to OUT/replay.jsonl.

  python python/tools/race_replay.py --run runs/halfwit --seed-run 19:runs/halfwit_seed19b:133 \\
      --init runs/halfwit/init_from_mixed_gen123.pt --race 1 --through 10 --out runs/race_replay/race
"""
import argparse
import copy
import json
import shutil
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
import train as T  # noqa: E402
import mixed_ladder as M  # noqa: E402
from gonet.race import ENCODED  # noqa: E402


def widen(tensor):
    """Adds the race input channels, at zero, to a stem-shaped tensor [out, in, k, k] (they come last)."""
    return torch.cat([tensor, tensor.new_zeros(tensor.shape[0], ENCODED, *tensor.shape[2:])], 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--seed-run", required=True, help="SIZE:RUN:LAST, as the ladder was started with")
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--race", type=int, default=1)
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--save-at", default="0,1,2,3,4,5,6,7,8,9,10")
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--window", type=int, default=2_900_000)
    parser.add_argument("--surprise-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    run, out = args.run, args.out
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    torch.manual_seed(args.seed)
    T.LR = args.lr
    T.AMP_DTYPE = torch.bfloat16
    save_at = {int(g) for g in args.save_at.split(",") if g}

    n_str, seed_path, seed_last = args.seed_run.split(":")
    n = int(n_str)
    seed_runs = {n: (Path(seed_path), int(seed_last))}
    metrics = {}
    for line in open(run / "metrics.jsonl"):
        r = json.loads(line)
        metrics[r["generation"]] = r
    assert all(g in metrics for g in range(args.through + 1)), "a generation to replay has no record"

    init = torch.load(args.init, map_location="cpu", weights_only=False)
    variant = init["variant"] if "variant" in init else init["state"]["variant"]
    weights = dict(init.get("ema") or init["model"])
    saved_optimizer = copy.deepcopy(init["optimizer"]) if "optimizer" in init else None
    target = variant + "_race" if args.race else variant
    model = T.build_model(target).to(device)
    if args.race:
        stem_shape = tuple(weights["stem.weight"].shape)
        weights["stem.weight"] = widen(weights["stem.weight"])
    model.load_state_dict(weights)
    ema = copy.deepcopy(model)
    optimizer = torch.optim.SGD(T.param_groups(model), lr=args.lr, momentum=T.MOMENTUM, nesterov=True)
    if saved_optimizer is not None:
        if args.race:  # The parameters keep their order: only the stem weight's momentum buffer changes shape.
            order = [p for group in optimizer.param_groups for p in group["params"]]
            stem = next(i for i, p in enumerate(order) if p is model.stem.weight)
            entry = saved_optimizer["state"].get(stem)
            if entry is not None:
                assert tuple(entry["momentum_buffer"].shape) == stem_shape, "optimizer entry is not the stem's"
                entry["momentum_buffer"] = widen(entry["momentum_buffer"])
        optimizer.load_state_dict(saved_optimizer)
    for group in optimizer.param_groups:
        group["lr"] = args.lr
    grad_norms = deque(init.get("grad_norms", []), maxlen=1000)
    state = {"steps": 0, "samples_trained": 10 ** 9}  # As a new ladder run: past the warm-up.
    rng = np.random.default_rng(args.seed)

    # A private copy of the surprise cache: the seed rows get the weights the ladder gave them, and nothing this
    # replay computes reaches the live ladder's cache.
    cache = out / "surprise_cache"
    if not cache.exists():
        shutil.copytree(run / "surprise_cache", cache)

    replay = T.Replay(n, args.window, np.uint8)
    holdout = T.Replay(n, T.HOLDOUT_CAPACITY)
    begin = time.time()
    plan, count = M.plan_load(run, n, 0, seed_runs, args.window), 0
    for path, g in plan:  # Oldest first, as the ladder loads them.
        train_rows, held_rows = T.load_generation(path, g, rng)
        kl = T.cached_surprise(cache, path, ema, train_rows, device)
        replay.add(train_rows, T.next_visits(path, train_rows), T.surprise_weights(kl, args.surprise_weight))
        holdout.add(held_rows)
        count += len(train_rows)
        del train_rows, held_rows
    print(f"{n}x{n}: window {args.window:,}, loaded {count:,} rows from {len(plan)} generations "
          f"({time.time() - begin:.0f} s); {target}", flush=True)

    log = open(out / "replay.jsonl", "a")
    for g in range(args.through + 1):
        started = time.time()
        path = run / f"data{n}" / f"gen_{g:05d}"
        train_rows, held_rows = T.load_generation(path, g, rng)
        kl = T.policy_surprise(ema, train_rows, device)
        replay.add(train_rows, T.next_visits(path, train_rows), T.surprise_weights(kl, args.surprise_weight))
        holdout.add(held_rows)
        steps = metrics[g]["train"]["steps"]
        mixed = M.Mixed({n: replay}, {n: args.window}, {n: 1.0}, rng)
        record = {"generation": g, "target": target, "steps": steps}
        record["train"] = T.train_steps(model, ema, optimizer, mixed, None, steps, state, grad_norms, rng, device)
        T.reestimate_batch_norm(ema, mixed, None, rng, device)
        torch.cuda.empty_cache()
        record["holdout"] = T.evaluate(ema, T.holdout_rows(holdout, rng), device)
        record["minutes"] = (time.time() - started) / 60
        if g in save_at:
            torch.save({"variant": target, "ema": ema.state_dict(), "generation": g}, out / f"ema_{g:05d}.pt")
        log.write(json.dumps(record) + "\n")
        log.flush()
        h = record["holdout"]
        print(f"replay gen {g}: {steps} steps, holdout policy KL {h['policy_kl']:.4f}, ownership CE "
              f"{h['ownership_ce']:.4f}, score RMSE {h['score_rmse']:.2f}; {record['minutes']:.1f} min", flush=True)
        del train_rows, held_rows
    print("done", flush=True)


if __name__ == "__main__":
    main()
