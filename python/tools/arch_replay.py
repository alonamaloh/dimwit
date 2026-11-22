#!/usr/bin/env python
"""Trains a candidate architecture on an existing run's games, in their original order.

Every candidate sees the same data with the same recipe, and is scored on the same
held-out games from late in the run. The source run is only read.
"""
import argparse
import copy
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import train as T  # noqa: E402
from gonet.arch import VARIANTS, ArchNet, RMSNorm  # noqa: E402
from gonet.model import Config, Net  # noqa: E402


def param_groups(model):
    """Weight decay on weights only: not norms, biases, or the output layers."""
    outputs = {model.policy_out, model.ownership_out}
    decay, no_decay = [], []
    for module in model.modules():
        for name, param in module.named_parameters(recurse=False):
            if isinstance(module, (nn.BatchNorm2d, RMSNorm)) or name == "bias" or module in outputs:
                no_decay.append(param)
            else:
                decay.append(param)
    return [{"params": decay, "weight_decay": T.WEIGHT_DECAY},
            {"params": no_decay, "weight_decay": 0.0}]


def build(name):
    if name == "bn_conv2_b6":
        cfg = Config()
        macs = 9 * 21 * cfg.channels + cfg.blocks * 2 * 9 * cfg.channels ** 2
        return Net(cfg), macs
    cfg = VARIANTS[name]
    return ArchNet(cfg), cfg.trunk_macs()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "runs" / "main")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--first-gen", type=int, default=0, help="skip earlier, low-quality generations")
    parser.add_argument("--through", type=int, default=207)
    parser.add_argument("--holdout-from", type=int, default=150)
    parser.add_argument("--lr", type=float, default=T.LR)
    parser.add_argument("--min-rows", type=int, default=100_000)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=5)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    T.LR, T.LR_START = args.lr, args.lr / 10

    model, macs = build(args.variant)
    model = model.to(device)
    ema = copy.deepcopy(model)
    optimizer = torch.optim.SGD(param_groups(model), lr=T.LR_START, momentum=T.MOMENTUM, nesterov=True)
    parameters = sum(p.numel() for p in model.parameters())
    has_bn = any(isinstance(m, nn.BatchNorm2d) for m in model.modules())
    print(f"{args.variant}: {parameters:,} parameters, {macs:,} trunk MACs per point, lr {args.lr}", flush=True)

    # The same held-out games for every candidate, from late in the run.
    holdout_from = max(args.first_gen, min(args.holdout_from, max(0, args.through - 10)))
    held_parts = [T.load_generation(args.source / "data" / f"gen_{g:05d}", g, np.random.default_rng(g))[1]
                  for g in range(holdout_from, args.through + 1)]
    held = np.concatenate(held_parts)
    print(f"held-out positions: {len(held):,} from generations {holdout_from}-{args.through}", flush=True)

    replay = T.Replay(9, T.WINDOW_MAX)
    state = {"steps": 0, "samples_trained": 0}
    grad_norms = deque(maxlen=1000)
    rows_total = bucket = 0
    window = args.min_rows
    started = time.time()
    log = open(args.out / "progress.jsonl", "w")

    def evaluate(generation):
        if has_bn:
            T.reestimate_batch_norm(ema, replay, window, rng, device)
        result = T.evaluate(ema, held, device, limit=len(held))
        result.update(generation=generation, samples=state["samples_trained"],
                      minutes=(time.time() - started) / 60)
        log.write(json.dumps(result) + "\n")
        log.flush()
        print(f"gen {generation}: policy KL {result['policy_kl']:.4f}, ownership {result['ownership_ce']:.4f}, "
              f"score RMSE {result['score_rmse']:.3f}, {result['minutes']:.1f} min", flush=True)
        return result

    result = None
    for generation in range(args.first_gen, args.through + 1):
        rows, _ = T.load_generation(args.source / "data" / f"gen_{generation:05d}", generation, rng)
        replay.add(rows)
        rows_total += len(rows)
        bucket += T.TRAIN_SAMPLES_PER_ROW * len(rows)
        if rows_total < args.min_rows or bucket < T.BATCH:
            continue
        window = T.window_size(rows_total, args.min_rows)
        steps = bucket // T.BATCH
        bucket -= steps * T.BATCH
        info = T.train_steps(model, ema, optimizer, replay, window, steps, state, grad_norms, rng, device)
        if generation % args.eval_every == 0 and generation != args.through:
            evaluate(generation)
            model.train()
        if not np.isfinite(info["train_ownership_ce"]):
            sys.exit("training diverged")

    result = evaluate(args.through)
    summary = {"variant": args.variant, "parameters": parameters, "trunk_macs": macs, "lr": args.lr,
               "first_gen": args.first_gen, "through": args.through, "train_minutes": (time.time() - started) / 60,
               "clip_rate_last": info["clip_rate"], **result}
    (args.out / "result.json").write_text(json.dumps(summary, indent=1) + "\n")
    torch.save({"variant": args.variant, "ema": ema.state_dict(), "through": args.through}, args.out / "net.pt")
    print("finished", flush=True)


if __name__ == "__main__":
    main()
