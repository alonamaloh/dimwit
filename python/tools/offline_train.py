#!/usr/bin/env python
"""Trains a network from scratch on a dataset from build_dataset.py, over several passes.

Each pass visits every training row once, in a new random order, with random symmetries. The
learning rate warms up, then follows a cosine from --lr down to --lr-min over the whole run.
The losses, gradient clipping and weight averaging are the ladder's own (train.train_steps).
Held-out rows from the newest generations are evaluated after every quarter pass. Training
resumes from checkpoint.pt if one exists. The result is a net.pt that switch_ladder_net.py
accepts, and an exported net.bin.

  python python/tools/offline_train.py --data runs/dataset_g150_430 \\
      --variant swiglu_b14_c192_h288_chain_reply_score --epochs 4 --out runs/offline/c192
"""
import argparse
import copy
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "tools"))

import train as T  # noqa: E402
from aux_replay import evaluate_aux  # noqa: E402
from build_dataset import open_dataset  # noqa: E402

ROW_DTYPE = np.dtype([("raw", "<i2", (4, 9, 9)), ("visits", "<u2", (82,)), ("ownership", "i1", (9, 9)),
                      ("prev_pass", "u1"), ("move_number", "<u2")])


class EpochSampler:
    """Stands in for the replay buffer in train_steps: hands out rows in a shuffled order."""

    def __init__(self, arrays, count, seed):
        self.arrays, self.count, self.seed = arrays, count, seed
        self.epoch, self.position, self.order = -1, count, None

    def next_epoch(self):
        self.epoch += 1
        self.order = np.random.default_rng(self.seed + self.epoch).permutation(self.count)
        self.position = 0

    def take(self, count):
        if self.position + count > self.count:
            self.next_epoch()
        index = np.sort(self.order[self.position:self.position + count])
        self.position += count
        a = self.arrays
        return a["raw"][index], a["visits"][index], a["ownership"][index], a["prev_pass"][index], a["reply"][index]

    def sample_with_reply(self, count, window, rng):
        return self.take(count)


def held_out(folder, generations):
    """Held-out rows of the newest `generations` generations, as the record arrays evaluate() expects."""
    count, a = open_dataset(folder)
    newest = int(a["generation"][count - 1])
    keep = np.flatnonzero(np.asarray(a["generation"]) > newest - generations)
    rows = np.zeros(len(keep), ROW_DTYPE)
    for name in ROW_DTYPE.names:
        rows[name] = a[name][keep]
    return rows, np.asarray(a["reply"][keep]), newest


def learning_rate(step, total, peak, low, warmup):
    if step < warmup:
        return T.LR_START + (peak - T.LR_START) * step / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return low + (peak - low) * 0.5 * (1 + math.cos(math.pi * progress))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="folder from build_dataset.py")
    parser.add_argument("--variant", required=True)
    parser.add_argument("--epochs", type=float, default=4)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--lr-min", type=float, default=0.002)
    parser.add_argument("--warmup-steps", type=int, default=2000)
    parser.add_argument("--eval-gens", type=int, default=10)
    parser.add_argument("--evals-per-epoch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    torch.manual_seed(args.seed)

    count, arrays = open_dataset(args.data / "train")
    held, held_reply, newest = held_out(args.data / "held", args.eval_gens)
    total = int(args.epochs * count) // T.BATCH
    chunk = max(1, count // T.BATCH // args.evals_per_epoch)
    print(f"{args.variant}: {count:,} training rows through generation {newest}, {len(held):,} held-out rows, "
          f"{total:,} steps ({args.epochs:g} passes)", flush=True)

    model = T.build_model(args.variant).to(device)
    ema = copy.deepcopy(model)
    optimizer = torch.optim.SGD(T.param_groups(model), lr=T.LR_START, momentum=T.MOMENTUM, nesterov=True)
    grad_norms = deque(maxlen=1000)
    state = {"steps": 0, "samples_trained": 0}
    sampler = EpochSampler(arrays, count, args.seed)
    log = []
    checkpoint = args.out / "checkpoint.pt"
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        optimizer.load_state_dict(saved["optimizer"])
        state, log = saved["state"], saved["log"]
        grad_norms.extend(saved["grad_norms"])
        sampler.epoch, sampler.position = saved["epoch"], saved["position"]
        sampler.order = np.random.default_rng(args.seed + sampler.epoch).permutation(count)
        print(f"resumed at step {state['steps']:,}", flush=True)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters", flush=True)

    train_rng = np.random.default_rng(args.seed + 1000)
    started = time.time()
    while state["steps"] < total:
        steps = min(chunk, total - state["steps"])
        info = None
        for start in range(0, steps, 100):
            lr = learning_rate(state["steps"], total, args.lr, args.lr_min, args.warmup_steps)
            T.LR = T.LR_START = lr  # train_steps reads these each step.
            info = T.train_steps(model, ema, optimizer, sampler, 0, min(100, steps - start), state, grad_norms,
                                 train_rng, device)
        result = T.evaluate(ema, held, device, limit=len(held))
        result.update(evaluate_aux(ema, held, held_reply, device))
        entry = {"step": state["steps"], "passes": state["steps"] * T.BATCH / count, "lr": lr,
                 "minutes": (time.time() - started) / 60, **info,
                 **{k: v for k, v in result.items() if not isinstance(v, dict)}}
        log.append(entry)
        print(f"pass {entry['passes']:.2f}: lr {lr:.4f}, policy KL {result['policy_kl']:.4f}, "
              f"ownership {result['ownership_ce']:.4f}, score RMSE {result['score_rmse']:.3f}, "
              f"reply KL {result.get('reply_kl', float('nan')):.4f}, clip {info['clip_rate']:.3f}, "
              f"{entry['minutes']:.1f} min", flush=True)
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                    "state": state, "log": log, "grad_norms": list(grad_norms), "epoch": sampler.epoch,
                    "position": sampler.position}, checkpoint.with_suffix(".tmp"))
        checkpoint.with_suffix(".tmp").replace(checkpoint)

    final = T.evaluate(ema, held, device, limit=len(held))
    final.update(evaluate_aux(ema, held, held_reply, device))
    torch.save({"variant": args.variant, "ema": ema.state_dict(), "through": newest}, args.out / "net.pt")
    T.export_net(ema, args.out / "net.bin")
    (args.out / "result.json").write_text(json.dumps(
        {"variant": args.variant, "data": str(args.data), "rows": count, "through": newest,
         "epochs": args.epochs, "lr": args.lr, "lr_min": args.lr_min,
         "parameters": sum(p.numel() for p in model.parameters()), "final": final, "log": log},
        indent=1) + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
