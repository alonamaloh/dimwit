#!/usr/bin/env python
"""Trains one network on saved ladder games of several board sizes (the user's plan, 2026-12-04).

Every training position of the chosen generations is loaded once (the ladder's rows: full searches of finished
games, at most 64 per game, its 5% of held-out games kept apart), with the next position's search for the reply
head. Each step samples one board size, with the given shares, then a batch of that size uniformly at random,
with random symmetries; the losses, clipping and weight averaging are the ladder's own (train.train_steps). The
learning rate follows a cosine from --lr to --lr-min over the run, without warm-up when starting from --init.

  python python/tools/mixed_train.py --out runs/mixed_c192 --init runs/replay13_c192/checkpoint.pt \\
      --data runs/main13:13:172:271:0.5 --data runs/main:9:730:929:0.5 --samples-per-row 4

Resumes from OUT/checkpoint.pt. Every --eval-every steps: held-out losses per size, a checkpoint, and exports
OUT/net{N}_{steps}.bin per size (with the final-margin head, C measured on that size's held-out rows).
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
import train as T  # noqa: E402

KOMI = {9: 7.0, 13: 7.5, 19: 7.5}
HELD_MAX = 30000  # Held-out rows kept per size, for losses and the win scale.


class SizeData:
    """All rows of one board size; stones, liberties, chain size and ko fit in uint8 (values below 256)."""

    def __init__(self, run, n, first, last, share, rng):
        fields = {"raw": [], "visits": [], "ownership": [], "prev_pass": [], "reply": []}
        held_parts = []
        for g in range(first, last + 1):
            path = Path(run) / "data" / f"gen_{g:05d}"
            if not path.exists():
                continue
            rows, held = T.load_generation(path, g, rng)
            assert rows["raw"].max() < 256 and rows["raw"].min() >= 0
            fields["raw"].append(rows["raw"].astype(np.uint8))
            for k in ("visits", "ownership", "prev_pass"):
                fields[k].append(rows[k].copy())
            fields["reply"].append(T.next_visits(path, rows))
            held_parts.append(held)
            del rows
        # One field at a time, so the peak is the compact data plus one field, not two copies of everything.
        for k in list(fields):
            setattr(self, k, np.concatenate(fields.pop(k)))
        self.n, self.share, self.count = n, share, len(self.raw)
        held = np.concatenate(held_parts)
        self.held = held[rng.permutation(len(held))[:HELD_MAX]]  # A random sample, not the oldest games.

    def sample_with_reply(self, count, rng):
        i = rng.integers(0, self.count, count)
        return (self.raw[i].astype(np.int16), self.visits[i], self.ownership[i], self.prev_pass[i], self.reply[i])


class Mixed:
    """Stands in for the replay buffer in train_steps: each call picks one size by its share."""

    def __init__(self, sizes, rng):
        self.sizes, self.rng = sizes, rng
        shares = np.array([s.share for s in sizes], np.float64)
        self.p = shares / shares.sum()

    def sample_with_reply(self, count, window, rng):
        return self.sizes[self.rng.choice(len(self.sizes), p=self.p)].sample_with_reply(count, rng)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--init", type=Path, required=True, help="checkpoint with 'variant' and 'ema' (or 'model')")
    parser.add_argument("--data", action="append", required=True, help="RUN:SIZE:FIRST:LAST:SHARE")
    parser.add_argument("--samples-per-row", type=float, default=4.0)
    parser.add_argument("--lr", type=float, default=0.0125)
    parser.add_argument("--lr-min", type=float, default=0.001)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (tests)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--held-max", type=int, default=HELD_MAX)
    parser.add_argument("--bf16", action="store_true", help="bfloat16 autocast for the forward pass (as loop_replay.py)")
    args = parser.parse_args()
    globals()["HELD_MAX"] = args.held_max
    if args.bf16:
        T.AMP_DTYPE = torch.bfloat16  # Halves the activations; a 192-channel net at batch 512 needs it on 16 GB.
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed)

    begin = time.time()
    sizes = []
    for spec in args.data:
        run, n, first, last, share = spec.split(":")
        sizes.append(SizeData(run, int(n), int(first), int(last), float(share), rng))
        print(f"loaded {n}x{n} generations {first}-{last}: {sizes[-1].count:,} rows, {len(sizes[-1].held):,} held out"
              f" ({time.time() - begin:.0f} s)", flush=True)
    total_rows = sum(s.count for s in sizes)
    total_steps = int(args.samples_per_row * total_rows / T.BATCH)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)

    ckpt_path = args.out / "checkpoint.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        variant = ckpt["variant"]
    else:
        ckpt = None
        variant = torch.load(args.init, map_location="cpu", weights_only=False)["variant"]
    model = T.build_model(variant).to(device)
    ema = copy.deepcopy(model)
    optimizer = torch.optim.SGD(T.param_groups(model), lr=args.lr, momentum=T.MOMENTUM, nesterov=True)
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        state, grad_norms, log = ckpt["state"], deque(ckpt["grad_norms"], maxlen=1000), ckpt["log"]
        print(f"resuming at step {state['steps']:,} of {total_steps:,}", flush=True)
    else:
        init = torch.load(args.init, map_location="cpu", weights_only=False)
        weights = init.get("ema") or init["model"]
        model.load_state_dict(weights)
        ema.load_state_dict(weights)
        # samples_trained far past the warm-up, so train_steps uses T.LR as set below.
        state, grad_norms, log = {"steps": 0, "samples_trained": 10 ** 9}, deque(init.get("grad_norms", []), maxlen=1000), []
    state["total_steps"] = total_steps
    mixed = Mixed(sizes, rng)
    print(f"{variant}: {total_rows:,} rows, {total_steps:,} steps of {T.BATCH}; shares "
          + ", ".join(f"{s.n}x{s.n} {p:.2f}" for s, p in zip(sizes, mixed.p)), flush=True)

    def save():
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save({"variant": variant, "model": model.state_dict(), "ema": ema.state_dict(),
                    "optimizer": optimizer.state_dict(), "state": state, "grad_norms": list(grad_norms), "log": log,
                    "args": vars(args) | {"out": str(args.out), "init": str(args.init)}}, tmp)
        tmp.replace(ckpt_path)

    def evaluate_and_export():
        record = {"steps": state["steps"], "minutes": round((time.time() - begin) / 60, 1)}
        ema.eval()
        for s in sizes:
            record[f"held{s.n}"] = T.evaluate(ema, s.held, device)
            scale = T.export_scale(ema, [s.held], KOMI[s.n], device)
            T.export_net(ema, args.out / f"net{s.n}_{state['steps']:06d}.bin", scale, s.n)
            record[f"win_scale{s.n}"] = scale
        log.append(record)
        (args.out / "log.jsonl").open("a").write(json.dumps(record) + "\n")
        print("eval", json.dumps(record), flush=True)

    while state["steps"] < total_steps:
        chunk = min(1000, total_steps - state["steps"])
        T.LR = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * state["steps"] / total_steps))
        t0 = time.time()
        info = T.train_steps(model, ema, optimizer, mixed, None, chunk, state, grad_norms, rng, device)
        print(f"step {state['steps']:,}/{total_steps:,} lr {T.LR:.5f} policy CE {info['train_policy_ce']:.3f} "
              f"ownership CE {info['train_ownership_ce']:.4f} clip {info['clip_rate']:.3f} "
              f"{(time.time() - t0) / chunk:.3f} s/step", flush=True)
        if state["steps"] % args.eval_every == 0 or state["steps"] >= total_steps:
            evaluate_and_export()
            save()
    print(f"done in {(time.time() - begin) / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
