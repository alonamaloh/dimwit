#!/usr/bin/env python
"""Fine-tunes a network on an existing run's games, with or without the win head.

Both arms start from the same averaged weights and see the same positions, symmetries
and komi in the same order. The control optimizes policy and ownership. The win arm
adds the win loss and also trains the head, so comparing the two isolates the head.
"""
import argparse
import copy
import json
import math
import shutil
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import train as T  # noqa: E402
from gonet.model import Config, Net, export_weights  # noqa: E402
from gonet.win import WinHead, evaluate_win, export_with_win, sample_komi, win_target  # noqa: E402


class Rows:
    """Lets train.reestimate_batch_norm sample from a plain array of records."""

    def __init__(self, rows):
        self.rows = rows

    def sample(self, count, _window, rng):
        part = self.rows[rng.integers(0, len(self.rows), count)]
        return np.array(part["raw"]), part["visits"], part["ownership"], part["prev_pass"]


def learning_rate(step, total, start, final, warmup):
    if step < warmup:
        return start * (0.1 + 0.9 * step / warmup)
    t = (step - warmup) / max(total - warmup, 1)
    return final + (start - final) * 0.5 * (1 + math.cos(math.pi * t))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("control", "win"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--head", type=Path, help="win_head.pt from train_win_head.py, for the win arm")
    parser.add_argument("--source", type=Path, default=ROOT / "runs" / "main")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs" / "main" / "latest.pt")
    parser.add_argument("--first-gen", type=int, default=108)
    parser.add_argument("--through", type=int, default=207)
    parser.add_argument("--holdout-from", type=int, default=150)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--lr-final", type=float, default=0.001)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--win-weight", type=float, default=0.5)
    parser.add_argument("--komi", type=float, default=7.0)
    parser.add_argument("--seed", type=int, default=21)
    args = parser.parse_args()
    if args.arm == "win" and args.head is None:
        parser.error("the win arm needs --head")

    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = Net(Config()).to(device)
    model.load_state_dict(ckpt["ema"])  # The averaged weights are the network that plays.
    ema = copy.deepcopy(model)
    del ckpt

    head = ema_head = None
    if args.arm == "win":
        saved = torch.load(args.head, map_location=device, weights_only=False)
        head = WinHead(model.cfg.channels).to(device)
        head.load_state_dict(saved["head"])
        ema_head = copy.deepcopy(head)

    train_parts, held_parts = [], []
    for g in range(args.first_gen, args.through + 1):
        rows, held = T.load_generation(args.source / "data" / f"gen_{g:05d}", g, np.random.default_rng(g))
        train_parts.append(rows)
        if g >= args.holdout_from and len(held):
            held_parts.append(held)
    train_rows, held_rows = np.concatenate(train_parts), np.concatenate(held_parts)
    del train_parts, held_parts
    count = len(train_rows)
    steps = args.epochs * (count // T.BATCH)
    print(f"{args.arm}: {count:,} training and {len(held_rows):,} held-out positions, {steps:,} steps", flush=True)

    start_metrics = T.evaluate(model, held_rows, device, limit=len(held_rows))
    print("starting network:", json.dumps(start_metrics), flush=True)

    groups = T.param_groups(model)
    params = list(model.parameters())
    if head is not None:
        # One optimizer for everything. As elsewhere, output layers and biases get no weight decay.
        hidden, out = head.layers[0], head.layers[2]
        groups += [{"params": [hidden.weight], "weight_decay": T.WEIGHT_DECAY},
                   {"params": [hidden.bias, out.weight, out.bias], "weight_decay": 0.0}]
        params += list(head.parameters())
    optimizer = torch.optim.SGD(groups, lr=args.lr, momentum=T.MOMENTUM, nesterov=True)
    order_rng, komi_rng = np.random.default_rng(args.seed), np.random.default_rng(args.seed + 1)
    grad_norms = deque(maxlen=1000)
    totals = np.zeros(3)
    step, started = 0, time.time()
    model.train()
    for _ in range(args.epochs):
        order = order_rng.permutation(count)
        for begin in range(0, count - T.BATCH + 1, T.BATCH):
            # Unsorted: to_batch picks each row's symmetry from its position in the batch.
            part = train_rows[order[begin:begin + T.BATCH]]
            komi = sample_komi(T.BATCH, args.komi, komi_rng)  # Drawn in both arms, so the streams match.
            lr = learning_rate(step, steps, args.lr, args.lr_final, args.warmup)
            for group in optimizer.param_groups:
                group["lr"] = lr

            raw, glob, policy, own = T.to_batch(np.array(part["raw"]), part["visits"], part["ownership"],
                                                part["prev_pass"], device, True)
            z = model.trunk(raw, glob)
            policy_logits, own_logits = model.outputs(z)
            policy_ce, own_ce = T.losses(policy_logits, own_logits, policy, own)
            loss = policy_ce + T.OWNERSHIP_WEIGHT * own_ce
            win_loss = torch.zeros(())
            if head is not None:
                black = torch.from_numpy(part["move_number"] % 2 == 0).to(device)
                k = torch.from_numpy(komi).to(device)
                k = torch.where(black, k, -k)
                # The ownership output stays trained by its own loss alone.
                logit = head(z, own_logits.detach(), raw, k)
                win_loss = F.binary_cross_entropy_with_logits(logit, win_target(own.sum(1), k))
                loss = loss + args.win_weight * win_loss
            if not torch.isfinite(loss):
                sys.exit(f"non-finite loss at step {step}")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            limit = 4 * float(np.median(grad_norms)) if len(grad_norms) >= 100 else float("inf")
            grad_norms.append(float(nn.utils.clip_grad_norm_(params, limit)))
            optimizer.step()
            T.update_ema(ema, model, step)
            if head is not None:
                T.update_ema(ema_head, head, step)

            step += 1
            totals += (policy_ce.item(), own_ce.item(), win_loss.item())
            if step % 2000 == 0:
                mean = totals / 2000
                print(f"step {step}/{steps}: policy {mean[0]:.4f}, ownership {mean[1]:.4f}, win {mean[2]:.4f}, "
                      f"lr {lr:.4f}, {(time.time() - started) / 60:.1f} min", flush=True)
                totals[:] = 0

    # The same batches re-estimate batch norm in both arms.
    T.reestimate_batch_norm(ema, Rows(train_rows), None, np.random.default_rng(args.seed + 2), device)
    final = T.evaluate(ema, held_rows, device, limit=len(held_rows))
    result = {"arm": args.arm, "start": start_metrics, "final": final, "steps": step,
              "minutes": (time.time() - started) / 60, "args": {k: str(v) for k, v in vars(args).items()}}

    plain = args.out / "net_plain.bin"
    export_weights(ema, plain)
    if ema_head is not None:
        result["win"] = evaluate_win(ema, ema_head, held_rows, args.komi, device)
        export_with_win(plain, ema_head, result["win"]["scale_c"], args.out / "net.bin", args.komi)
        torch.save({"head": ema_head.state_dict(), "komi": args.komi, "scale_c": result["win"]["scale_c"]},
                   args.out / "win_head.pt")
    else:
        shutil.copyfile(plain, args.out / "net.bin")
    torch.save({"ema": ema.state_dict()}, args.out / "net.pt")
    (args.out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
