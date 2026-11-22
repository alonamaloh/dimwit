#!/usr/bin/env python
"""Trains a win-probability head on a frozen network from an existing run's games.

Self-play maximizes score whatever the komi, so each position's final margin gives a
valid win label at any komi. A komi is sampled per position, centered on the one
we expect to play. The network's policy and ownership weights never change.
"""
import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import train as T  # noqa: E402
from gonet.model import Config, Net, export_weights  # noqa: E402
from gonet.win import WinHead, evaluate_win, export_with_win, sample_komi, win_target  # noqa: E402


def compact(rows):
    """Keeps only what the head needs."""
    margin = rows["ownership"].reshape(len(rows), -1).astype(np.int16).sum(1)
    return {"raw": np.array(rows["raw"]), "pass": rows["prev_pass"].astype(np.uint8),
            "margin": margin.astype(np.int16), "black": (rows["move_number"] % 2 == 0)}


def join(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def batch(data, index, komi, device):
    raw = torch.from_numpy(data["raw"][index]).to(device, non_blocking=True)
    for s, idx in enumerate(torch.arange(len(raw), device=device).chunk(8)):
        part = raw[idx]
        if s & 4:
            part = part.transpose(-1, -2)
        if s & 1:
            part = part.flip(-1)
        if s & 2:
            part = part.flip(-2)
        raw[idx] = part
    glob = torch.from_numpy(data["pass"][index].astype(np.float32)).to(device)[:, None]
    margin = torch.from_numpy(data["margin"][index].astype(np.float32)).to(device)
    black = torch.from_numpy(data["black"][index]).to(device)
    k = torch.from_numpy(komi).to(device)
    komi_for_mover = torch.where(black, k, -k)
    return raw, glob, komi_for_mover, win_target(margin, komi_for_mover)


def load_exact_net(checkpoint, weights, device):
    """The checkpoint's averaged weights, verified byte for byte against the exported network."""
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    net = Net(Config()).to(device)
    net.load_state_dict(ckpt["ema"])
    net.eval().requires_grad_(False)
    with tempfile.TemporaryDirectory() as tmp:
        check = Path(tmp) / "net.bin"
        export_weights(net, check)
        if check.read_bytes() != Path(weights).read_bytes():
            sys.exit(f"{checkpoint} does not match {weights}")
    return net


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "runs" / "main")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs" / "main" / "latest.pt")
    parser.add_argument("--weights", type=Path, default=ROOT / "runs" / "main" / "nets" / "net_00205.bin")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first-gen", type=int, default=10)
    parser.add_argument("--through", type=int, default=207)
    parser.add_argument("--holdout-from", type=int, default=150)
    parser.add_argument("--komi", type=float, default=7.0)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    net = load_exact_net(args.checkpoint, args.weights, device)
    before = {k: v.clone() for k, v in net.state_dict().items()}

    train_parts, held_parts = [], []
    for g in range(args.first_gen, args.through + 1):
        rows, held = T.load_generation(args.source / "data" / f"gen_{g:05d}", g, np.random.default_rng(g))
        train_parts.append(compact(rows))
        if g >= args.holdout_from and len(held):
            held_parts.append(np.array(held))
    train_data, held_rows = join(train_parts), np.concatenate(held_parts)
    del train_parts, held_parts
    count = len(train_data["margin"])
    print(f"{count:,} training and {len(held_rows):,} held-out positions", flush=True)

    head = WinHead(net.cfg.channels).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * (count // args.batch)
    warmup = min(200, steps // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(
        (s + 1) / max(warmup, 1), 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / max(steps, 1)))))

    started, step, running = time.time(), 0, 0.0
    for epoch in range(args.epochs):
        order = rng.permutation(count)
        for start in range(0, count - args.batch + 1, args.batch):
            # Unsorted: batch() picks each row's symmetry from its position in the batch.
            index = order[start:start + args.batch]
            raw, glob, k, target = batch(train_data, index, sample_komi(len(index), args.komi, rng), device)
            with torch.no_grad():
                z = net.trunk(raw, glob)
                _, ownership = net.outputs(z)
            loss = F.binary_cross_entropy_with_logits(head(z, ownership, raw, k), target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            running += loss.item()
            if step % 1000 == 0:
                print(f"step {step}/{steps}: train loss {running / 1000:.4f}, "
                      f"{(time.time() - started) / 60:.1f} min", flush=True)
                running = 0.0

    result = evaluate_win(net, head, held_rows, args.komi, device)
    if not all(torch.equal(before[k], v) for k, v in net.state_dict().items()):
        sys.exit("the frozen network changed")
    result.update(komi=args.komi, steps=step, minutes=(time.time() - started) / 60,
                  parameters=sum(p.numel() for p in head.parameters()), parent_unchanged=True)
    (args.out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    torch.save({"head": head.state_dict(), "komi": args.komi, "scale_c": result["scale_c"]},
               args.out / "win_head.pt")
    export_with_win(args.weights, head, result["scale_c"], args.out / "net.bin", args.komi)
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
