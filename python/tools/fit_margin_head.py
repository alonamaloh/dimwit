#!/usr/bin/env python
"""Adds the final-margin head to an exported network, so the engine can play with K > 0.

Ladder exports leave this head out. The policy, ownership and shared layers stay exactly as they
are in --weights. The head is the one the ladder trained, taken from --init, which must then hold
the same network. With --epochs, the head is also fine-tuned on the given generations. The output
stores the margin scale C, measured at --komi on held-out games from those generations.

  python python/tools/fit_margin_head.py --weights runs/main/nets/net_00353.bin \
      --variant swiglu_b14_h144_chain_reply_score --first-gen 317 --through 352 \
      --out runs/margin_head/net_00353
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "tools"))

import train as T  # noqa: E402
from aux_replay import evaluate_aux  # noqa: E402
from gonet.arch import VARIANTS, ArchNet, export_gated, load_gated  # noqa: E402
from gonet.targets import threshold_loss, win_value  # noqa: E402
from gonet.win import _slope  # noqa: E402

HEAD_PREFIXES = ("score_conv.", "score_hidden.", "score_out.")


def same_as_source(model, source):
    """True if exporting the network without the head reproduces the source file byte for byte."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "plain.bin"
        export_gated(model, path)
        return path.read_bytes() == Path(source).read_bytes()


@torch.no_grad()
def margin_scale(model, rows, komi, device):
    """C = 1 / (d win / d margin) for positions within 4 points of an even game."""
    xs, wins = [], []
    chunk = T.eval_chunk(rows)
    for start in range(0, len(rows), chunk):
        part = rows[start:start + chunk]
        raw, glob, _, _ = T.to_batch(np.array(part["raw"]), part["visits"], part["ownership"], part["prev_pass"],
                                     device, False)
        _, ownership, _, logits = model.training_outputs(model.trunk(raw, glob))
        black = torch.from_numpy(part["move_number"] % 2 == 0).to(device)
        k = torch.where(black, torch.full_like(ownership[:, 0], komi), torch.full_like(ownership[:, 0], -komi))
        xs.append(torch.tanh(ownership).sum(1) - k)
        wins.append(win_value(logits, k))
    x, win = torch.cat(xs), torch.cat(wins)
    near = x.abs() <= 4
    return 1 / _slope(x[near], win[near])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", default="swiglu_b8_h144_chain_reply_score")
    parser.add_argument("--init", type=Path, default=ROOT / "runs" / "main" / "latest.pt")
    parser.add_argument("--source", type=Path, default=ROOT / "runs" / "main")
    parser.add_argument("--first-gen", type=int, required=True)
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--epochs", type=float, default=0, help="fine-tuning; 0 keeps the ladder's head")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--komi", type=float, default=7)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    model = ArchNet(VARIANTS[args.variant]).to(device).eval()
    load_gated(model, args.weights)
    if not same_as_source(model, args.weights):
        sys.exit("the loaded network does not reproduce the source file")
    start = torch.load(args.init, map_location=device, weights_only=False)["ema"]
    if args.epochs == 0:
        source = ArchNet(VARIANTS[args.variant]).to(device).eval()
        source.load_state_dict(start)
        if not same_as_source(source, args.weights):
            sys.exit("--init holds a different network, so its head does not belong to --weights. "
                     "Pass the matching checkpoint, or fine-tune the head with --epochs.")
    model.load_state_dict({k: v for k, v in start.items() if k.startswith(HEAD_PREFIXES)}, strict=False)
    head = [p for name, p in model.named_parameters() if name.startswith(HEAD_PREFIXES)]
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith(HEAD_PREFIXES))

    train_parts, held_parts = [], []
    for generation in range(args.first_gen, args.through + 1):
        rows, held = T.load_generation(args.source / "data" / f"gen_{generation:05d}", generation,
                                       np.random.default_rng(generation))
        if args.epochs > 0:
            train_parts.append(rows)
        held_parts.append(held)
    total = sum(map(len, train_parts))
    if total:
        replay = T.Replay(held_parts[0]["raw"].shape[-1], total)
        for rows in train_parts:
            replay.add(rows)
    held = np.concatenate(held_parts)
    del train_parts, held_parts
    size = held["raw"].shape[-1]
    no_reply = np.zeros((len(held), size * size + 1), np.uint16)
    print(f"{total:,} training and {len(held):,} held-out positions", flush=True)

    before = evaluate_aux(model, held, no_reply, device)
    print(f"starting head: threshold loss {before['score_threshold_nll']:.4f}, "
          f"komi {args.komi:g} log loss {before['komi_7']['log_loss']:.4f}", flush=True)

    steps = int(args.epochs * total / T.BATCH)
    optimizer = torch.optim.Adam(head, lr=args.lr)
    started = time.time()
    running = 0.0
    for step in range(1, steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (step - 1) / steps)))
        raw, glob, _, own = T.to_batch(*replay.sample(T.BATCH, replay.size, rng), device, True)
        with torch.no_grad():
            z = model.trunk(raw, glob)
        logits = model.training_outputs(z)[3]
        loss = threshold_loss(logits, own.sum(1))
        if not torch.isfinite(loss):
            sys.exit(f"non-finite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        running += loss.item()
        if step % 1000 == 0:
            print(f"step {step}/{steps}: loss {running / 1000:.4f}, {(time.time() - started) / 60:.1f} min", flush=True)
            running = 0.0

    if not same_as_source(model, args.weights):
        sys.exit("training changed the frozen network")
    after = evaluate_aux(model, held, no_reply, device)
    scale = margin_scale(model, held, args.komi, device)
    export_gated(model, args.out / "net.bin", win_scale=scale, win_size=size)
    torch.save({"variant": args.variant, "ema": model.state_dict(), "through": args.through, "scale_c": scale},
               args.out / "net.pt")
    result = {"weights": str(args.weights), "first_gen": args.first_gen, "through": args.through, "steps": steps,
              "scale_c": scale, "start": before, "final": after}
    (args.out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"final head: threshold loss {after['score_threshold_nll']:.4f}, scale C {scale:.3f}", flush=True)
    for komi in (3, 5, 7, 9, 11):
        m = after[f"komi_{komi}"]
        print(f"komi {komi}: log loss {m['log_loss']:.4f} (margin only {m['margin_only_log_loss']:.4f}), "
              f"accuracy {m['accuracy']:.3f}, calibration error {m['calibration_error']:.4f}", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
