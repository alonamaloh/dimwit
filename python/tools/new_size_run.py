#!/usr/bin/env python
"""Starts a ladder on another board size from a trained network. The source run is only read.

The weights carry over unchanged (the network works at any size), except that the score head grows
to margins of +-361. Each old margin keeps its logit. Beyond the old range, a logit continues from
the nearest edge and falls by --edge-decay per point, so the head starts smooth, not random. The
optimizer starts fresh, with the ladder's learning-rate warm-up. The run starts at generation 0 and
counts as trained, so self-play uses full-strength searches at once.

  python python/tools/new_size_run.py --source runs/main/latest.pt --size 13 --run runs/main13
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import train as T  # noqa: E402
from gonet.arch import VARIANTS, ArchNet  # noqa: E402

TRAINED_VERSION = 5  # train.py's visits_for() ramps the searches up below this network version.


def grow_score_head(weights, old_margin, new_margin, decay):
    """The state dict with score_out grown from +-old_margin to +-new_margin."""
    weights, extra = dict(weights), new_margin - old_margin
    w, b = weights["score_out.weight"], weights["score_out.bias"]
    if extra < 0 or len(b) != 2 * old_margin + 1:
        raise ValueError(f"cannot grow a score head of {len(b)} margins to +-{new_margin}")
    ramp = decay * torch.arange(1, extra + 1, dtype=b.dtype)  # By distance from the old edge.
    weights["score_out.weight"] = torch.cat([w[:1].expand(extra, -1), w, w[-1:].expand(extra, -1)]).clone()
    weights["score_out.bias"] = torch.cat([b[0] - ramp.flip(0), b, b[-1] - ramp])
    return weights


@torch.no_grad()
def check(old, new, size, count=64):
    """Policy and ownership must be identical, and the old margins' logits unchanged."""
    rng = np.random.default_rng(1)
    raw = np.zeros((count, 5, size, size), np.int16)
    raw[:, 0] = rng.choice(3, (count, size, size), p=(0.5, 0.25, 0.25))
    raw[:, 1:3] = rng.integers(1, 5, (count, 2, size, size)) * (raw[:, :1] > 0)
    raw = torch.from_numpy(raw)
    glob = torch.from_numpy(rng.integers(0, 2, (count, 1)).astype(np.float32))
    a, b = (m.training_outputs(m.trunk(raw, glob), soft=True) for m in (old, new))
    extra = (b[3].shape[1] - a[3].shape[1]) // 2
    pairs = {"policy": (a[0], b[0]), "ownership": (a[1], b[1]), "reply": (a[2], b[2]),
             "score": (a[3], b[3][:, extra:b[3].shape[1] - extra]), "soft policy": (a[4], b[4])}
    worst = {name: (x - y).abs().max().item() for name, (x, y) in pairs.items()}
    print(f"{size}x{size} largest differences:", ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
    if max(worst.values()) > 1e-4:
        sys.exit("the new network does not reproduce the source")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="a ladder's latest.pt")
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--run", type=Path, required=True, help="a new folder")
    parser.add_argument("--edge-decay", type=float, default=0.05)
    args = parser.parse_args()
    if args.run.exists():
        sys.exit(f"{args.run} already exists")

    ckpt = torch.load(args.source, map_location="cpu", weights_only=False)
    old_variant = ckpt["state"]["variant"]
    variant = old_variant + "_m361"
    if variant not in VARIANTS:
        sys.exit(f"there is no variant {variant}")
    old_cfg, cfg = VARIANTS[old_variant], VARIANTS[variant]
    weights = grow_score_head(ckpt["ema"], old_cfg.max_margin, cfg.max_margin, args.edge_decay)
    old = ArchNet(old_cfg).eval()
    old.load_state_dict(ckpt["ema"])
    model, ema = ArchNet(cfg), ArchNet(cfg)
    model.load_state_dict(weights)
    ema.load_state_dict(weights)
    ema.eval()
    for size in sorted({9, args.size}):
        check(old, ema, size)

    (args.run / "nets").mkdir(parents=True)
    (args.run / "data").mkdir()
    best = args.run / "nets" / "net_00000.bin"
    T.export_net(ema, best)
    optimizer = torch.optim.SGD(T.param_groups(model), lr=T.LR_START, momentum=T.MOMENTUM, nesterov=True)
    state = {"size": args.size, "generation": 0, "net_version": TRAINED_VERSION, "candidate": 0,
             "best": str(best), "best_history": [str(best)], "rows_total": 0, "bucket": 0, "steps": 0,
             "samples_trained": 0, "rating_points": 0.0, "variant": variant,
             "source": f"{args.source}, before its generation {ckpt['state']['generation']}"}
    T.save_state(args.run, model, ema, optimizer, state)
    print(f"{args.run}: {args.size}x{args.size}, {variant}, from {state['source']}")


if __name__ == "__main__":
    main()
