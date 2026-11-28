#!/usr/bin/env python
"""Adds the training-only soft-policy head (KataGo's auxiliary soft policy target) to a stopped
ladder's network, keeping everything else.

The new head starts at PyTorch's default initialization; it feeds nothing at inference, so the
network plays exactly as before. The optimizer state is carried over by parameter name, since the
new parameters shift the optimizer's indexing. The previous state stays in latest_before_<variant>.pt.

  python python/tools/graft_soft.py --run runs/main
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import train as T  # noqa: E402
from gonet.arch import VARIANTS, ArchNet  # noqa: E402


def optimizer_order(model):
    """Parameter names in the order the ladder's optimizer holds them."""
    optimizer = torch.optim.SGD(T.param_groups(model), lr=T.LR_START, momentum=T.MOMENTUM, nesterov=True)
    names = {id(p): n for n, p in model.named_parameters()}
    return optimizer, [names[id(p)] for group in optimizer.param_groups for p in group["params"]]


@torch.no_grad()
def max_difference(a, b, raw):
    a.eval()
    b.eval()
    worst = 0.0
    for start in range(0, len(raw), 128):
        part = torch.from_numpy(np.ascontiguousarray(raw[start:start + 128]))
        glob = torch.zeros(len(part), 1)
        for x, y in zip(a(part, glob), b(part, glob)):
            worst = max(worst, (x - y).abs().max().item())
    return worst


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--positions", type=int, default=256)
    args = parser.parse_args()
    run = args.run
    if not (run / "STOP").exists():
        sys.exit(f"{run} has no STOP file, so the ladder may be running")
    if subprocess.run(["pgrep", "-f", f"[p]ython/train.py --run {run}"], capture_output=True).returncode == 0:
        sys.exit("the ladder is still running")

    ckpt = torch.load(run / "latest.pt", map_location="cpu", weights_only=False)
    state = ckpt["state"]
    variant = state["variant"]
    target = variant + "_soft"
    if VARIANTS[variant].soft_policy:
        sys.exit(f"{run} already trains a soft-policy head")
    if target not in VARIANTS:
        sys.exit(f"there is no variant {target}")
    backup = run / f"latest_before_{target}.pt"
    if backup.exists():
        sys.exit(f"{backup} already exists")

    old = ArchNet(VARIANTS[variant])
    old.load_state_dict(ckpt["ema"])
    _, old_names = optimizer_order(ArchNet(VARIANTS[variant]))
    model, ema = ArchNet(VARIANTS[target]), ArchNet(VARIANTS[target])
    for net, key in ((model, "model"), (ema, "ema")):
        missing, unexpected = net.load_state_dict(ckpt[key], strict=False)
        if unexpected or any(not m.startswith(("soft_out.", "soft_pass.")) for m in missing):
            sys.exit(f"unexpected parameters: missing {missing}, unexpected {unexpected}")

    optimizer, new_names = optimizer_order(model)
    saved = ckpt["optimizer"]
    old_state = {old_names[i]: v for i, v in saved["state"].items()}
    fresh = optimizer.state_dict()
    fresh["state"] = {j: old_state[n] for j, n in enumerate(new_names) if n in old_state}
    for group, old_group in zip(fresh["param_groups"], saved["param_groups"]):
        group.update({k: v for k, v in old_group.items() if k != "params"})
    optimizer.load_state_dict(fresh)
    carried = len(fresh["state"])
    print(f"optimizer state carried over for {carried} of {len(new_names)} parameters "
          f"({len(new_names) - len(old_names)} new)", flush=True)

    generation = state["generation"] - 1
    rows, _ = T.load_generation(run / "data" / f"gen_{generation:05d}", generation, np.random.default_rng(generation))
    difference = max_difference(old, ema, np.array(rows["raw"][: args.positions]))
    print(f"largest output difference on {args.positions} positions: {difference:.2e}", flush=True)
    if difference > 1e-5:
        sys.exit("the grafted network does not reproduce the original")

    shutil.copy2(run / "latest.pt", backup)
    state["variant"] = target
    T.save_state(run, model, ema, optimizer, state, ckpt.get("grad_norms", []))
    print(f"{run} now trains {target}; the previous state is in {backup.name}", flush=True)


if __name__ == "__main__":
    main()
