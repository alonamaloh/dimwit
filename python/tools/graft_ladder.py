#!/usr/bin/env python
"""Grafts the ladder plane onto a stopped ladder's network, keeping everything else.

The stem gets five more input planes, the one-hot ladder codes of gonet.ladder, with zero
weights. The network, its weight average and its optimizer state are otherwise unchanged, so it
plays exactly as before; the ladder's normal training then learns to use the new planes. The
engine in build/ must be rebuilt with ladder support before the ladder resumes. The previous
state stays in latest_before_<variant>.pt.

  python python/tools/graft_ladder.py --run runs/main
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
from gonet.ladder import CODES, ladder_codes  # noqa: E402


def widen(tensor):
    """Adds CODES zero input channels to a stem-shaped tensor [out, in, k, k]."""
    return torch.cat([tensor, tensor.new_zeros(tensor.shape[0], CODES, *tensor.shape[2:])], 1)


def grafted(state_dict):
    out = dict(state_dict)
    out["stem.weight"] = widen(out["stem.weight"])
    return out


@torch.no_grad()
def max_difference(a, b, raw, device):
    a, b = a.to(device).eval(), b.to(device).eval()
    worst = 0.0
    for start in range(0, len(raw), 256):
        part = torch.from_numpy(np.ascontiguousarray(raw[start:start + 256])).to(device)
        glob = torch.zeros(len(part), 1, device=device)
        pa, oa = a(part, glob)
        pb, ob = b(part, glob)
        worst = max(worst, (pa - pb).abs().max().item(), (oa - ob).abs().max().item())
    return worst


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--positions", type=int, default=256, help="positions for the unchanged-output check")
    args = parser.parse_args()
    run = args.run
    if not (run / "STOP").exists():
        sys.exit(f"{run} has no STOP file, so the ladder may be running")
    if subprocess.run(["pgrep", "-f", f"[p]ython/train.py --run {run}"], capture_output=True).returncode == 0:
        sys.exit("the ladder is still running")

    ckpt = torch.load(run / "latest.pt", map_location="cpu", weights_only=False)
    state = ckpt["state"]
    variant = state["variant"]
    target = variant + "_ladder"
    if variant.endswith("_ladder"):
        sys.exit(f"{run} already uses {variant}")
    if target not in VARIANTS:
        sys.exit(f"there is no variant {target}")
    backup = run / f"latest_before_{target}.pt"
    if backup.exists():
        sys.exit(f"{backup} already exists")

    old = ArchNet(VARIANTS[variant])
    old.load_state_dict(ckpt["ema"])
    model = ArchNet(VARIANTS[target])
    model.load_state_dict(grafted(ckpt["model"]))
    ema = ArchNet(VARIANTS[target])
    ema.load_state_dict(grafted(ckpt["ema"]))

    # The parameters keep their order, so only the stem weight's momentum buffer changes shape.
    optimizer = torch.optim.SGD(T.param_groups(model), lr=T.LR_START, momentum=T.MOMENTUM, nesterov=True)
    order = [p for group in optimizer.param_groups for p in group["params"]]
    stem = next(i for i, p in enumerate(order) if p is model.stem.weight)
    saved = ckpt["optimizer"]
    buffer = saved["state"][stem]["momentum_buffer"]
    if tuple(buffer.shape) != tuple(ckpt["model"]["stem.weight"].shape):
        sys.exit(f"optimizer entry {stem} is not the stem's momentum buffer ({tuple(buffer.shape)})")
    saved["state"][stem]["momentum_buffer"] = widen(buffer)
    optimizer.load_state_dict(saved)

    generation = state["generation"] - 1
    rows, _ = T.load_generation(run / "data" / f"gen_{generation:05d}", generation,
                                np.random.default_rng(generation))
    raw = np.array(rows["raw"][: args.positions])
    marked = int((ladder_codes(raw) > 0).sum())
    # On the CPU in float32 the zero weights give identical outputs; GPU TF32 kernels would not.
    difference = max_difference(old, ema, raw, "cpu")
    print(f"{len(raw)} positions from generation {generation}, {marked} points with ladder codes; "
          f"largest output difference {difference:.2e}", flush=True)
    if difference > 1e-5:
        sys.exit("the grafted network does not reproduce the original")

    shutil.copy2(run / "latest.pt", backup)
    state["variant"] = target
    T.save_state(run, model.cpu(), ema.cpu(), optimizer, state, ckpt.get("grad_norms", []))
    print(f"{run} now trains {target}; the previous state is in {backup.name}", flush=True)


if __name__ == "__main__":
    main()
