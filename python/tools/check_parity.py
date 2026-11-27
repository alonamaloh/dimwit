#!/usr/bin/env python
"""Checks that the hand-written CUDA network matches PyTorch.

Builds a network with non-trivial batch norm statistics and a random win head,
exports it, runs build/nn_parity on positions from random games, and recomputes the
same positions in PyTorch.
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from gonet.model import NUM_GLOBAL, Config, Net, expected_score, export_weights  # noqa: E402
from gonet.win import WinHead, export_with_win  # noqa: E402

# Tolerances for FP16 inference, fixed before looking at results.
MAX_POLICY_TV = 0.01  # Total variation between the move distributions.
MAX_OWNERSHIP_ERROR = 0.05  # Absolute error in an ownership logit.
MAX_SCORE_ERROR = 0.25  # Points.
MAX_WIN_ERROR = 0.02  # Win prediction, on its [-1, 1] scale.


def random_raw(batch, n, device):
    stone = torch.randint(0, 3, (batch, n, n), device=device, dtype=torch.int16)
    occupied = (stone != 0).to(torch.int16)
    libs = torch.randint(1, 9, (batch, n, n), device=device, dtype=torch.int16) * occupied
    size = torch.randint(1, 30, (batch, n, n), device=device, dtype=torch.int16) * occupied
    ko = ((torch.rand(batch, n, n, device=device) < 0.01) & (stone == 0)).to(torch.int16)
    return torch.stack([stone, libs, size, ko], 1)


def read_dump(path):
    data = np.fromfile(path, dtype=np.uint8)
    offset = 0

    def take(dtype, count):
        nonlocal offset
        arr = np.frombuffer(data, dtype=dtype, count=count, offset=offset)
        offset += arr.nbytes
        return arr

    while True:
        n, batch, has_win = take(np.int32, 3)
        if n == 0:
            return
        n, batch = int(n), int(batch)
        area = n * n
        raw = take(np.int16, batch * 5 * area).reshape(batch, 5, n, n)[:, :4]  # nn::kRawPlanes is 5.
        glob = take(np.float32, batch * NUM_GLOBAL).reshape(batch, NUM_GLOBAL)
        policy = take(np.float32, batch * (area + 1)).reshape(batch, area + 1)
        ownership = take(np.float32, batch * area).reshape(batch, area)
        score = take(np.float32, batch)
        if not has_win:
            raise RuntimeError("the parity network should have a win head")
        komi = take(np.float32, batch)
        win = take(np.float32, batch)
        yield n, raw, glob, policy, ownership, score, komi, win


def compare(model, head, weights, device):
    """Runs the CUDA network on these weights and compares it with PyTorch. True on failure."""
    failed = False
    with tempfile.TemporaryDirectory() as tmp:
        dump = Path(tmp) / "dump.bin"
        subprocess.run([str(ROOT / "build" / "nn_parity"), str(weights), str(dump)], check=True)

        for n, raw, glob, policy, ownership, score, komi, win in read_dump(dump):
            with torch.no_grad():
                r = torch.from_numpy(raw.copy()).to(device)
                z = model.trunk(r, torch.from_numpy(glob.copy()).to(device))
                p, o = model.outputs(z)
                s = expected_score(o)
                w = torch.tanh(head(z, o, r, torch.from_numpy(komi.copy()).to(device)) / 2)
            cuda_p = torch.from_numpy(policy.copy()).to(device)
            cuda_o = torch.from_numpy(ownership.copy()).to(device)
            cuda_s = torch.from_numpy(score.copy()).to(device)
            cuda_w = torch.from_numpy(win.copy()).to(device)

            tv = 0.5 * (p.softmax(1) - cuda_p.softmax(1)).abs().sum(1).max().item()
            own = (o - cuda_o).abs().max().item()
            sc = (s - cuda_s).abs().max().item()
            we = (w - cuda_w).abs().max().item()
            ok = tv <= MAX_POLICY_TV and own <= MAX_OWNERSHIP_ERROR and sc <= MAX_SCORE_ERROR and we <= MAX_WIN_ERROR
            failed |= not ok
            passes = int(glob[:, 0].sum())
            print(f"{n:2d}x{n:<2d} positions={len(raw)} (after pass: {passes}) "
                  f"policy TV={tv:.2e} ownership err={own:.2e} score err={sc:.3f} pts "
                  f"win err={we:.2e} win range=[{w.min().item():.2f}, {w.max().item():.2f}] "
                  f"logit range=[{o.min().item():.2f}, {o.max().item():.2f}] "
                  f"{'ok' if ok else 'FAILED'}")
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trained", type=Path, help="fine_tune.py output directory to check as well")
    args = parser.parse_args()
    device = "cuda"
    torch.manual_seed(11)
    model = Net(Config()).to(device)

    # Zero-initialized residual branches would hide half the network from this test.
    for block in model.blocks:
        torch.nn.init.normal_(block.conv2.bn.weight, 0.5, 0.2)

    model.train()
    with torch.no_grad():
        for step in range(60):
            n = (9, 13, 19)[step % 3]
            model(random_raw(32, n, device), torch.zeros(32, NUM_GLOBAL, device=device))
    model.eval()

    head = WinHead(model.cfg.channels).to(device).eval()
    with torch.no_grad():
        # Large weights on the margin, komi, occupancy and size inputs, so an error in any of
        # them shows up. The zero-initialized output would make every prediction 0.
        torch.nn.init.normal_(head.layers[0].weight[:, -WinHead.NUM_EXTRA:], 0, 2.0)
        torch.nn.init.normal_(head.layers[2].weight, 0, 0.15)
        torch.nn.init.normal_(head.layers[2].bias, 0, 0.2)

    print("random network and head:")
    with tempfile.TemporaryDirectory() as tmp:
        plain, weights = Path(tmp) / "plain.bin", Path(tmp) / "net.bin"
        export_weights(model, plain)
        export_with_win(plain, head, 8.0, weights, 7.0)
        failed = compare(model, head, weights, device)

    if args.trained:
        print(f"trained network and head from {args.trained}:")
        trained = Net(Config()).to(device)
        trained.load_state_dict(torch.load(args.trained / "net.pt", map_location=device, weights_only=False)["ema"])
        trained.eval()
        trained_head = WinHead(trained.cfg.channels).to(device).eval()
        trained_head.load_state_dict(
            torch.load(args.trained / "win_head.pt", map_location=device, weights_only=False)["head"])
        failed |= compare(trained, trained_head, args.trained / "net.bin", device)

    print("parity FAILED" if failed else "parity passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
