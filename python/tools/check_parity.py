#!/usr/bin/env python
"""Checks that the hand-written CUDA network matches PyTorch.

Builds a network with non-trivial batch norm statistics, exports it, runs
build/nn_parity on positions from random games, and recomputes the same
positions in PyTorch.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from gonet.model import NUM_GLOBAL, Config, Net, expected_score, export_weights  # noqa: E402

# Tolerances for FP16 inference, fixed before looking at results.
MAX_POLICY_TV = 0.01  # Total variation between the move distributions.
MAX_OWNERSHIP_ERROR = 0.05  # Absolute error in an ownership logit.
MAX_SCORE_ERROR = 0.25  # Points.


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
        n, batch = take(np.int32, 2)
        if n == 0:
            return
        n, batch = int(n), int(batch)
        area = n * n
        raw = take(np.int16, batch * 4 * area).reshape(batch, 4, n, n)
        glob = take(np.float32, batch * NUM_GLOBAL).reshape(batch, NUM_GLOBAL)
        policy = take(np.float32, batch * (area + 1)).reshape(batch, area + 1)
        ownership = take(np.float32, batch * area).reshape(batch, area)
        score = take(np.float32, batch)
        yield n, raw, glob, policy, ownership, score


def main():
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

    failed = False
    with tempfile.TemporaryDirectory() as tmp:
        weights, dump = Path(tmp) / "net.bin", Path(tmp) / "dump.bin"
        export_weights(model, weights)
        subprocess.run([str(ROOT / "build" / "nn_parity"), str(weights), str(dump)], check=True)

        for n, raw, glob, policy, ownership, score in read_dump(dump):
            with torch.no_grad():
                p, o = model(torch.from_numpy(raw.copy()).to(device),
                             torch.from_numpy(glob.copy()).to(device))
                s = expected_score(o)
            cuda_p = torch.from_numpy(policy.copy()).to(device)
            cuda_o = torch.from_numpy(ownership.copy()).to(device)
            cuda_s = torch.from_numpy(score.copy()).to(device)

            tv = 0.5 * (p.softmax(1) - cuda_p.softmax(1)).abs().sum(1).max().item()
            own = (o - cuda_o).abs().max().item()
            sc = (s - cuda_s).abs().max().item()
            ok = tv <= MAX_POLICY_TV and own <= MAX_OWNERSHIP_ERROR and sc <= MAX_SCORE_ERROR
            failed |= not ok
            passes = int(glob[:, 0].sum())
            print(f"{n:2d}x{n:<2d} positions={len(raw)} (after pass: {passes}) "
                  f"policy TV={tv:.2e} ownership err={own:.2e} score err={sc:.3f} pts "
                  f"logit range=[{o.min().item():.2f}, {o.max().item():.2f}] "
                  f"{'ok' if ok else 'FAILED'}")

    print("parity FAILED" if failed else "parity passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
