#!/usr/bin/env python
"""Checks that the CUDA engine matches PyTorch on SwiGLU networks, with and without chain layers.

Each network is exported, run through nn_parity on positions from random games of every board
size, and recomputed in PyTorch.

  python python/tools/check_gated_parity.py --parity build-gated/nn_parity \
      runs/chain_replay/swiglu_b8_h144_chain/net.pt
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

from gonet.arch import VARIANTS, ArchNet, export_gated  # noqa: E402
from gonet.ladder import ladder_codes  # noqa: E402
from gonet.model import NUM_GLOBAL, expected_score  # noqa: E402
from gonet.targets import win_value  # noqa: E402

# Tolerances for FP16 inference, the same as check_parity.py.
MAX_POLICY_TV = 0.01
MAX_OWNERSHIP_ERROR = 0.05
MAX_SCORE_ERROR = 0.25
MAX_WIN_ERROR = 0.02  # Win prediction, on its [-1, 1] scale.
RAW_PLANES = 5  # nn::kRawPlanes: the four data planes and the ladder codes.


def read_dump(path):
    data = np.fromfile(path, dtype=np.uint8)
    offset = 0

    def take(dtype, count):
        nonlocal offset
        array = np.frombuffer(data, dtype=dtype, count=count, offset=offset)
        offset += array.nbytes
        return array

    while True:
        n, batch, has_win = take(np.int32, 3)
        if n == 0:
            return
        n, batch = int(n), int(batch)
        area = n * n
        raw = take(np.int16, batch * RAW_PLANES * area).reshape(batch, RAW_PLANES, n, n)
        glob = take(np.float32, batch * NUM_GLOBAL).reshape(batch, NUM_GLOBAL)
        policy = take(np.float32, batch * (area + 1)).reshape(batch, area + 1)
        ownership = take(np.float32, batch * area).reshape(batch, area)
        score = take(np.float32, batch)
        komi = take(np.float32, batch) if has_win else None
        win = take(np.float32, batch) if has_win else None
        yield n, raw, glob, policy, ownership, score, komi, win


@torch.no_grad()
def compare(model, parity, device):
    failed = False
    with tempfile.TemporaryDirectory() as tmp:
        weights, dump = Path(tmp) / "net.bin", Path(tmp) / "dump.bin"
        with_margin = model.cfg.score_head
        export_gated(model, weights, win_scale=4.0 if with_margin else None)
        run = subprocess.run([str(parity), str(weights), str(dump)], check=True, capture_output=True, text=True)
        for line in run.stdout.splitlines():
            print("  " + line)
        for n, raw, glob, policy, ownership, score, komi, win in read_dump(dump):
            if (komi is not None) != with_margin:
                raise RuntimeError("the engine and the network disagree about the final-margin head")
            ladder_text = ""
            if model.cfg.ladder:
                # The engine's ladder plane against the one training computes from the stones.
                ladder_ok = np.array_equal(raw[:, 4], ladder_codes(raw[:, :1]))
                marked = int((raw[:, 4] > 0).sum())
                failed |= not ladder_ok
                ladder_text = f"ladder plane {'same' if ladder_ok else 'DIFFERS'} ({marked} points marked) "
            elif raw[:, 4].any():
                raise RuntimeError("the engine sent ladder codes to a network without ladder inputs")
            z = model.trunk(torch.from_numpy(raw.copy()).to(device), torch.from_numpy(glob.copy()).to(device))
            p, o, _, margin_logits = model.training_outputs(z)
            s = expected_score(o)
            cuda_p = torch.from_numpy(policy.copy()).to(device)
            cuda_o = torch.from_numpy(ownership.copy()).to(device)
            cuda_s = torch.from_numpy(score.copy()).to(device)
            tv = 0.5 * (p.softmax(1) - cuda_p.softmax(1)).abs().sum(1).max().item()
            own = (o - cuda_o).abs().max().item()
            sc = (s - cuda_s).abs().max().item()
            ok = tv <= MAX_POLICY_TV and own <= MAX_OWNERSHIP_ERROR and sc <= MAX_SCORE_ERROR
            win_text = ""
            if with_margin:
                expected = win_value(margin_logits, torch.from_numpy(komi.copy()).to(device))
                win_error = (expected - torch.from_numpy(win.copy()).to(device)).abs().max().item()
                ok = ok and win_error <= MAX_WIN_ERROR
                win_text = f"win err={win_error:.2e} "
            failed |= not ok
            print(f"  {n:2d}x{n:<2d} policy TV={tv:.2e} ownership err={own:.2e} score err={sc:.3f} {win_text}{ladder_text}"
                  f"logit range=[{o.min().item():.2f}, {o.max().item():.2f}] {'ok' if ok else 'FAILED'}")
    return failed


def randomized(variant, device):
    """A network whose zero-initialized layers are nonzero, so every path affects the output."""
    model = ArchNet(VARIANTS[variant]).to(device).eval()
    with torch.no_grad():
        for block in model.blocks:
            torch.nn.init.normal_(block.conv.weight, 0, 0.03)
            torch.nn.init.normal_(block.conv.bias, 0, 0.03)
            torch.nn.init.normal_(block.out.weight, 0, 0.03)
        for pool in model.pools.values():
            torch.nn.init.normal_(pool.linear.weight, 0, 0.05)
        for chain in model.chains.values():
            torch.nn.init.normal_(chain.to_stones.weight, 0, 0.05)
            torch.nn.init.normal_(chain.to_liberties.weight, 0, 0.05)
        if model.cfg.score_head:
            torch.nn.init.normal_(model.score_out.weight, 0, 0.05)
            torch.nn.init.normal_(model.score_out.bias, 0, 0.5)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parity", type=Path, required=True, help="nn_parity binary")
    parser.add_argument("trained", nargs="*", type=Path, help="arch_replay net.pt files")
    args = parser.parse_args()
    device = "cuda"
    torch.manual_seed(13)
    failed = False
    for variant in ("swiglu_b8_h144", "swiglu_b8_h144_chain", "swiglu_b8_h144_chain_reply_score",
                    "swiglu_b8_c128_h192_chain_reply_score", "swiglu_b14_h144_chain_reply_score",
                    "swiglu_b14_c128_h192_chain_reply_score", "swiglu_b20_h144_chain_reply_score",
                    "swiglu_b14_c192_h288_chain_reply_score", "swiglu_b14_c128_h192_chain_reply_score_ladder"):
        print(f"random {variant}:", flush=True)
        failed |= compare(randomized(variant, device), args.parity, device)
    for path in args.trained:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model = ArchNet(VARIANTS[ckpt["variant"]]).to(device)
        model.load_state_dict(ckpt["ema"])
        model.eval()
        print(f"trained {ckpt['variant']}:", flush=True)
        failed |= compare(model, args.parity, device)
    print("parity FAILED" if failed else "parity passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
