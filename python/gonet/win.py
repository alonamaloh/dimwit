"""Win-probability head, its measurements, and its export for the C++ engine.

The trunk never sees komi. It enters here, so one score-maximizing game can supply
win labels at any komi. The engine's win prediction is tanh(logit / 2), in [-1, 1].
"""
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gonet.data import black_to_move


class WinHead(nn.Module):
    NUM_EXTRA = 4

    def __init__(self, channels, hidden=32):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(2 * channels + self.NUM_EXTRA, hidden), nn.ReLU(),
                                    nn.Linear(hidden, 1))
        nn.init.zeros_(self.layers[2].weight)
        nn.init.zeros_(self.layers[2].bias)

    @staticmethod
    def inputs(z, ownership, raw, komi_for_mover):
        """komi_for_mover is positive when the player to move is the one giving komi."""
        n = z.shape[-1]
        area = n * n
        margin = torch.tanh(ownership).sum(1)
        extra = torch.stack([(margin - komi_for_mover) / area,
                             komi_for_mover / area,
                             (raw[:, 0] != 0).float().mean((1, 2)),
                             torch.full_like(margin, (n - 14) / 10)], 1)
        return torch.cat([z.mean((2, 3)) / 6, z.amax((2, 3)) / 6, extra], 1)

    def forward(self, z, ownership, raw, komi_for_mover):
        return self.layers(self.inputs(z, ownership, raw, komi_for_mover)).squeeze(1)


def sample_komi(count, center, rng):
    """Mostly the target komi, otherwise half-point values around it."""
    komi = np.full(count, center, np.float32)
    other = rng.random(count) >= 0.6
    komi[other] = np.round(2 * (center + 4 * rng.standard_normal(other.sum()))) / 2
    return komi


def win_target(margin, komi_for_mover):
    """1 for a win, 0.5 for a draw, 0 for a loss, from the mover's side."""
    return (torch.sign(margin - komi_for_mover) + 1) / 2


def _slope(x, y):
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / (x * x).sum().clamp_min(1e-9))


@torch.no_grad()
def evaluate_win(net, head, rows, komi, device):
    """Held-out win metrics, and the margin scale C = 1 / (d win / d margin) near an even game."""
    net.eval()
    head.eval()
    xs, logits, targets, occupied = [], [], [], []
    for start in range(0, len(rows), 4096):
        part = rows[start:start + 4096]
        raw = torch.from_numpy(np.array(part["raw"])).to(device)
        glob = torch.from_numpy(part["prev_pass"].astype(np.float32)).to(device)[:, None]
        margin = torch.from_numpy(part["ownership"].reshape(len(part), -1).astype(np.float32).sum(1)).to(device)
        black = torch.from_numpy(black_to_move(part)).to(device)
        k = torch.where(black, torch.tensor(komi, device=device), torch.tensor(-komi, device=device)).float()
        z = net.trunk(raw, glob)
        _, ownership = net.outputs(z)
        logits.append(head(z, ownership, raw, k).cpu())
        xs.append((torch.tanh(ownership).sum(1) - k).cpu())
        targets.append(win_target(margin, k).cpu())
        occupied.append((raw[:, 0] != 0).float().mean((1, 2)).cpu())
    x, logit, target, occ = map(torch.cat, (xs, logits, targets, occupied))
    p = torch.sigmoid(logit)
    win, outcome = 2 * p - 1, 2 * target - 1
    known = target != 0.5

    margin_only = min((F.binary_cross_entropy_with_logits(x / s, target).item(), s)
                      for s in np.geomspace(0.75, 24, 61).tolist())
    bins = torch.clamp((p * 10).long(), max=9)
    calibration = sum(float((bins == b).float().mean() * (p[bins == b].mean() - target[bins == b].mean()).abs())
                      for b in range(10) if (bins == b).any())
    band = lambda r, extra=True: (x.abs() <= r) & extra
    slopes = {f"within_{r}": _slope(x[band(r)], win[band(r)]) for r in (2, 4, 8)}
    stages = {name: _slope(x[band(4, (occ >= lo) & (occ < hi))], win[band(4, (occ >= lo) & (occ < hi))])
              for name, lo, hi in (("opening", 0, 0.33), ("middle", 0.33, 0.66), ("late", 0.66, 1.01))}
    head.train()
    return {
        "positions": len(rows),
        "log_loss": F.binary_cross_entropy_with_logits(logit, target).item(),
        "brier": ((p - target) ** 2).mean().item(),
        "accuracy": ((p > 0.5) == (target > 0.5))[known].float().mean().item(),
        "calibration_error": calibration,
        "margin_only_log_loss": margin_only[0],
        "margin_only_scale": margin_only[1],
        "margin_only_accuracy": ((x > 0) == (target > 0.5))[known].float().mean().item(),
        "head_slope": slopes,
        "head_slope_by_stage_within_4": stages,
        "outcome_slope_within_4": _slope(x[band(4)], outcome[band(4)]),
        "scale_c": 1 / slopes["within_4"],
    }


def export_with_win(source, head, scale, path, komi, size=9):
    """Copies an exported network and appends the win head and its margin scale C.

    Final margins on 9x9 are almost always odd, so the head does not generalize from one
    komi to the next. The komi and size it was validated at are stored, and the engine
    refuses to value wins under any others.
    """
    data = Path(source).read_bytes()
    if data[:4] != b"GONN":
        raise ValueError(f"{source}: not a weights file")
    blocks = struct.unpack_from("<I", data, 12)[0]
    at = 28 + 4 * blocks
    count = struct.unpack_from("<I", data, at)[0]
    hidden, out = head.layers[0], head.layers[2]
    tensors = {"win.hidden.w": hidden.weight, "win.hidden.b": hidden.bias,
               "win.out.w": out.weight, "win.out.b": out.bias,
               "win.scale": torch.tensor([float(scale)]), "win.komi": torch.tensor([float(komi)]),
               "win.size": torch.tensor([float(size)])}
    result = bytearray(data)
    struct.pack_into("<I", result, at, count + len(tensors))
    for name, tensor in tensors.items():
        t = tensor.detach().float().cpu().contiguous()
        encoded = name.encode()
        result += struct.pack("<I", len(encoded)) + encoded
        result += struct.pack(f"<I{t.dim()}I", t.dim(), *t.shape)
        result += t.numpy().tobytes()
    Path(path).write_bytes(result)
