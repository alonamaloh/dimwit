#!/usr/bin/env python
"""The training ladder: self-play, train, gate, repeat. Resumable.

Stop it cleanly with `touch <run>/STOP`; it finishes the current generation first.

Run directory:
  data/gen_NNNNN/   self-play files
  nets/net_NNNNN.*  exported networks
  latest.pt         full training state, replaced atomically after each generation
  ladder.csv        one row per generation: endgame metrics and match results
  metrics.jsonl     everything measured
  checks.jsonl      progress checks: a large match every --check-every generations
"""
import argparse
import collections
import copy
import csv
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from gonet.arch import VARIANTS, ArchNet, RMSNorm, export_gated  # noqa: E402
from gonet.data import black_to_move, read_file  # noqa: E402
from gonet.model import Config, Net, expected_score, export_weights  # noqa: E402
from gonet.targets import threshold_loss, win_value  # noqa: E402
from gonet.win import _slope  # noqa: E402

BATCH = 512
# A training batch is split into parts of at most this many positions x points (13x13 fits whole; 19x19 in 2).
MICRO_BATCH_POINTS = 512 * 13 * 13
LR = 0.05
LR_START = 0.005
LR_WARMUP_SAMPLES = 1_000_000
MOMENTUM = 0.9
WEIGHT_DECAY = 3e-5
OWNERSHIP_WEIGHT = 1.5
REPLY_WEIGHT = 0.15
SCORE_WEIGHT = 0.02
SOFT_POLICY_WEIGHT = 1.0  # Networks with a soft-policy head (KataGo's auxiliary soft policy target).
SOFT_POLICY_POWER = 0.25
EMA_DECAY = 0.999
TRAIN_SAMPLES_PER_ROW = 4
MAX_ROWS_PER_GAME = 64
BN_BATCHES = 200
WINDOW_ALPHA = 0.65
WINDOW_BETA = 0.4
WINDOW_MAX = 4_000_000
HOLDOUT_CAPACITY = 200_000
SCALE_GENERATIONS = 10  # Generations of held-out rows for measuring an export's margin scale.
AMP_DTYPE = None  # e.g. torch.bfloat16: train_steps runs the forward pass and losses under autocast.
_SCALER = None  # The gradient scaler for float16 autocast, created on first use.

LADDER_FIELDS = [
    "generation", "net", "games", "mean_moves", "capped_pct", "eye_fills_per_game",
    "atari_eye_fills_per_game", "final_atari_stones", "final_boards_with_atari_pct",
    "final_neutral_points", "policy_kl", "ownership_ce", "score_rmse", "gate_margin", "gate_se",
    "promoted", "rating_points", "vs_5_back", "vs_5_back_se", "minutes",  # vs_5_back*: no longer measured.
]


def visits_for(net_version, full, cheap):
    """(full, cheap) visits. A random network does not deserve deep searches."""
    if net_version == 0:
        return 32, 32
    if net_version < 5:
        return 200, 50
    return full, cheap


def window_size(rows_total, base):
    x = max(rows_total, base) / base
    size = base * (1 + WINDOW_BETA * (x ** WINDOW_ALPHA - 1) / WINDOW_ALPHA)
    return int(min(max(size, base), WINDOW_MAX))


class Replay:
    """Ring buffer of training rows. Rows are sampled in proportion to their weights, which are
    all 1 unless add() is given weights (policy surprise weighting)."""

    def __init__(self, n, capacity, raw_dtype=np.int16):
        """raw_dtype np.uint8 halves the memory of the inputs (their values are below 256); batches are int16 either way."""
        self.n, self.capacity = n, capacity
        self.raw = np.zeros((capacity, 4, n, n), raw_dtype)
        self.clamped = 0  # uint8 storage: input values above 255 stored as 255 (chain sizes of huge 19x19 chains).
        self.visits = np.zeros((capacity, n * n + 1), np.uint16)
        self.ownership = np.zeros((capacity, n, n), np.int8)
        self.prev_pass = np.zeros(capacity, np.uint8)
        self.reply = np.zeros((capacity, n * n + 1), np.uint16)
        self.weight = np.ones(capacity, np.float32)
        self.weighted = False
        self._cdf_key, self._cdf = None, None
        self.head = self.size = 0

    def add(self, rows, reply=None, weight=None):
        """Adds rows, with the next position's search visits if the network has a reply head."""
        count = len(rows)
        if count > self.capacity:
            rows, count = rows[-self.capacity:], self.capacity
            reply = None if reply is None else reply[-self.capacity:]
            weight = None if weight is None else weight[-self.capacity:]
        self.weighted = self.weighted or weight is not None
        first = min(count, self.capacity - self.head)
        for start, length, at in ((0, first, self.head), (first, count - first, 0)):
            if length == 0:
                continue
            part = rows[start:start + length]
            if self.raw.dtype == np.uint8:
                # Chain sizes reach 361 on 19x19. The network reads them one-hot up to 7 and as sqrt(size) / 8,
                # so 255 for a larger chain changes that input by at most 0.05 (1.6 on 19x19 above 255 stones).
                raw = part["raw"]
                assert raw.min() >= 0
                if raw.max() > 255:
                    self.clamped += int((raw > 255).sum())
                    raw = np.minimum(raw, 255)
                self.raw[at:at + length] = raw
            else:
                self.raw[at:at + length] = part["raw"]
            self.visits[at:at + length] = part["visits"]
            self.ownership[at:at + length] = part["ownership"]
            self.prev_pass[at:at + length] = part["prev_pass"]
            self.weight[at:at + length] = 1.0 if weight is None else weight[start:start + length]
            if reply is not None:
                self.reply[at:at + length] = reply[start:start + length]
        self.head = (self.head + count) % self.capacity
        self.size = min(self.size + count, self.capacity)
        self._cdf_key = None

    def indices(self, count, window, rng):
        span = min(window, self.size)
        if not self.weighted:
            offsets = rng.integers(0, span, count)
        else:
            # Cumulative weights from the newest row back; the buffer changes once per generation.
            if self._cdf_key != (self.head, span):
                order = (self.head - 1 - np.arange(span)) % self.capacity
                self._cdf = np.cumsum(self.weight[order], dtype=np.float64)
                self._cdf_key = (self.head, span)
            offsets = np.minimum(np.searchsorted(self._cdf, rng.random(count) * self._cdf[-1], side="right"),
                                 span - 1)
        return (self.head - 1 - offsets) % self.capacity

    def sample(self, count, window, rng):
        index = self.indices(count, window, rng)
        return self.raw[index].astype(np.int16), self.visits[index], self.ownership[index], self.prev_pass[index]

    def sample_with_reply(self, count, window, rng):
        index = self.indices(count, window, rng)
        return (self.raw[index].astype(np.int16), self.visits[index], self.ownership[index], self.prev_pass[index],
                self.reply[index])


def next_visits(path, rows):
    """The stored search visits of the position after each row. All zeros if there is none."""
    # Only the three fields needed, file by file: a whole 19x19 generation with remote games is ~500k positions of
    # ~4 KB, and holding all of it at once ran the machine out of memory (2026-12-08).
    parts = []
    for f in sorted(path.glob("*.gosp")):
        d = read_file(f)[1]
        parts.append((d["game_id"].copy(), d["move_number"].copy(), d["visits"].copy()))
        del d
    data = {"game_id": np.concatenate([q[0] for q in parts]), "move_number": np.concatenate([q[1] for q in parts]),
            "visits": np.concatenate([q[2] for q in parts])}
    del parts
    keys = (data["game_id"].astype(np.uint64) << np.uint64(16)) | data["move_number"].astype(np.uint64)
    order = np.argsort(keys)
    keys = keys[order]
    wanted = ((rows["game_id"].astype(np.uint64) << np.uint64(16)) |
              rows["move_number"].astype(np.uint64)) + np.uint64(1)
    at = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
    reply = data["visits"][order[at]].copy()
    reply[keys[at] != wanted] = 0
    return reply


def load_generation(path, generation, rng):
    """Returns (train rows, held-out rows): full searches of finished games only."""
    chunks = []
    files = sorted(path.glob("*.gosp"))
    if not files:
        raise RuntimeError(f"no data in {path}")
    for f in files:  # Keep only the rows used, file by file, so a large generation never sits in memory whole.
        d = read_file(f)[1]
        chunks.append(d[(d["has_policy"] == 1) & (d["capped"] == 0)])
        del d
    data = np.concatenate(chunks)
    del chunks
    if len(data) == 0:
        return data, data

    # Keep at most MAX_ROWS_PER_GAME random rows from each game.
    _, game = np.unique(data["game_id"], return_inverse=True)
    order = np.lexsort((rng.random(len(data)), game))
    sorted_game = game[order]
    starts = np.r_[0, np.flatnonzero(sorted_game[1:] != sorted_game[:-1]) + 1]
    lengths = np.diff(np.r_[starts, len(data)])
    rank = np.arange(len(data)) - np.repeat(starts, lengths)
    data = data[np.sort(order[rank < MAX_ROWS_PER_GAME])]

    # Hold out 5% of games. Positions of one game share an outcome, so split by game.
    key = (np.uint64(generation) << np.uint64(32)) | data["game_id"].astype(np.uint64)
    hashed = (key * np.uint64(11400714819323198485)) >> np.uint64(40)
    held = hashed % np.uint64(20) == 0
    return data[~held], data[held]


def to_batch(raw, visits, ownership, prev_pass, device, augment):
    raw = torch.from_numpy(raw).to(device, non_blocking=True)
    visits = torch.from_numpy(visits.astype(np.float32)).to(device, non_blocking=True)
    own = torch.from_numpy(ownership.astype(np.float32)).to(device, non_blocking=True)
    glob = torch.from_numpy(prev_pass.astype(np.float32)).to(device, non_blocking=True)[:, None]
    policy = visits / visits.sum(1, keepdim=True)

    if augment:
        n = raw.shape[-1]
        board = policy[:, :-1].reshape(-1, n, n)
        for s, idx in enumerate(torch.arange(len(raw), device=device).chunk(8)):
            for tensor in (raw, board, own):
                part = tensor[idx]
                if s & 4:
                    part = part.transpose(-1, -2)
                if s & 1:
                    part = part.flip(-1)
                if s & 2:
                    part = part.flip(-2)
                tensor[idx] = part
        policy = torch.cat([board.flatten(1), policy[:, -1:]], 1)
    return raw, glob, policy, own.flatten(1)


def to_aux_batch(raw, visits, ownership, prev_pass, reply, device, augment):
    """Like to_batch, with the reply target under the same symmetries."""
    raw = torch.from_numpy(raw).to(device, non_blocking=True)
    visits = torch.from_numpy(visits.astype(np.float32)).to(device, non_blocking=True)
    reply = torch.from_numpy(reply.astype(np.float32)).to(device, non_blocking=True)
    own = torch.from_numpy(ownership.astype(np.float32)).to(device, non_blocking=True)
    glob = torch.from_numpy(prev_pass.astype(np.float32)).to(device, non_blocking=True)[:, None]
    policy = visits / visits.sum(1, keepdim=True)
    has_reply = reply.sum(1) > 0
    reply = reply / reply.sum(1, keepdim=True).clamp_min(1)
    if augment:
        n = raw.shape[-1]
        board = policy[:, :-1].reshape(-1, n, n)
        reply_board = reply[:, :-1].reshape(-1, n, n)
        for s, idx in enumerate(torch.arange(len(raw), device=device).chunk(8)):
            for tensor in (raw, board, reply_board, own):
                part = tensor[idx]
                if s & 4:
                    part = part.transpose(-1, -2)
                if s & 1:
                    part = part.flip(-1)
                if s & 2:
                    part = part.flip(-2)
                tensor[idx] = part
        policy = torch.cat([board.flatten(1), policy[:, -1:]], 1)
        reply = torch.cat([reply_board.flatten(1), reply[:, -1:]], 1)
    return raw, glob, policy, own.flatten(1), reply, has_reply


def losses(policy_logits, own_logits, policy, own):
    policy_ce = -(policy * F.log_softmax(policy_logits, 1)).sum(1).mean()
    # Optimum at tanh(logit) = E[owner], so the summed ownership is the expected score.
    own_ce = F.binary_cross_entropy_with_logits(2 * own_logits, (1 + own) / 2)
    return policy_ce, own_ce


def reply_loss(logits, target, has_reply):
    return -((target * F.log_softmax(logits, 1)).sum(1) * has_reply).sum() / has_reply.sum().clamp_min(1)


def eval_chunk(rows):
    """Rows per evaluation batch: 2048 on 9x9, and fewer on larger boards for the same memory."""
    n = rows["raw"].shape[-1]
    return max(1, min(2048, 2048 * 81 // (n * n)))


@torch.no_grad()
def evaluate(model, rows, device, limit=20000):
    if len(rows) == 0:
        return None
    rows = rows[:limit]
    model.eval()
    kl = ce = sq = bias = 0.0
    chunk = eval_chunk(rows)
    for start in range(0, len(rows), chunk):
        part = rows[start:start + chunk]
        raw, glob, policy, own = to_batch(np.array(part["raw"]), part["visits"], part["ownership"],
                                          part["prev_pass"], device, False)
        p, o = model(raw, glob)
        policy_ce, own_ce = losses(p, o, policy, own)
        entropy = -(policy * policy.clamp_min(1e-12).log()).sum(1).mean()
        error = expected_score(o) - own.sum(1)
        count = len(part)
        kl += (policy_ce - entropy).item() * count
        ce += own_ce.item() * count
        sq += (error ** 2).sum().item()
        bias += error.sum().item()
    total = len(rows)
    return {"policy_kl": kl / total, "ownership_ce": ce / total,
            "score_rmse": math.sqrt(sq / total), "score_bias": bias / total, "rows": total}


@torch.no_grad()
def policy_surprise(model, rows, device):
    """KL(search policy target || network policy) of each row, in nats."""
    model.eval()
    out = np.zeros(len(rows), np.float32)
    chunk = eval_chunk(rows)
    for start in range(0, len(rows), chunk):
        part = rows[start:start + chunk]
        raw, glob, policy, _ = to_batch(np.array(part["raw"]), part["visits"], part["ownership"],
                                        part["prev_pass"], device, False)
        logp = F.log_softmax(model(raw, glob)[0].float(), 1)
        kl = (policy * (policy.clamp_min(1e-12).log() - logp)).sum(1)
        out[start:start + len(part)] = kl.cpu().numpy()
    return out


def surprise_cache_file(cache_dir, path):
    """The cache file of a generation folder's policy surprise (one file per folder, whichever run it belongs to)."""
    return Path(cache_dir) / (str(Path(path).resolve()).strip("/").replace("/", "__") + ".npz")


def save_surprise(cache_dir, path, rows, kl):
    """Records each row's KL, keyed by (game_id, move_number), so a restart reuses it instead of rerunning the
    network on the whole window (most of a reload's time) and keeps the weights the uninterrupted run had."""
    f = surprise_cache_file(cache_dir, path)
    f.parent.mkdir(parents=True, exist_ok=True)
    keys = (rows["game_id"].astype(np.uint64) << np.uint64(16)) | rows["move_number"].astype(np.uint64)
    tmp = f.with_name(f.name + ".tmp.npz")
    np.savez(tmp, keys=keys, kl=np.asarray(kl, np.float32))
    os.replace(tmp, f)


def cached_surprise(cache_dir, path, model, rows, device):
    """policy_surprise of rows, from the cache where recorded; the rows missing from it are evaluated now (and the
    cache completed)."""
    f = surprise_cache_file(cache_dir, path)
    keys = (rows["game_id"].astype(np.uint64) << np.uint64(16)) | rows["move_number"].astype(np.uint64)
    kl = np.full(len(rows), np.nan, np.float32)
    ck, cv = np.zeros(0, np.uint64), np.zeros(0, np.float32)
    if f.exists():
        with np.load(f) as c:
            ck, cv = c["keys"], c["kl"]
        order = np.argsort(ck)
        ck, cv = ck[order], cv[order]
        at = np.minimum(np.searchsorted(ck, keys), max(len(ck) - 1, 0))
        hit = (len(ck) > 0) & (ck[at] == keys) if len(ck) else np.zeros(len(keys), bool)
        kl[hit] = cv[at[hit]]
    missing = np.isnan(kl)
    if missing.any():
        kl[missing] = policy_surprise(model, rows[missing], device)
        # Keep what the cache had for rows not asked for this time.
        new_keys = keys[missing]
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + ".tmp.npz")
        np.savez(tmp, keys=np.concatenate([ck, new_keys]), kl=np.concatenate([cv, kl[missing]]).astype(np.float32))
        os.replace(tmp, f)
    return kl


def surprise_weights(kl, fraction):
    """KataGo's policy surprise weighting, per generation: 1 - fraction of the weight spread evenly
    and fraction in proportion to the surprise. The mean weight stays 1."""
    mean = float(kl.mean()) if len(kl) else 0.0
    if fraction <= 0 or not mean > 0:
        return np.ones(len(kl), np.float32)
    return ((1 - fraction) + fraction * kl / mean).astype(np.float32)


class Shadow:
    """A second network, usually larger, trained on exactly the ladder's batches (KataGo trains
    bigger networks this way before they take over self-play). It never plays in the ladder; its
    weight average is exported every few generations for equal-time matches against the ladder's."""

    def __init__(self, run, variant, init, device):
        self.path, self.variant, self.device = run / "shadow.pt", variant, device
        self.model = build_model(variant).to(device)
        if self.path.exists():
            ckpt = torch.load(self.path, map_location=device, weights_only=False)
            if ckpt["variant"] != variant:
                raise SystemExit(f"{self.path} holds {ckpt['variant']}, not {variant}")
            self.model.load_state_dict(ckpt["model"])
            self.ema = copy.deepcopy(self.model)
            self.ema.load_state_dict(ckpt["ema"])
            self.state, grad_norms = ckpt["state"], ckpt["grad_norms"]
        else:
            weights = torch.load(init, map_location=device, weights_only=False)["ema"]
            stem = self.model.stem.weight
            if weights["stem.weight"].shape[1] < stem.shape[1]:  # Graft missing input planes at zero.
                old = weights["stem.weight"]
                weights["stem.weight"] = torch.cat([old, old.new_zeros(old.shape[0], stem.shape[1] - old.shape[1],
                                                                       *old.shape[2:])], 1)
            missing, unexpected = self.model.load_state_dict(weights, strict=False)
            if unexpected or any(not m.startswith(("soft_out.", "soft_pass.")) for m in missing):
                raise SystemExit(f"{init} does not fit {variant}: missing {missing}, unexpected {unexpected}")
            self.ema = copy.deepcopy(self.model)
            self.state, grad_norms = {"steps": 100_000, "samples_trained": 10 ** 9, "init": str(init)}, []
        self.ema.eval()
        self.optimizer = torch.optim.SGD(param_groups(self.model), lr=LR, momentum=MOMENTUM, nesterov=True)
        if self.path.exists():
            self.optimizer.load_state_dict(ckpt["optimizer"])
        self.grad_norms = deque(grad_norms, maxlen=1000)

    def train(self, replay, window, steps, rng):
        return train_steps(self.model, self.ema, self.optimizer, replay, window, steps, self.state,
                           self.grad_norms, rng, self.device)

    def save(self, generation):
        self.state["generation"] = generation
        tmp = self.path.with_suffix(".tmp")
        torch.save({"variant": self.variant, "model": self.model.state_dict(), "ema": self.ema.state_dict(),
                    "optimizer": self.optimizer.state_dict(), "state": self.state,
                    "grad_norms": list(self.grad_norms)}, tmp)
        os.replace(tmp, self.path)


def start_line(row):
    """A start position for selfplay --start-positions: the stones from the mover's side and the previous-pass flag."""
    return "".join(".XO"[v] for v in row["raw"][0].reshape(-1)) + f" {int(row['prev_pass'])}"


def write_start_positions(path, rows, kl, share, extra=()):
    """The most surprising positions of a generation, for self-play to start games from, then any extra lines."""
    count = max(1, int(share * len(rows)))
    top = np.argsort(kl)[-count:]
    lines = [start_line(rows[i]) for i in top] + list(extra)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, path)


SWING_POINTS = 20  # Change between the median scores of 3 positions before and 3 positions after...
SWING_GAP = 4      # ...this many moves apart.
SWING_CHAIN = 10   # The losing side has a chain of at least this many stones that ends up the opponent's.


def _chains(board):
    """(color, [points]) of each chain of a board of 0 empty, 1, 2."""
    n = board.shape[0]
    seen = np.zeros(board.shape, bool)
    out = []
    for y, x in zip(*np.nonzero(board)):
        if seen[y, x]:
            continue
        color, stack, points = board[y, x], [(y, x)], []
        seen[y, x] = True
        while stack:
            p = stack.pop()
            points.append(p)
            for q in ((p[0] + 1, p[1]), (p[0] - 1, p[1]), (p[0], p[1] + 1), (p[0], p[1] - 1)):
                if 0 <= q[0] < n and 0 <= q[1] < n and not seen[q] and board[q] == color:
                    seen[q] = True
                    stack.append(q)
        out.append((int(color), points))
    return out


def swing_positions(path, generation, points=SWING_POINTS, chain=SWING_CHAIN):
    """Start positions just before a large, lasting swing in the search's score, in games where the losing side
    loses a big chain: likely misjudged life and death. Held-out games are left out, as from training."""
    data = np.concatenate([read_file(f)[1] for f in sorted(path.glob("*.gosp"))])
    data = data[data["capped"] == 0]
    key = (np.uint64(generation) << np.uint64(32)) | data["game_id"].astype(np.uint64)
    data = data[((key * np.uint64(11400714819323198485)) >> np.uint64(40)) % np.uint64(20) != 0]
    order = np.lexsort((data["move_number"], data["game_id"]))
    games = data["game_id"][order]
    cuts = np.r_[0, np.flatnonzero(games[1:] != games[:-1]) + 1, len(games)]
    lines = []
    for a, z in zip(cuts[:-1], cuts[1:]):
        rows = data[order[a:z]]
        n = len(rows)
        if n < SWING_GAP + 9:
            continue
        sign = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)  # Every move is recorded, so the mover alternates.
        score = rows["search_score"] * sign
        final = float(rows["ownership"][0].astype(int).sum())
        best, at = 0.0, 0
        for i in range(3, n - SWING_GAP - 3):
            d = float(np.median(score[i + SWING_GAP:i + SWING_GAP + 3]) - np.median(score[i - 3:i]))
            if abs(d) > abs(best):
                best, at = d, i
        if abs(best) < points:
            continue
        before = float(np.median(score[at - 3:at]))
        after = float(np.median(score[at + SWING_GAP:at + SWING_GAP + 3]))
        if abs(final - after) >= abs(final - before):
            continue  # Not lasting.
        if at == 3 and int(rows[0]["move_number"]) != 5:
            continue  # The game's own start position, re-found: it would keep itself in the pool.
        start = rows[at - 3]
        loser = 1 if best * sign[at - 3] < 0 else 2  # In the start's frame: 1 its mover, 2 the opponent.
        owner = start["ownership"].astype(int)
        lost = [len(p) for c, p in _chains(start["raw"][0]) if c == loser and
                np.mean([owner[q] for q in p]) * (1 if c == 1 else -1) < -0.5]
        if max(lost, default=0) >= chain:
            lines.append(start_line(start))
    return lines


def swing_starts(path, generation, lines):
    """For each swing line found in this generation: the start position of the game it was found in, or "-" when
    that game began from random opening moves. Lets the swing pool trace each swing to its original ancestor."""
    data = np.concatenate([read_file(f)[1] for f in sorted(path.glob("*.gosp"))])
    order = np.lexsort((data["move_number"], data["game_id"]))
    games = data["game_id"][order]
    cuts = np.r_[0, np.flatnonzero(games[1:] != games[:-1]) + 1]
    first = {int(games[c]): data[order[c]] for c in cuts}
    wanted, where = set(lines), {}
    for r in data:
        if len(where) == len(wanted):
            break
        line = start_line(r)
        if line in wanted and line not in where:
            where[line] = int(r["game_id"])
    out = []
    for line in lines:
        start = first.get(where.get(line, -1))
        out.append("-" if start is None or int(start["move_number"]) == 5 else start_line(start))
    return out


def cap_families(pool, starts, cap):
    """pool: swing lines oldest first (each once); starts: line -> its game's start line ("-" for random openings),
    covering earlier generations too, oldest first. A swing found in a game that started from an earlier swing
    belongs to that swing's family. Keeps at most cap (a fraction of the pool, at least one) of each family, the
    newest ones. Returns the kept lines and the largest family's size before the cap."""
    ancestor = {}
    for line, start in starts.items():
        if line not in ancestor:
            ancestor[line] = ancestor.get(start, start) if start != "-" and start in ancestor else line
    limit = max(1, int(cap * len(pool)))
    kept, count = [], collections.Counter()
    for line in reversed(pool):
        family = ancestor.get(line, line)
        if count[family] < limit:
            count[family] += 1
            kept.append(line)
    largest = max(collections.Counter(ancestor.get(line, line) for line in pool).values(), default=0)
    return kept[::-1], largest


def build_model(variant):
    """The ladder's network: a named variant, or the original batch-norm network."""
    return ArchNet(VARIANTS[variant]) if variant else Net(Config())


def export_net(model, path, win_scale=None, win_size=9):
    """With win_scale C (see margin_scale), the file also gets the final-margin head."""
    if win_scale is None:
        (export_gated if isinstance(model, ArchNet) else export_weights)(model, path)
    else:
        export_gated(model, path, win_scale=win_scale, win_size=win_size)


@torch.no_grad()
def margin_scale(model, rows, komi, device):
    """C = 1 / (d win / d margin) for positions within 4 points of an even game.

    The rows need to_move or move_number, which tell whose turn it is (black_to_move)."""
    model.eval()
    xs, wins = [], []
    chunk = eval_chunk(rows)
    for start in range(0, len(rows), chunk):
        part = rows[start:start + chunk]
        raw, glob, _, _ = to_batch(np.array(part["raw"]), part["visits"], part["ownership"], part["prev_pass"],
                                   device, False)
        _, ownership, _, logits = model.training_outputs(model.trunk(raw, glob))[:4]
        black = torch.from_numpy(black_to_move(part)).to(device)
        k = torch.where(black, torch.full_like(ownership[:, 0], komi), torch.full_like(ownership[:, 0], -komi))
        xs.append(torch.tanh(ownership).sum(1) - k)
        wins.append(win_value(logits, k))
    x, win = torch.cat(xs), torch.cat(wins)
    near = x.abs() <= 4
    return 1 / _slope(x[near], win[near])


def export_scale(model, held_parts, komi, device):
    """C for an export with the final-margin head, or None to leave the head out."""
    if not (isinstance(model, ArchNet) and model.cfg.score_head) or not sum(map(len, held_parts)):
        return None
    try:
        scale = margin_scale(model, np.concatenate(held_parts), komi, device)
    except ZeroDivisionError:
        scale = math.nan
    if not (math.isfinite(scale) and scale > 0):
        print(f"no usable margin scale ({scale}): exporting without the final-margin head", flush=True)
        return None
    return scale


def has_aux_heads(model):
    return isinstance(model, ArchNet) and (model.cfg.reply_head or model.cfg.score_head)


def param_groups(model):
    """Weight decay on weights only: not norms, biases, or the output layers."""
    output_layers = {model.policy_out, model.ownership_out}
    for name in ("reply_out", "reply_pass", "score_out", "soft_out", "soft_pass"):
        if hasattr(model, name):
            output_layers.add(getattr(model, name))
    decay, no_decay = [], []
    for module in model.modules():
        for name, param in module.named_parameters(recurse=False):
            if isinstance(module, (nn.BatchNorm2d, RMSNorm)) or name == "bias" or module in output_layers:
                no_decay.append(param)
            else:
                decay.append(param)
    return [{"params": decay, "weight_decay": WEIGHT_DECAY},
            {"params": no_decay, "weight_decay": 0.0}]


@torch.no_grad()
def update_ema(ema, model, step):
    decay = min(EMA_DECAY, (1 + step) / (10 + step))
    for e, p in zip(ema.parameters(), model.parameters()):
        e.lerp_(p, 1 - decay)


@torch.no_grad()
def reestimate_batch_norm(model, replay, window, rng, device):
    layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not layers:
        model.eval()
        return
    momenta = [m.momentum for m in layers]
    for m in layers:
        m.reset_running_stats()
        m.momentum = None  # Cumulative average.
    model.train()
    for _ in range(BN_BATCHES):
        raw, glob, _, _ = to_batch(*replay.sample(BATCH, window, rng), device, True)
        model(raw, glob)
    for m, momentum in zip(layers, momenta):
        m.momentum = momentum
    model.eval()


def train_steps(model, ema, optimizer, replay, window, steps, state, grad_norms, rng, device):
    model.train()
    aux = has_aux_heads(model)
    soft = isinstance(model, ArchNet) and model.cfg.soft_policy
    totals = np.zeros(5)
    clipped = 0
    params = list(model.parameters())
    for _ in range(steps):
        samples = state["samples_trained"]
        lr = LR_START + (LR - LR_START) * min(1.0, samples / LR_WARMUP_SAMPLES)
        for group in optimizer.param_groups:
            group["lr"] = lr

        reply_logits = score_logits = None
        if aux:
            raw, glob, policy, own, reply, has_reply = to_aux_batch(
                *replay.sample_with_reply(BATCH, window, rng), device, True)
        else:
            raw, glob, policy, own = to_batch(*replay.sample(BATCH, window, rng), device, True)
        # Large boards in parts, their gradients accumulated: a 19x19 batch's activations do not fit at once. The
        # network normalizes each position on its own (RMSNorm), so the step is the same.
        parts = max(1, -(-len(raw) * raw.shape[-1] * raw.shape[-1] // MICRO_BATCH_POINTS))
        optimizer.zero_grad(set_to_none=True)
        part_totals = np.zeros(5)
        for idx in torch.arange(len(raw), device=device).chunk(parts):
            p_raw, p_glob, p_policy, p_own = raw[idx], glob[idx], policy[idx], own[idx]
            outputs = None
            with torch.autocast("cuda", dtype=AMP_DTYPE or torch.bfloat16, enabled=AMP_DTYPE is not None):
                if aux:
                    outputs = model.training_outputs(model.trunk(p_raw, p_glob), soft=soft)
                    policy_logits, own_logits, reply_logits, score_logits = outputs[:4]
                else:
                    policy_logits, own_logits = model(p_raw, p_glob)
            if AMP_DTYPE is not None:  # The losses in float32.
                policy_logits, own_logits = policy_logits.float(), own_logits.float()
                reply_logits = None if reply_logits is None else reply_logits.float()
                score_logits = None if score_logits is None else score_logits.float()
                if soft:
                    outputs = list(outputs)
                    outputs[4] = outputs[4].float()
            policy_ce, own_ce = losses(policy_logits, own_logits, p_policy, p_own)
            loss = policy_ce + OWNERSHIP_WEIGHT * own_ce
            reply_ce = score_nll = torch.zeros((), device=device)
            share = len(idx) / len(raw)  # The mean losses weigh each part by its share of the batch,
            reply_term = None
            if reply_logits is not None:
                # but the reply loss is a mean over the positions with a reply: weigh it by its share of those.
                reply_ce = reply_loss(reply_logits, reply[idx], has_reply[idx])
                reply_share = float(has_reply[idx].sum()) / max(float(has_reply.sum()), 1.0)
                reply_term = REPLY_WEIGHT * reply_ce * (reply_share / share if share > 0 else 0.0)
            if score_logits is not None:
                score_nll = threshold_loss(score_logits, p_own.sum(1))
                loss = loss + SCORE_WEIGHT * score_nll
            soft_ce = torch.zeros((), device=device)
            if soft:
                target = p_policy.pow(SOFT_POLICY_POWER)
                target = target / target.sum(1, keepdim=True)
                soft_ce = -(target * F.log_softmax(outputs[4], 1)).sum(1).mean()
                loss = loss + SOFT_POLICY_WEIGHT * soft_ce
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {state['steps']}")
            if reply_term is not None:
                loss = loss + reply_term
            if AMP_DTYPE == torch.float16:  # Loss scaling, so that small gradients do not underflow.
                global _SCALER
                if _SCALER is None:
                    _SCALER = torch.amp.GradScaler("cuda")
                _SCALER.scale(loss * share).backward()
            else:
                (loss * share).backward()
            reply_weight = reply_share if reply_logits is not None else share
            part_totals += np.array([share * policy_ce.item(), share * own_ce.item(), reply_weight * reply_ce.item(),
                                     share * score_nll.item(), share * soft_ce.item()])
            del outputs, policy_logits, own_logits, reply_logits, score_logits, loss

        limit = 4 * float(np.median(grad_norms)) if len(grad_norms) >= 100 else float("inf")
        if AMP_DTYPE == torch.float16:
            _SCALER.unscale_(optimizer)
            norm = float(nn.utils.clip_grad_norm_(params, limit))
            if np.isfinite(norm):  # Otherwise the scaler skips this step and lowers its scale.
                clipped += norm > limit
                grad_norms.append(norm)
            _SCALER.step(optimizer)
            _SCALER.update()
        else:
            norm = float(nn.utils.clip_grad_norm_(params, limit))
            clipped += norm > limit
            grad_norms.append(norm)
            optimizer.step()
        update_ema(ema, model, state["steps"])

        state["steps"] += 1
        state["samples_trained"] += BATCH
        totals += part_totals
    result = {"train_policy_ce": totals[0] / steps, "train_ownership_ce": totals[1] / steps,
              "clip_rate": clipped / steps, "grad_norm": float(np.median(grad_norms))}
    if aux:
        result.update(train_reply_ce=totals[2] / steps, train_score_nll=totals[3] / steps)
    if soft:
        result.update(train_soft_policy_ce=totals[4] / steps)
    return result


def run_logged(command, log_path):
    with open(log_path, "a") as log:
        log.write("$ " + " ".join(map(str, command)) + "\n")
        log.flush()
        # A new session keeps Ctrl-C from killing the engine mid-write.
        subprocess.run(list(map(str, command)), stdout=log, stderr=subprocess.STDOUT, check=True,
                       start_new_session=True)


def search_flags(args):
    """Search settings for self-play and matches. The defaults leave the engine's search unchanged."""
    temperature, uniform = getattr(args, "policy_temperature", 1.0), getattr(args, "uniform_prior", 0.0)
    exploration = getattr(args, "exploration", 2.5)
    flags = []
    if not (temperature == 1.0 and uniform == 0.0):
        flags += ["--policy-temperature", temperature, "--uniform-prior", uniform]
    if exploration != 2.5:
        flags += ["--exploration", exploration]
    return flags


def play_match(run, a, b, args, seed, pairs=None, progress=0):
    out = run / "match.json"
    run_logged([Path(getattr(args, "engine_dir", ROOT / "build")) / "match", "--a", a, "--b", b, "--size", args.size,
                "--pairs", pairs or args.match_pairs, "--visits", args.match_visits, "--seed", seed,
                *search_flags(args), *(["--progress", progress] if progress else []), "--json", out],
               run / "match.log")
    return json.loads(out.read_text())


def progress_check(run, state, args):
    """Every check_every generations, plays the best network against the best network at the previous
    check, in one large match. checks.jsonl holds the results, one per line, as a chain: each check
    starts from the network where the last one ended, also if check_every changes. A new file starts
    with the current network and no match. Run between generations, so an interrupted match is
    played again after a restart."""
    if args.check_every <= 0:
        return
    path = run / "checks.jsonl"
    generation, net = max(0, state["generation"] - 1), Path(state["best"]).name
    lines = path.read_text().splitlines() if path.exists() else []
    if not lines:
        record = {"generation": generation, "net": net, "match": None}
    else:
        last = json.loads(lines[-1])
        if generation - last["generation"] < args.check_every:
            return
        print(f"check: generation {generation} ({net}) vs generation {last['generation']} ({last['net']}), "
              f"{2 * args.check_pairs} games", flush=True)
        # Far from the gates' seeds, which are small.
        match = play_match(run, run / "nets" / net, run / "nets" / last["net"], args,
                           args.seed * 100_000_000 + generation, args.check_pairs,
                           progress=100)  # Running scores, in match.log.
        record = {"generation": generation, "net": net, "from_generation": last["generation"],
                  "from_net": last["net"], "visits": args.match_visits, "match": match}
        print(f"check done: generation {generation} vs {last['generation']}: {match['mean_margin_a']:+.2f} +/- "
              f"{match['standard_error']:.2f} points, {match['wins_a']}-{match['wins_b']}-{match['draws']}, "
              f"{match['seconds'] / 60:.1f} min", flush=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def save_state(run, model, ema, optimizer, state, grad_norms=()):
    tmp = run / "latest.pt.tmp"
    torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(), "state": state,
                "grad_norms": list(grad_norms)}, tmp)
    os.replace(tmp, run / "latest.pt")
    (run / "state.json").write_text(json.dumps(state, indent=1) + "\n")


def reload_replay(run, replay, holdout, state, base, rng, weigh=None):
    """Rebuilds the replay buffers from the newest generations on disk. weigh(rows), if given,
    returns the rows' sampling weights."""
    wanted = window_size(state["rows_total"], base)
    parts, count = [], 0
    for generation in range(state["generation"] - 1, -1, -1):
        path = run / "data" / f"gen_{generation:05d}"
        if not path.exists():
            break
        train_rows, held_rows = load_generation(path, generation, rng)
        parts.append((train_rows, held_rows, next_visits(path, train_rows)))
        count += len(train_rows)
        if count >= wanted:
            break
    for train_rows, held_rows, reply in reversed(parts):
        replay.add(train_rows, reply, None if weigh is None else weigh(train_rows))
        holdout.add(held_rows)
    return count


def holdout_rows(holdout, rng, limit=20000):
    """Rows from the hold-out buffer, in the record format evaluate() expects."""
    if holdout.size == 0:
        return []
    n = holdout.n
    dtype = np.dtype([("raw", "<i2", (4, n, n)), ("visits", "<u2", (n * n + 1,)),
                      ("ownership", "i1", (n, n)), ("prev_pass", "u1")])
    count = min(limit, holdout.size)
    index = rng.choice(holdout.size, count, replace=False)
    rows = np.zeros(count, dtype)
    rows["raw"], rows["visits"] = holdout.raw[index], holdout.visits[index]
    rows["ownership"], rows["prev_pass"] = holdout.ownership[index], holdout.prev_pass[index]
    return rows


def main():
    global LR
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--size", type=int, default=9)
    parser.add_argument("--games-per-gen", type=int, default=2000)
    parser.add_argument("--max-gens", type=int, default=0, help="stop after this many; 0 = run on")
    parser.add_argument("--min-rows", type=int, default=100_000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--full-visits", type=int, default=400)
    parser.add_argument("--cheap-visits", type=int, default=80)
    parser.add_argument("--match-pairs", type=int, default=100)
    parser.add_argument("--check-every", type=int, default=10,
                        help="generations between progress checks, each a match against the network at the "
                             "previous check (0: none)")
    parser.add_argument("--check-pairs", type=int, default=800,
                        help="color-swapped pairs in a progress check, at --match-visits")
    parser.add_argument("--match-visits", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--policy-temperature", type=float, default=1.0,
                        help="softens the priors in self-play and matches")
    parser.add_argument("--uniform-prior", type=float, default=0.0,
                        help="share of each node's prior spread evenly over legal moves")
    parser.add_argument("--lr", type=float, default=LR, help="learning rate after warm-up")
    parser.add_argument("--forced-playouts", type=float, default=0.0,
                        help="k for KataGo's forced playouts and policy target pruning in self-play (0: off)")
    parser.add_argument("--engine-dir", type=Path, default=ROOT / "build", help="folder with selfplay and match")
    parser.add_argument("--shadow-variant", default="", help="also train this network on the same batches")
    parser.add_argument("--shadow-init", type=Path, help="net.pt to start the shadow from (first run only)")
    parser.add_argument("--shadow-export-every", type=int, default=10, help="generations between shadow exports")
    parser.add_argument("--exploration", type=float, default=2.5,
                        help="the search's exploration constant, in self-play and matches")
    parser.add_argument("--win-komi", type=float, default=7.0,
                        help="komi for measuring the margin scale C that exports store with the final-margin "
                             "head. Self-play and gates don't use that head.")
    parser.add_argument("--high-opening-fraction", type=float, default=0.0,
                        help="this fraction of the self-play games with a random opening play all of it "
                             "on the third line or higher (gates and checks are unchanged)")
    parser.add_argument("--branch-fraction", type=float, default=0.0,
                        help="share of self-play games started from the last generation's most surprising positions")
    parser.add_argument("--branch-share", type=float, default=0.02,
                        help="share of a generation's rows kept as start positions, by surprise")
    parser.add_argument("--branch-deep-visits", type=int, default=0, help="visits of a branched game's first deep moves")
    parser.add_argument("--branch-deep-moves", type=int, default=0)
    parser.add_argument("--branch-mid-visits", type=int, default=0, help="visits of its next mid moves")
    parser.add_argument("--branch-mid-moves", type=int, default=0)
    parser.add_argument("--branch-tail-moves", type=int, default=0,
                        help="then this many moves at the full visits; all of these are full searches")
    parser.add_argument("--branch-first", type=int, default=0, help="1: play the branched games first")
    parser.add_argument("--swing-share", type=float, default=0.0,
                        help="share of the start positions taken from large score swings that cost a big chain "
                             "(the rest by policy surprise)")
    parser.add_argument("--swing-family-cap", type=float, default=0.0,
                        help="most of the swing pool one family may fill (descendants of one original swing, "
                             "traced through games that started from swing positions), keeping the newest; 0: no cap")
    parser.add_argument("--swing-generations", type=int, default=10,
                        help="the swing positions come from this many recent generations")
    parser.add_argument("--swing-points", type=float, default=SWING_POINTS,
                        help="a swing must move the search's score by at least this many points (13x13: 20)")
    parser.add_argument("--swing-chain", type=int, default=SWING_CHAIN,
                        help="...and the losing side must lose a chain of at least this many stones (13x13: 10)")
    parser.add_argument("--surprise-weight", type=float, default=0.0,
                        help="fraction of each generation's training weight given by policy surprise (0: off)")
    args = parser.parse_args()
    LR = args.lr  # train_steps reads it each step.

    run = args.run
    for sub in ("data", "nets"):
        (run / sub).mkdir(parents=True, exist_ok=True)
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)

    latest = run / "latest.pt"
    ckpt = torch.load(latest, map_location=device, weights_only=False) if latest.exists() else None
    model = build_model(ckpt["state"].get("variant") if ckpt else None).to(device)
    ema = copy.deepcopy(model)
    optimizer = torch.optim.SGD(param_groups(model), lr=LR_START, momentum=MOMENTUM, nesterov=True)
    grad_norms = deque(maxlen=1000)

    if ckpt:
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        state = ckpt["state"]
        grad_norms.extend(ckpt.get("grad_norms", []))
        # Stored paths may be relative to wherever the run was first launched.
        state["best"] = str(run / "nets" / Path(state["best"]).name)
        state["best_history"] = [str(run / "nets" / Path(p).name) for p in state["best_history"]]
        print(f"resuming at generation {state['generation']}, net {state['net_version']}",
              flush=True)
    else:
        ema.eval()
        best = run / "nets" / "net_00000.bin"
        export_net(ema, best)
        state = {"size": args.size, "generation": 0, "net_version": 0, "candidate": 0,
                 "best": str(best), "best_history": [str(best)], "rows_total": 0, "bucket": 0,
                 "steps": 0, "samples_trained": 0, "rating_points": 0.0}
        save_state(run, model, ema, optimizer, state)
    if state["size"] != args.size:
        sys.exit(f"this run uses board size {state['size']}")

    # Anything newer than the saved state came from an interrupted generation.
    for path in (run / "data").iterdir():
        name = path.name.removesuffix(".tmp")
        if path.name.endswith(".tmp") or int(name.split("_")[1]) >= state["generation"]:
            shutil.rmtree(path)

    rng = np.random.default_rng(args.seed + 1000 * state["generation"])
    replay = Replay(args.size, WINDOW_MAX)
    holdout = Replay(args.size, HOLDOUT_CAPACITY)
    shadow = Shadow(run, args.shadow_variant, args.shadow_init, device) if args.shadow_variant else None
    weigh = None
    if args.surprise_weight > 0:
        def weigh(rows):
            return surprise_weights(policy_surprise(ema, rows, device), args.surprise_weight)
    if state["generation"] > 0:
        print(f"reloaded {reload_replay(run, replay, holdout, state, args.min_rows, rng, weigh)} rows",
              flush=True)

    # Whole held-out rows of the newest generations, to measure each export's margin scale. They
    # come from their own random stream, so this doesn't change the training batches.
    recent_held = deque(maxlen=SCALE_GENERATIONS)
    for generation in range(max(0, state["generation"] - SCALE_GENERATIONS), state["generation"]):
        path = run / "data" / f"gen_{generation:05d}"
        if path.exists():
            recent_held.append(load_generation(path, generation, np.random.default_rng(generation))[1])

    stop = {"flag": False}
    def request_stop(*_):
        stop["flag"] = True
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    ladder = run / "ladder.csv"
    if not ladder.exists():
        with open(ladder, "w", newline="") as f:
            csv.writer(f).writerow(LADDER_FIELDS)

    done = 0
    while not stop["flag"] and not (run / "STOP").exists():
        if args.max_gens and done >= args.max_gens:
            break
        progress_check(run, state, args)
        started = time.time()
        generation = state["generation"]
        full, cheap = visits_for(state["net_version"], args.full_visits, args.cheap_visits)

        # Self-play with the current best network.
        final = run / "data" / f"gen_{generation:05d}"
        tmp = final.with_name(final.name + ".tmp")
        stats_path = run / "selfplay_stats.json"
        starts = run / "branch_positions.txt"
        run_logged([args.engine_dir / "selfplay", "--weights", state["best"], "--out", tmp,
                    "--size", args.size, "--games", args.games_per_gen, "--workers", args.workers,
                    "--batch", args.batch, "--full-visits", full, "--cheap-visits", cheap,
                    "--seed", args.seed * 100000 + generation, *search_flags(args),
                    *(["--forced-playouts", args.forced_playouts] if args.forced_playouts > 0 else []),
                    *(["--start-positions", starts, "--start-fraction", args.branch_fraction]
                      if args.branch_fraction > 0 and starts.exists() else []),
                    *(["--start-first", 1] if args.branch_first else []),
                    *(["--branch-deep-visits", args.branch_deep_visits, "--branch-deep-moves", args.branch_deep_moves]
                      if args.branch_deep_moves > 0 else []),
                    *(["--branch-mid-visits", args.branch_mid_visits, "--branch-mid-moves", args.branch_mid_moves]
                      if args.branch_mid_moves > 0 else []),
                    *(["--branch-tail-moves", args.branch_tail_moves] if args.branch_tail_moves > 0 else []),
                    *(["--high-opening-fraction", args.high_opening_fraction]
                      if args.high_opening_fraction > 0 else []),
                    "--stats", stats_path],
                   run / "selfplay.log")
        os.replace(tmp, final)
        stats = json.loads(stats_path.read_text())

        train_rows, held_rows = load_generation(final, generation, rng)
        newest = evaluate(ema, train_rows, device) if state["net_version"] > 0 else None
        kl = policy_surprise(ema, train_rows, device) if weigh is not None or args.branch_fraction > 0 else None
        weights = None if weigh is None else surprise_weights(kl, args.surprise_weight)
        swing_record = None
        if args.branch_fraction > 0:
            extra = []
            if args.swing_share > 0:
                swings = run / "swings"
                swings.mkdir(exist_ok=True)
                pool, family_starts = [], {}
                # Families are traced over twice the pool's span, so an older ancestor still counts.
                span = 2 * args.swing_generations if args.swing_family_cap > 0 else args.swing_generations
                for g in range(max(0, generation - span + 1), generation + 1):
                    found, source = swings / f"gen_{g:05d}.txt", run / "data" / f"gen_{g:05d}"
                    in_pool = g > generation - args.swing_generations
                    if not found.exists() and source.exists() and in_pool:  # This generation, or a backfill.
                        found.write_text("".join(line + "\n" for line in swing_positions(
                            source, g, args.swing_points, args.swing_chain)))
                    if not found.exists():
                        continue
                    lines = found.read_text().split("\n")[:-1]
                    if in_pool:
                        pool += lines
                    if args.swing_family_cap > 0:
                        traced = swings / f"gen_{g:05d}.starts.txt"
                        if not traced.exists() and source.exists():
                            traced.write_text("".join(t + "\n" for t in swing_starts(source, g, lines)))
                        if traced.exists():
                            for line, start in zip(lines, traced.read_text().split("\n")[:-1]):
                                family_starts.setdefault(line, start)
                found_lines = len(pool)
                pool = list(dict.fromkeys(pool))  # Each position once, however often it was found.
                largest = dropped = None
                if args.swing_family_cap > 0:
                    capped, largest = cap_families(pool, family_starts, args.swing_family_cap)
                    dropped, pool = len(pool) - len(capped), capped
                surprising = max(1, int(args.branch_share * len(train_rows)))
                target = round(args.swing_share / (1 - args.swing_share) * surprising) if pool else 0
                extra = [pool[i % len(pool)] for i in range(target)]  # Repeated so they make up swing_share.
                swing_record = {"pool": len(pool), "found": found_lines, "lines": len(extra),
                                "largest_family": largest, "family_capped": dropped,
                                "new": len((swings / f"gen_{generation:05d}.txt").read_text().split("\n")) - 1}
            write_start_positions(starts, train_rows, kl, args.branch_share, extra)
        replay.add(train_rows, next_visits(final, train_rows), weights)
        holdout.add(held_rows)
        recent_held.append(held_rows)
        state["rows_total"] += len(train_rows)
        state["bucket"] += TRAIN_SAMPLES_PER_ROW * len(train_rows)

        record = {"generation": generation, "selfplay": stats, "visits": [full, cheap],
                  "new_rows": len(train_rows), "newest": newest,
                  "priors": {"temperature": args.policy_temperature, "uniform": args.uniform_prior},
                  "exploration": args.exploration,
                  "lr": LR, "forced_playouts": args.forced_playouts, "surprise_weight": args.surprise_weight,
                  "branch_fraction": args.branch_fraction,
                  "branch_search": [args.branch_deep_visits, args.branch_deep_moves, args.branch_mid_visits,
                                    args.branch_mid_moves, args.branch_tail_moves, args.branch_first],
                  "swing_share": args.swing_share, "swings": swing_record,
                  "high_opening_fraction": args.high_opening_fraction}
        if weights is not None:
            record["weights"] = {"max": float(weights.max()), "top_decile_share":
                                 float(np.sort(weights)[-max(1, len(weights) // 10):].sum() / weights.sum())}
        gate = None
        promoted = ""
        if state["rows_total"] >= args.min_rows and state["bucket"] >= BATCH:
            window = window_size(state["rows_total"], args.min_rows)
            steps = state["bucket"] // BATCH
            state["bucket"] -= steps * BATCH
            shadow_rng = copy.deepcopy(rng)  # The shadow trains on the same batches.
            record["train"] = train_steps(model, ema, optimizer, replay, window, steps, state,
                                          grad_norms, rng, device)
            if shadow is not None:
                record["shadow_train"] = shadow.train(replay, window, steps, shadow_rng)
            record["train"].update(window=window, steps=steps)
            reestimate_batch_norm(ema, replay, window, rng, device)
            held = holdout_rows(holdout, rng)
            record["holdout"] = evaluate(ema, held, device)
            if shadow is not None:
                record["shadow_holdout"] = evaluate(shadow.ema, held, device)
                shadow.save(generation)
                if generation % args.shadow_export_every == 0:
                    (run / "shadow_nets").mkdir(exist_ok=True)
                    export_net(shadow.ema, run / "shadow_nets" / f"shadow_{generation:05d}.bin",
                               export_scale(shadow.ema, recent_held, args.win_komi, device), args.size)

            state["candidate"] += 1
            candidate = run / "nets" / f"net_{state['candidate']:05d}.bin"
            record["win_scale"] = export_scale(ema, recent_held, args.win_komi, device)
            export_net(ema, candidate, record["win_scale"], args.size)
            gate = play_match(run, candidate, state["best"], args, args.seed * 7 + generation)
            # Fail-safe gate: keep the candidate unless it is measurably worse.
            accepted = gate["mean_margin_a"] >= -2 * gate["standard_error"]
            promoted = int(accepted)
            if accepted:
                state["net_version"] += 1
                state["best"] = str(candidate)
                state["best_history"].append(str(candidate))
                state["rating_points"] += gate["mean_margin_a"]
        record["gate"] = gate
        state["generation"] += 1
        done += 1
        save_state(run, model, ema, optimizer, state, grad_norms)

        games = max(stats["games"], 1)
        ended = max(stats["games"] - stats["capped"], 1)
        minutes = (time.time() - started) / 60
        record["minutes"] = minutes
        with open(run / "metrics.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
        fmt = lambda v, d=3: "" if v is None else f"{v:.{d}f}"
        row = [generation, state["net_version"], stats["games"], fmt(stats["moves"] / games, 1),
               fmt(100 * stats["capped"] / games, 2), fmt(stats["eye_fills"] / games),
               fmt(stats["atari_eye_fills"] / games), fmt(stats["final_atari_stones"] / ended),
               fmt(100 * stats["final_boards_with_atari"] / ended, 1),
               fmt(stats["final_neutral"] / ended),
               fmt(newest and newest["policy_kl"]), fmt(newest and newest["ownership_ce"], 4),
               fmt(newest and newest["score_rmse"], 2),
               fmt(gate and gate["mean_margin_a"], 2), fmt(gate and gate["standard_error"], 2),
               promoted, fmt(state["rating_points"], 1),
               "", "",
               fmt(minutes, 2)]
        with open(ladder, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(f"gen {generation} net {state['net_version']}: moves {row[3]}, capped {row[4]}%, "
              f"eye fills/game {row[5]} (to atari {row[6]}), final atari stones {row[7]}, "
              f"neutral {row[9]}, gate {row[13]} +/- {row[14]}, {row[19]} min", flush=True)
    print("stopped cleanly", flush=True)


if __name__ == "__main__":
    main()
