#!/usr/bin/env python
"""Trains a network with auxiliary targets on an existing run's games, in their original order.

The recipe, the data and the held-out games match arch_replay, so results compare directly with
its networks. The opponent-reply target is the search distribution stored for the next position.
The final-margin target comes from the ownership map. The source run is only read.

  python python/tools/aux_replay.py --variant swiglu_b8_h144_chain_reply \
      --out runs/aux_replay/swiglu_b8_h144_chain_reply --first-gen 10 --through 235 --holdout-from 208
"""
import argparse
import copy
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import train as T  # noqa: E402
from gonet.arch import VARIANTS, ArchNet, RMSNorm  # noqa: E402
from gonet.data import read_file  # noqa: E402
from gonet.targets import at_least, expected_margin, threshold_loss, win_value  # noqa: E402

REPLY_WEIGHT = 0.15
SCORE_WEIGHT = 0.02
CHECK_KOMIS = (3, 5, 7, 9, 11)


def next_visits(path, rows):
    """The stored search visits of the position after each row. All zeros if there is none."""
    data = np.concatenate([read_file(f)[1] for f in sorted(path.glob("*.gosp"))])
    keys = (data["game_id"].astype(np.uint64) << np.uint64(16)) | data["move_number"].astype(np.uint64)
    order = np.argsort(keys)
    keys = keys[order]
    wanted = ((rows["game_id"].astype(np.uint64) << np.uint64(16)) |
              rows["move_number"].astype(np.uint64)) + np.uint64(1)
    at = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
    reply = data["visits"][order[at]].copy()
    reply[keys[at] != wanted] = 0
    return reply


class AuxReplay(T.Replay):
    def __init__(self, n, capacity):
        super().__init__(n, capacity)
        self.reply = np.zeros((capacity, n * n + 1), np.uint16)

    def add_with_reply(self, rows, reply):
        start = self.head
        self.add(rows)
        count = min(len(rows), self.capacity)
        self.reply[(start + np.arange(count)) % self.capacity] = reply[-count:]

    def sample_with_reply(self, count, window, rng):
        offsets = rng.integers(0, min(window, self.size), count)
        index = (self.head - 1 - offsets) % self.capacity
        return self.raw[index], self.visits[index], self.ownership[index], self.prev_pass[index], self.reply[index]


def to_batch(raw, visits, ownership, prev_pass, reply, device, augment):
    """Like train.to_batch, with the reply target under the same symmetries."""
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


def param_groups(model):
    outputs = {model.policy_out, model.ownership_out}
    for name in ("reply_out", "reply_pass", "score_out"):
        if hasattr(model, name):
            outputs.add(getattr(model, name))
    decay, no_decay = [], []
    for module in model.modules():
        for name, param in module.named_parameters(recurse=False):
            if isinstance(module, (nn.BatchNorm2d, RMSNorm)) or name == "bias" or module in outputs:
                no_decay.append(param)
            else:
                decay.append(param)
    return [{"params": decay, "weight_decay": T.WEIGHT_DECAY}, {"params": no_decay, "weight_decay": 0.0}]


def reply_loss(logits, target, has_reply):
    return -((target * F.log_softmax(logits, 1)).sum(1) * has_reply).sum() / has_reply.sum().clamp_min(1)


def train_steps(model, ema, optimizer, replay, window, steps, state, grad_norms, rng, device):
    model.train()
    totals = np.zeros(4)
    clipped = 0
    params = list(model.parameters())
    for _ in range(steps):
        samples = state["samples_trained"]
        lr = T.LR_START + (T.LR - T.LR_START) * min(1.0, samples / T.LR_WARMUP_SAMPLES)
        for group in optimizer.param_groups:
            group["lr"] = lr
        raw, glob, policy, own, reply, has_reply = to_batch(*replay.sample_with_reply(T.BATCH, window, rng),
                                                            device, True)
        policy_logits, own_logits, reply_logits, score_logits = model.training_outputs(model.trunk(raw, glob))
        policy_ce, own_ce = T.losses(policy_logits, own_logits, policy, own)
        loss = policy_ce + T.OWNERSHIP_WEIGHT * own_ce
        reply_ce = score_nll = torch.zeros((), device=device)
        if reply_logits is not None:
            reply_ce = reply_loss(reply_logits, reply, has_reply)
            loss = loss + REPLY_WEIGHT * reply_ce
        if score_logits is not None:
            score_nll = threshold_loss(score_logits, own.sum(1))
            loss = loss + SCORE_WEIGHT * score_nll
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {state['steps']}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        limit = 4 * float(np.median(grad_norms)) if len(grad_norms) >= 100 else float("inf")
        norm = float(nn.utils.clip_grad_norm_(params, limit))
        clipped += norm > limit
        grad_norms.append(norm)
        optimizer.step()
        T.update_ema(ema, model, state["steps"])
        state["steps"] += 1
        state["samples_trained"] += T.BATCH
        totals += (policy_ce.item(), own_ce.item(), reply_ce.item(), score_nll.item())
    totals /= steps
    return {"policy_ce": totals[0], "ownership_ce": totals[1], "reply_ce": totals[2], "score_nll": totals[3],
            "clip_rate": clipped / steps}


def calibration_error(p, target):
    bins = torch.clamp((p * 10).long(), max=9)
    return sum(float((bins == b).float().mean() * (p[bins == b].mean() - target[bins == b].float().mean()).abs())
               for b in range(10) if (bins == b).any())


@torch.no_grad()
def evaluate_aux(model, rows, reply, device):
    """Held-out metrics for the auxiliary heads."""
    model.eval()
    kl = counted = 0.0
    scores, ownerships, margins, black = [], [], [], []
    for start in range(0, len(rows), 2048):
        part = rows[start:start + 2048]
        raw, glob, _, own, target, has_reply = to_batch(np.array(part["raw"]), part["visits"], part["ownership"],
                                                        part["prev_pass"], reply[start:start + 2048], device, False)
        _, ownership, reply_logits, score_logits = model.training_outputs(model.trunk(raw, glob))
        if reply_logits is not None and has_reply.any():
            t = target[has_reply]
            entropy = -(t * t.clamp_min(1e-12).log()).sum(1)
            kl += (-(t * F.log_softmax(reply_logits[has_reply], 1)).sum(1) - entropy).sum().item()
            counted += int(has_reply.sum())
        if score_logits is not None:
            scores.append(score_logits)
            ownerships.append(torch.tanh(ownership).sum(1))
            margins.append(own.sum(1))
            black.append(torch.from_numpy(part["move_number"] % 2 == 0).to(device))
    result = {}
    if counted:
        result.update(reply_kl=kl / counted, reply_rows=int(counted))
    if scores:
        logits, x, margin, is_black = map(torch.cat, (scores, ownerships, margins, black))
        result["score_threshold_nll"] = float(sum(threshold_loss(logits[i:i + 4096], margin[i:i + 4096]).item()
                                                  * len(logits[i:i + 4096]) for i in range(0, len(logits), 4096))
                                              / len(logits))
        result["margin_rmse_score_head"] = ((expected_margin(logits) - margin) ** 2).mean().sqrt().item()
        result["margin_rmse_ownership"] = ((x - margin) ** 2).mean().sqrt().item()
        for komi in CHECK_KOMIS:
            t = torch.where(is_black, torch.full_like(margin, komi), torch.full_like(margin, -komi))
            value = win_value(logits, t)
            p = ((value + 1) / 2).clamp(1e-6, 1 - 1e-6)
            outcome = (torch.sign(margin - t) + 1) / 2
            baseline = min(F.binary_cross_entropy_with_logits((x - t) / s, outcome).item()
                           for s in np.geomspace(0.75, 24, 61).tolist())
            known = outcome != 0.5
            result[f"komi_{komi}"] = {
                "log_loss": F.binary_cross_entropy(p, outcome).item(),
                "margin_only_log_loss": baseline,
                "accuracy": ((p > 0.5) == (outcome > 0.5))[known].float().mean().item(),
                "calibration_error": calibration_error(at_least(logits, t), margin >= t),
                "draw_rate": (~known).float().mean().item(),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=ROOT / "runs" / "main")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--first-gen", type=int, default=10)
    parser.add_argument("--through", type=int, default=235)
    parser.add_argument("--holdout-from", type=int, default=208)
    parser.add_argument("--min-rows", type=int, default=100_000)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=5)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    cfg = VARIANTS[args.variant]
    model = ArchNet(cfg).to(device)
    ema = copy.deepcopy(model)
    optimizer = torch.optim.SGD(param_groups(model), lr=T.LR_START, momentum=T.MOMENTUM, nesterov=True)
    parameters = sum(p.numel() for p in model.parameters())
    print(f"{args.variant}: {parameters:,} parameters", flush=True)

    holdout_from = max(args.first_gen, min(args.holdout_from, max(0, args.through - 10)))
    held_parts, reply_parts = [], []
    for g in range(holdout_from, args.through + 1):
        path = args.source / "data" / f"gen_{g:05d}"
        rows = T.load_generation(path, g, np.random.default_rng(g))[1]
        held_parts.append(rows)
        reply_parts.append(next_visits(path, rows))
    held, held_reply = np.concatenate(held_parts), np.concatenate(reply_parts)
    print(f"held-out positions: {len(held):,} from generations {holdout_from}-{args.through}, "
          f"{(held_reply.sum(1) > 0).mean():.3f} with a reply target", flush=True)

    replay = AuxReplay(9, T.WINDOW_MAX)
    state = {"steps": 0, "samples_trained": 0}
    grad_norms = deque(maxlen=1000)
    rows_total = bucket = 0
    started = time.time()
    log = open(args.out / "progress.jsonl", "w")

    def evaluate(generation):
        result = T.evaluate(ema, held, device, limit=len(held))
        result.update(evaluate_aux(ema, held, held_reply, device))
        result.update(generation=generation, samples=state["samples_trained"],
                      minutes=(time.time() - started) / 60)
        log.write(json.dumps(result) + "\n")
        log.flush()
        extra = "".join(f", {k} {result[k]:.4f}" for k in ("reply_kl", "score_threshold_nll") if k in result)
        print(f"gen {generation}: policy KL {result['policy_kl']:.4f}, ownership {result['ownership_ce']:.4f}, "
              f"score RMSE {result['score_rmse']:.3f}{extra}, {result['minutes']:.1f} min", flush=True)
        return result

    info = None
    for generation in range(args.first_gen, args.through + 1):
        path = args.source / "data" / f"gen_{generation:05d}"
        rows, _ = T.load_generation(path, generation, rng)
        replay.add_with_reply(rows, next_visits(path, rows))
        rows_total += len(rows)
        bucket += T.TRAIN_SAMPLES_PER_ROW * len(rows)
        if rows_total < args.min_rows or bucket < T.BATCH:
            continue
        window = T.window_size(rows_total, args.min_rows)
        steps = bucket // T.BATCH
        bucket -= steps * T.BATCH
        info = train_steps(model, ema, optimizer, replay, window, steps, state, grad_norms, rng, device)
        if generation % args.eval_every == 0 and generation != args.through:
            evaluate(generation)
            model.train()

    result = evaluate(args.through)
    summary = {"variant": args.variant, "parameters": parameters, "first_gen": args.first_gen,
               "through": args.through, "train_minutes": (time.time() - started) / 60,
               "clip_rate_last": info["clip_rate"], **result}
    (args.out / "result.json").write_text(json.dumps(summary, indent=1) + "\n")
    torch.save({"variant": args.variant, "ema": ema.state_dict(), "through": args.through}, args.out / "net.pt")
    print("finished", flush=True)


if __name__ == "__main__":
    main()
