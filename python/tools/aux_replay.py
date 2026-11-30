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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import train as T  # noqa: E402
from gonet.arch import VARIANTS, ArchNet  # noqa: E402
from gonet.targets import at_least, expected_margin, threshold_loss, win_value  # noqa: E402

CHECK_KOMIS = (3, 5, 7, 9, 11)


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
    chunk = T.eval_chunk(rows)
    for start in range(0, len(rows), chunk):
        part = rows[start:start + chunk]
        raw, glob, _, own, target, has_reply = T.to_aux_batch(np.array(part["raw"]), part["visits"], part["ownership"],
                                                              part["prev_pass"], reply[start:start + chunk], device,
                                                              False)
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
    optimizer = torch.optim.SGD(T.param_groups(model), lr=T.LR_START, momentum=T.MOMENTUM, nesterov=True)
    parameters = sum(p.numel() for p in model.parameters())
    print(f"{args.variant}: {parameters:,} parameters", flush=True)

    holdout_from = max(args.first_gen, min(args.holdout_from, max(0, args.through - 10)))
    held_parts, reply_parts = [], []
    for g in range(holdout_from, args.through + 1):
        path = args.source / "data" / f"gen_{g:05d}"
        rows = T.load_generation(path, g, np.random.default_rng(g))[1]
        held_parts.append(rows)
        reply_parts.append(T.next_visits(path, rows))
    held, held_reply = np.concatenate(held_parts), np.concatenate(reply_parts)
    print(f"held-out positions: {len(held):,} from generations {holdout_from}-{args.through}, "
          f"{(held_reply.sum(1) > 0).mean():.3f} with a reply target", flush=True)

    replay = T.Replay(9, T.WINDOW_MAX)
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
        replay.add(rows, T.next_visits(path, rows))
        rows_total += len(rows)
        bucket += T.TRAIN_SAMPLES_PER_ROW * len(rows)
        if rows_total < args.min_rows or bucket < T.BATCH:
            continue
        window = T.window_size(rows_total, args.min_rows)
        steps = bucket // T.BATCH
        bucket -= steps * T.BATCH
        info = T.train_steps(model, ema, optimizer, replay, window, steps, state, grad_norms, rng, device)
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
