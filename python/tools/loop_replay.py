#!/usr/bin/env python
"""Replays the ladder's training on games it already played, with other training settings.

Starts from a network trained through some generation (for example a size test's net.pt), then
trains on each later generation in order, as the ladder does: the same steps per new row, window
and weight averaging. Only the learning rate and the sampling within the window change. Every arm
reads the same rows in the same order, so their networks compare directly. The run is only read.

  python python/tools/loop_replay.py --init runs/size_test2/wider/net.pt --last 410 \\
      --out runs/loop_replay/recent75 --recent-fraction 0.75 --recent-rows 210000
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import train as T  # noqa: E402


class RecentReplay(T.Replay):
    """Draws a fraction of each batch from recent rows and the rest uniformly from the whole window.

    With mode "window" the recent rows are the newest recent_rows, sampled uniformly. With mode
    "exp" a row's age in rows is drawn from an exponential distribution with mean recent_rows.
    """

    def __init__(self, n, capacity, fraction, recent_rows, mode="window"):
        super().__init__(n, capacity)
        self.fraction, self.recent_rows, self.mode = fraction, recent_rows, mode

    def indices(self, count, window, rng):
        window = min(window, self.size)
        offsets = rng.integers(0, window, count)
        if self.fraction > 0:
            recent = rng.random(count) < self.fraction
            chosen = int(recent.sum())
            if self.mode == "exp":
                ages = rng.exponential(self.recent_rows, chosen).astype(np.int64)
                offsets[recent] = np.minimum(ages, window - 1)
            else:
                offsets[recent] = rng.integers(0, min(self.recent_rows, window), chosen)
        return (self.head - 1 - offsets) % self.capacity

    def sample(self, count, window, rng):
        index = self.indices(count, window, rng)
        return self.raw[index], self.visits[index], self.ownership[index], self.prev_pass[index]

    def sample_with_reply(self, count, window, rng):
        index = self.indices(count, window, rng)
        return self.raw[index], self.visits[index], self.ownership[index], self.prev_pass[index], self.reply[index]


def held_out_rows(run, first, last, seed):
    """Held-out rows of generations first..last, the same for every arm."""
    rng = np.random.default_rng(seed)
    parts = [T.load_generation(run / "data" / f"gen_{g:05d}", g, rng)[1] for g in range(first, last + 1)]
    return np.concatenate(parts)


def weight_window(replay, ema, fraction, device):
    """Surprise weights for every row already in the buffer, normalized over the whole buffer."""
    count = replay.size
    index = (replay.head - count + np.arange(count)) % replay.capacity
    rows = np.zeros(count, dtype=[("raw", "<i2", (4, 9, 9)), ("visits", "<u2", (82,)),
                                  ("ownership", "i1", (9, 9)), ("prev_pass", "u1")])
    for name in ("raw", "visits", "ownership", "prev_pass"):
        rows[name] = getattr(replay, name)[index]
    replay.weight[index] = T.surprise_weights(T.policy_surprise(ema, rows, device), fraction)
    replay.weighted = True
    replay._cdf_key = None
    print(f"weighted the {count:,} rows already in the window", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "main")
    parser.add_argument("--init", type=Path, required=True, help="net.pt with 'variant', 'ema' and 'through'")
    parser.add_argument("--last", type=int, required=True, help="last generation to train on")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lr", type=float, default=T.LR)
    parser.add_argument("--recent-fraction", type=float, default=0.0, help="share of each batch from the newest rows")
    parser.add_argument("--recent-rows", type=int, default=210_000,
                        help="size of the recent pool, or the mean age with --recent-mode exp")
    parser.add_argument("--recent-mode", choices=("window", "exp"), default="window")
    parser.add_argument("--ema-decay", type=float, default=T.EMA_DECAY)
    parser.add_argument("--window-scale", type=float, default=1.0, help="multiplies the ladder's window size")
    parser.add_argument("--eval-gens", type=int, default=6, help="held-out positions from the last N generations")
    parser.add_argument("--min-rows", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--data-seed", type=int, default=7)
    parser.add_argument("--surprise-weight", type=float, default=0.0,
                        help="policy surprise weighting as in train.py, from --surprise-from on")
    parser.add_argument("--surprise-from", type=int, default=0,
                        help="first generation with surprise weights; the whole window is weighted then, "
                             "as the ladder did when it switched")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    torch.manual_seed(args.seed)

    rows_through = {}
    total = 0
    for line in (args.run / "metrics.jsonl").read_text().splitlines():
        record = json.loads(line)
        total += record.get("new_rows", 0)
        rows_through[record["generation"]] = total

    ckpt = torch.load(args.init, map_location=device, weights_only=False)
    variant, first = ckpt["variant"], ckpt["through"] + 1
    model = T.build_model(variant).to(device)
    model.load_state_dict(ckpt["ema"])
    ema = copy.deepcopy(model)
    T.LR = T.LR_START = args.lr  # train_steps reads these; warm-up is long past.
    T.EMA_DECAY = args.ema_decay
    optimizer = torch.optim.SGD(T.param_groups(model), lr=args.lr, momentum=T.MOMENTUM, nesterov=True)
    grad_norms = deque(maxlen=1000)
    state = {"steps": 100_000, "samples_trained": 10 ** 9}

    data_rng = np.random.default_rng(args.data_seed)
    train_rng = np.random.default_rng(args.seed)
    replay = (RecentReplay(9, T.WINDOW_MAX, args.recent_fraction, args.recent_rows, args.recent_mode)
              if args.recent_fraction > 0 else T.Replay(9, T.WINDOW_MAX))
    weighting = False
    holdout = T.Replay(9, T.HOLDOUT_CAPACITY)
    rows_total = rows_through[first - 1]
    loaded = T.reload_replay(args.run, replay, holdout, {"rows_total": rows_total, "generation": first},
                             args.min_rows, data_rng)
    print(f"{variant} from {args.init}: loaded {loaded:,} rows through generation {first - 1}", flush=True)

    started = time.time()
    log = []
    for generation in range(first, args.last + 1):
        path = args.run / "data" / f"gen_{generation:05d}"
        rows, _ = T.load_generation(path, generation, data_rng)
        if args.surprise_weight > 0 and generation >= args.surprise_from and not weighting:
            weight_window(replay, ema, args.surprise_weight, device)
            weighting = True
        weights = T.surprise_weights(T.policy_surprise(ema, rows, device), args.surprise_weight) if weighting else None
        replay.add(rows, T.next_visits(path, rows), weights)
        rows_total += len(rows)
        window = min(int(T.window_size(rows_total, args.min_rows) * args.window_scale), T.WINDOW_MAX)
        steps = T.TRAIN_SAMPLES_PER_ROW * len(rows) // T.BATCH
        info = T.train_steps(model, ema, optimizer, replay, window, steps, state, grad_norms, train_rng, device)
        log.append({"generation": generation, "window": window, "steps": steps, **info})
        print(f"generation {generation}: {steps} steps, window {window:,}, policy CE {info['train_policy_ce']:.4f}, "
              f"clip rate {info['clip_rate']:.3f}", flush=True)

    held = held_out_rows(args.run, args.last - args.eval_gens + 1, args.last, 12345)
    start_net = T.build_model(variant).to(device)
    start_net.load_state_dict(ckpt["ema"])
    result = {"variant": variant, "init": str(args.init), "first": first, "last": args.last,
              "settings": {"lr": args.lr, "recent_fraction": args.recent_fraction, "recent_rows": args.recent_rows,
                           "recent_mode": args.recent_mode, "ema_decay": args.ema_decay,
                           "window_scale": args.window_scale, "seed": args.seed,
                           "surprise_weight": args.surprise_weight, "surprise_from": args.surprise_from},
              "start": T.evaluate(start_net, held, device, limit=len(held)),
              "end": T.evaluate(ema, held, device, limit=len(held)),
              "minutes": (time.time() - started) / 60, "log": log}
    print(f"held-out policy KL {result['start']['policy_kl']:.4f} -> {result['end']['policy_kl']:.4f}, "
          f"score RMSE {result['start']['score_rmse']:.3f} -> {result['end']['score_rmse']:.3f} "
          f"on {len(held):,} positions", flush=True)
    T.export_net(ema, args.out / "net.bin")
    torch.save({"variant": variant, "ema": ema.state_dict(), "through": args.last}, args.out / "net.pt")
    (args.out / "result.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
