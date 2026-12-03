#!/usr/bin/env python
"""Replays the ladder's training on games it already played, with other training settings.

Starts from a network trained through some generation (for example a size test's net.pt), then
trains on each later generation in order, as the ladder does: the same steps per new row, window
and weight averaging. Only the learning rate and the sampling within the window change. Every arm
reads the same rows in the same order, so their networks compare directly. The run is only read.

  python python/tools/loop_replay.py --init runs/size_test2/wider/net.pt --last 410 \\
      --out runs/loop_replay/recent75 --recent-fraction 0.75 --recent-rows 210000

With --variant and --first instead of --init, it trains a fresh network from generation --first on,
and --ladder-schedule follows the ladder's own learning rate (with its warm-up) and surprise
weighting generation by generation, from metrics.jsonl. --bf16 trains under bfloat16 autocast.
A checkpoint every --checkpoint-every generations lets --resume continue after a crash, and
--export-every writes the averaged network to out/nets/ along the way.

  python python/tools/loop_replay.py --variant swiglu_b14_c192_h288_chain_reply_score_ladder_soft \\
      --first 50 --last 675 --ladder-schedule --bf16 --out runs/replay_c192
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
    n = replay.n
    rows = np.zeros(count, dtype=[("raw", "<i2", (4, n, n)), ("visits", "<u2", (n * n + 1,)),
                                  ("ownership", "i1", (n, n)), ("prev_pass", "u1")])
    for name in ("raw", "visits", "ownership", "prev_pass"):
        rows[name] = getattr(replay, name)[index]
    replay.weight[index] = T.surprise_weights(T.policy_surprise(ema, rows, device), fraction)
    replay.weighted = True
    replay._cdf_key = None
    print(f"weighted the {count:,} rows already in the window", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "main")
    parser.add_argument("--init", type=Path, help="net.pt with 'variant', 'ema' and 'through'")
    parser.add_argument("--variant", help="train a fresh network of this variant instead of --init")
    parser.add_argument("--first", type=int, help="with --variant: the first generation to train on")
    parser.add_argument("--ladder-schedule", action="store_true",
                        help="the ladder's learning rate and surprise weight at each generation")
    parser.add_argument("--bf16", action="store_true", help="bfloat16 autocast for the forward pass")
    parser.add_argument("--fp16", action="store_true", help="float16 autocast with loss scaling")
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--export-every", type=int, default=50)
    parser.add_argument("--resume", action="store_true", help="continue from out/checkpoint.pt")
    parser.add_argument("--eval-every", type=int, default=10,
                        help="every N generations, held-out metrics next to the ladder's logged ones")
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
    parser.add_argument("--size", type=int, default=9, help="the run's board size")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--data-seed", type=int, default=7)
    parser.add_argument("--surprise-weight", type=float, default=0.0,
                        help="policy surprise weighting as in train.py, from --surprise-from on")
    parser.add_argument("--surprise-from", type=int, default=0,
                        help="first generation with surprise weights; the whole window is weighted then, "
                             "as the ladder did when it switched")
    args = parser.parse_args()
    if (args.init is None) == (args.variant is None) or (args.variant is not None and args.first is None):
        sys.exit("give --init (optionally with --first), or --variant with --first")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.bf16 and args.fp16:
        sys.exit("--bf16 or --fp16, not both")
    if args.bf16:
        T.AMP_DTYPE = torch.bfloat16
    if args.fp16:
        T.AMP_DTYPE = torch.float16
    device = "cuda"
    torch.manual_seed(args.seed)

    rows_through, schedule, ladder_holdout = {}, {}, {}
    total = 0
    for line in (args.run / "metrics.jsonl").read_text().splitlines():
        record = json.loads(line)
        ladder_holdout[record["generation"]] = record.get("holdout")
        total += record.get("new_rows", 0)
        rows_through[record["generation"]] = total
        lr = record.get("lr")
        schedule[record["generation"]] = (T.LR if lr is None else lr, record.get("surprise_weight") or 0.0)
    if args.ladder_schedule:  # Surprise weighting starts where the ladder's did.
        args.surprise_from = min((g for g, (_, w) in schedule.items() if w > 0), default=10 ** 9)
        args.surprise_weight = max((w for _, w in schedule.values()), default=0.0)

    # With --first, training restarts the ladder's recipe at that generation (warm-up, empty window),
    # from fresh weights (--variant) or from --init's weights; otherwise it continues --init's run.
    fresh = args.first is not None
    if args.variant is not None:
        ckpt, variant = None, args.variant
        model = T.build_model(variant).to(device)
    else:
        ckpt = torch.load(args.init, map_location=device, weights_only=False)
        variant = ckpt["variant"]
        model = T.build_model(variant).to(device)
        model.load_state_dict(ckpt["ema"])
    first = args.first if fresh else ckpt["through"] + 1
    ema = copy.deepcopy(model)
    if not fresh or not args.ladder_schedule:
        T.LR = T.LR_START = args.lr  # train_steps reads these; for --init, warm-up is long past.
    T.EMA_DECAY = args.ema_decay
    optimizer = torch.optim.SGD(T.param_groups(model), lr=T.LR, momentum=T.MOMENTUM, nesterov=True)
    grad_norms = deque(maxlen=1000)
    # A fresh network warms up as the ladder's did; one from --init is past warm-up.
    state = {"steps": 0, "samples_trained": 0} if fresh else {"steps": 100_000, "samples_trained": 10 ** 9}

    data_rng = np.random.default_rng(args.data_seed)
    train_rng = np.random.default_rng(args.seed)
    replay = (RecentReplay(args.size, T.WINDOW_MAX, args.recent_fraction, args.recent_rows, args.recent_mode)
              if args.recent_fraction > 0 else T.Replay(args.size, T.WINDOW_MAX))
    weighting = False
    holdout = T.Replay(args.size, T.HOLDOUT_CAPACITY)
    rows_total = rows_through.get(first - 1, 0)  # 0 when the replay starts at the run's first generation
    start_at, log = first, []
    checkpoint = args.out / "checkpoint.pt"
    if args.resume and checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        optimizer.load_state_dict(saved["optimizer"])
        state, log = saved["state"], saved["log"]
        grad_norms.extend(saved["grad_norms"])
        start_at = saved["through"] + 1
        rows_total = rows_through[saved["through"]]
        # Refill the window from the generations before start_at, never before first.
        need = T.window_size(rows_total, args.min_rows)
        back, have = start_at, 0
        while back > first and have < need:
            back -= 1
            have += rows_through[back] - rows_through[back - 1]
        weighting = args.surprise_weight > 0 and saved["through"] >= args.surprise_from
        for g in range(back, start_at):
            path = args.run / "data" / f"gen_{g:05d}"
            rows, held_rows = T.load_generation(path, g, data_rng)
            weights = (T.surprise_weights(T.policy_surprise(ema, rows, device), args.surprise_weight)
                       if weighting else None)
            replay.add(rows, T.next_visits(path, rows), weights)
            holdout.add(held_rows)
        print(f"resumed after generation {saved['through']}: window refilled from generations {back}-{start_at - 1} "
              f"({replay.size:,} rows)", flush=True)
    elif fresh:
        print(f"{variant} from {args.init or 'fresh weights'}: training on generations {first}-{args.last}"
              f"{' with the ladder schedule' if args.ladder_schedule else ''}{', bf16' if args.bf16 else ''}"
              f"{', fp16' if args.fp16 else ''}",
              flush=True)
    else:
        loaded = T.reload_replay(args.run, replay, holdout, {"rows_total": rows_total, "generation": first},
                                 args.min_rows, data_rng)
        print(f"{variant} from {args.init}: loaded {loaded:,} rows through generation {first - 1}", flush=True)

    started = time.time()
    eval_rng = np.random.default_rng(args.seed + 1000)
    diagnostics = args.out / "diagnostics.jsonl"
    for generation in range(start_at, args.last + 1):
        if args.ladder_schedule:
            T.LR = schedule[generation][0]
        path = args.run / "data" / f"gen_{generation:05d}"
        rows, held_rows = T.load_generation(path, generation, data_rng)
        holdout.add(held_rows)  # As the ladder's own held-out pool, by the same game hash.
        if args.surprise_weight > 0 and generation >= args.surprise_from and not weighting:
            weight_window(replay, ema, args.surprise_weight, device)
            weighting = True
        weights = T.surprise_weights(T.policy_surprise(ema, rows, device), args.surprise_weight) if weighting else None
        replay.add(rows, T.next_visits(path, rows), weights)
        rows_total += len(rows)
        window = min(int(T.window_size(rows_total, args.min_rows) * args.window_scale), T.WINDOW_MAX)
        steps = T.TRAIN_SAMPLES_PER_ROW * len(rows) // T.BATCH
        info = T.train_steps(model, ema, optimizer, replay, window, steps, state, grad_norms, train_rng, device)
        log.append({"generation": generation, "window": window, "steps": steps, "lr": T.LR, **info})
        print(f"generation {generation}: {steps} steps, window {window:,}, lr {T.LR:g}, policy CE "
              f"{info['train_policy_ce']:.4f}, clip rate {info['clip_rate']:.3f}, "
              f"{(time.time() - started) / 60:.1f} min", flush=True)
        if args.eval_every and (generation % args.eval_every == 0 or generation == args.last):
            # A 20,000-row sample of the held-out pool, as the ladder logged for its network then.
            mine = T.evaluate(ema, T.holdout_rows(holdout, eval_rng), device)
            ladder = ladder_holdout.get(generation)
            entry = {"generation": generation, "replay": mine, "ladder": ladder}
            with open(diagnostics, "a") as f:
                f.write(json.dumps(entry) + "\n")
            log[-1]["holdout"] = mine
            text = (f"  held-out at {generation}: policy KL {mine['policy_kl']:.4f}, ownership CE "
                    f"{mine['ownership_ce']:.4f}, score RMSE {mine['score_rmse']:.3f}")
            if ladder:
                text += (f" | ladder's network then: {ladder['policy_kl']:.4f}, {ladder['ownership_ce']:.4f}, "
                         f"{ladder['score_rmse']:.3f}")
            print(text, flush=True)
        if args.export_every and generation % args.export_every == 0:
            (args.out / "nets").mkdir(exist_ok=True)
            T.export_net(ema, args.out / "nets" / f"net_{generation:05d}.bin")
        if args.checkpoint_every and (generation % args.checkpoint_every == 0 or generation == args.last):
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                        "state": state, "log": log, "grad_norms": list(grad_norms), "through": generation,
                        "variant": variant}, checkpoint.with_suffix(".tmp"))
            checkpoint.with_suffix(".tmp").replace(checkpoint)

    held = held_out_rows(args.run, args.last - args.eval_gens + 1, args.last, 12345)
    if fresh:  # The reference is the ladder's own network.
        main = torch.load(args.run / "latest.pt", map_location=device, weights_only=False)
        start_net = T.build_model(main["state"]["variant"]).to(device)
        start_net.load_state_dict(main["ema"])
    else:
        start_net = T.build_model(variant).to(device)
        start_net.load_state_dict(ckpt["ema"])
    result = {"variant": variant, "init": str(args.init), "first": first, "last": args.last,
              "fresh": fresh, "ladder_schedule": args.ladder_schedule, "bf16": args.bf16, "fp16": args.fp16,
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
