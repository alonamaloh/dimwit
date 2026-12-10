#!/usr/bin/env python
"""Trains a network from scratch on a history from build_history.py, in order (the user's plan, 2026-12-10: test
the capturing-race inputs in a network that learns with them from the start).

The history is visited step by step (a step is one generation of the source runs) as the ladder saw it: each step
adds its rows to a window of the newest --window rows per size and trains --samples-per-row samples per new row,
each batch of one size, sizes in proportion to the step's new rows, rows uniformly from that size's window, the
ladder's random symmetries, losses, clipping and weight averaging (train.train_steps). The learning rate warms up,
then follows a cosine from --lr to --lr-min over the whole run.

Batches are a fixed function of (--seed, step, batch number), assembled by worker processes from memory-mapped files
and handed over in order, so two networks trained with the same seed see exactly the same batches. With --race 1 the
network is the --variant one plus the race planes (gonet/race.py); its other weights start identical to the
--race 0 network's (same seed), the race inputs' stem weights at their default random initialization.

Writes OUT/log.jsonl (a line per step), OUT/checkpoint.pt every --save-every steps (resumes from it), and
OUT/final.pt (the weight average, for race_eval.py) at the end.

  python python/tools/scratch_train.py --history runs/history --race 1 --out runs/scratch/race
"""
import argparse
import copy
import json
import math
import multiprocessing as mp
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "tools"))
import train as T  # noqa: E402
from build_history import open_history  # noqa: E402

BASE = "swiglu_b14_c192_h288_chain_reply_score_ladder_soft_m361"


def worker(history, sizes, jobs, results):
    data = {n: open_history(history, n)[1] for n in sizes}
    while True:
        job = jobs.get()
        if job is None:
            return
        seq, n, index = job
        index = np.sort(index)  # Sequential reads where rows are close; the trainer does not depend on the order.
        d = data[n]
        results.put((seq, (np.asarray(d["raw"][index], np.int16), np.asarray(d["visits"][index]),
                           np.asarray(d["ownership"][index]), np.asarray(d["prev_pass"][index]),
                           np.asarray(d["reply"][index]))))


class Schedule:
    """The run's batches in order: for each step, its number of batches and each batch's (size, rows)."""

    def __init__(self, steps, window, samples_per_row, seed):
        self.plan = []  # (step, batches, {n: (low, high, share)})
        bucket = 0
        ends = {}
        for k, s in enumerate(steps):
            new = {int(n): b - a for n, (a, b) in s["rows"].items()}
            for n, (a, b) in s["rows"].items():
                ends[int(n)] = b
            total = sum(new.values())
            bucket += samples_per_row * total
            batches = bucket // T.BATCH
            bucket -= batches * T.BATCH
            bounds = {n: (max(0, ends[n] - window), ends[n], new[n] / total) for n in new if new[n] > 0}
            self.plan.append((k, batches, bounds))
        self.seed = seed
        self.total_batches = sum(b for _, b, _ in self.plan)

    def jobs(self, first_step):
        seq = 0
        for k, batches, bounds in self.plan:
            if k < first_step:
                continue
            rng = np.random.default_rng([self.seed, k])
            sizes = sorted(bounds)
            p = np.array([bounds[n][2] for n in sizes])
            for _ in range(batches):
                n = sizes[rng.choice(len(sizes), p=p)]
                low, high, _ = bounds[n]
                yield seq, n, rng.integers(low, high, T.BATCH)
                seq += 1


class Source:
    """Stands in for the replay buffer in train.train_steps: returns the scheduled batches in order."""

    def __init__(self, history, sizes, schedule, first_step, workers, prefetch):
        ctx = mp.get_context("spawn")
        self.jobs, self.results = ctx.Queue(), ctx.Queue(maxsize=prefetch * 2)
        self.procs = [ctx.Process(target=worker, args=(str(history), sizes, self.jobs, self.results), daemon=True)
                      for _ in range(workers)]
        for p in self.procs:
            p.start()
        self.pending, self.next_seq, self.ready = schedule.jobs(first_step), 0, {}
        self.submitted = 0
        for _ in range(prefetch):
            self._submit()

    def _submit(self):
        job = next(self.pending, None)
        if job is not None:
            self.jobs.put(job)
            self.submitted += 1

    def sample_with_reply(self, count, window, rng):
        while self.next_seq not in self.ready:
            seq, batch = self.results.get()
            self.ready[seq] = batch
        batch = self.ready.pop(self.next_seq)
        self.next_seq += 1
        self._submit()
        return batch

    def close(self):
        for _ in self.procs:
            self.jobs.put(None)


def build(race, seed, device):
    torch.manual_seed(seed)
    base = T.build_model(BASE)
    if not race:
        return base.to(device), BASE
    variant = BASE + "_race"
    torch.manual_seed(seed + 1)
    model = T.build_model(variant)
    weights = base.state_dict()
    stem = model.state_dict()["stem.weight"].clone()
    stem[:, :weights["stem.weight"].shape[1]] = weights["stem.weight"]
    weights["stem.weight"] = stem
    model.load_state_dict(weights)
    return model.to(device), variant


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--race", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--lr-min", type=float, default=0.001)
    parser.add_argument("--samples-per-row", type=int, default=4)
    parser.add_argument("--window", type=int, default=2_900_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--prefetch", type=int, default=24)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--eval-rows", type=int, default=4000, help="rows of the general test set logged per save")
    parser.add_argument("--sets", type=Path, default=ROOT / "runs" / "race_replay" / "sets")
    parser.add_argument("--smoke", type=int, default=0, help="tests only: at most this many batches per step")
    parser.add_argument("--gpu-fraction", type=float, default=0.75,
                        help="cap on this process's share of GPU memory, leaving room for the play pages' engines")
    parser.add_argument("--micro-points", type=int, default=256 * 13 * 13,
                        help="board points per forward/backward part (train.MICRO_BATCH_POINTS); smaller parts need "
                             "less GPU memory and give the same step")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    if args.gpu_fraction < 1:
        torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    T.AMP_DTYPE = torch.bfloat16
    T.MICRO_BATCH_POINTS = args.micro_points
    steps = json.loads((args.history / "steps.json").read_text())
    sizes = sorted({int(n) for s in steps for n in s["rows"]})
    schedule = Schedule(steps, args.window, args.samples_per_row, args.seed)
    if args.smoke:
        schedule.plan = [(k, min(b, args.smoke), bd) for k, b, bd in schedule.plan]
        schedule.total_batches = sum(b for _, b, _ in schedule.plan)
    total_samples = schedule.total_batches * T.BATCH

    model, variant = build(args.race, args.seed, device)
    ema = copy.deepcopy(model)
    optimizer = torch.optim.SGD(T.param_groups(model), lr=args.lr, momentum=T.MOMENTUM, nesterov=True)
    grad_norms = deque(maxlen=1000)
    state = {"steps": 0, "samples_trained": 0}
    first_step = 0
    ckpt_path = out / "checkpoint.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        assert ck["variant"] == variant
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        optimizer.load_state_dict(ck["optimizer"])
        grad_norms.extend(ck["grad_norms"])
        state, first_step = ck["state"], ck["next_step"]
        print(f"resuming at step {first_step} of {len(steps)}", flush=True)
    general = np.load(args.sets / "general.npy")[: args.eval_rows]
    print(f"{variant}: {sum(p.numel() for p in model.parameters()):,} parameters; {len(steps)} steps, "
          f"{schedule.total_batches:,} batches ({total_samples:,} samples); sizes {sizes}", flush=True)

    source = Source(args.history, sizes, schedule, first_step, args.workers, args.prefetch)
    log = open(out / "log.jsonl", "a")
    rng = np.random.default_rng(args.seed)  # Unused by the source; train_steps passes it along.
    started = time.time()
    for k, batches, bounds in schedule.plan[first_step:]:
        t0 = time.time()
        progress = state["samples_trained"] / total_samples
        T.LR = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * min(1.0, progress)))
        record = {"step": k, "label": steps[k]["label"], "batches": batches, "lr": T.LR}
        if batches > 0:
            record["train"] = T.train_steps(model, ema, optimizer, source, None, batches, state, grad_norms, rng,
                                            device)
        record["minutes"] = (time.time() - t0) / 60
        last = k == len(steps) - 1
        if (k + 1) % args.save_every == 0 or last:
            record["general"] = T.evaluate(ema, general, device)
            torch.save({"variant": variant, "model": model.state_dict(), "ema": ema.state_dict(),
                        "optimizer": optimizer.state_dict(), "grad_norms": list(grad_norms), "state": state,
                        "next_step": k + 1}, ckpt_path)
            torch.save({"variant": variant, "ema": ema.state_dict(), "step": k}, out / f"ema_{k:04d}.pt")
            g = record["general"]
            print(f"step {k} ({steps[k]['label'][0]}): {state['steps']:,} batches, lr {T.LR:.4f}, general KL "
                  f"{g['policy_kl']:.4f}, ownership CE {g['ownership_ce']:.4f}; "
                  f"{(time.time() - started) / 3600:.2f} h", flush=True)
        log.write(json.dumps(record) + "\n")
        log.flush()
    torch.save({"variant": variant, "ema": ema.state_dict()}, out / "final.pt")
    source.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
