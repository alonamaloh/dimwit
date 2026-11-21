#!/usr/bin/env python
"""Trains a different network size on an existing run's data, then matches it.

The network sees the run's generations in order, with the same training recipe,
so the comparison is "same data, different architecture". The source run is
only read, and it can keep running.
"""
import argparse
import copy
import csv
import json
import subprocess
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
from check_parity import MAX_OWNERSHIP_ERROR, MAX_POLICY_TV, MAX_SCORE_ERROR, read_dump  # noqa: E402
from gonet.model import Config, Net, expected_score, export_weights, save_checkpoint  # noqa: E402


def check_engine_parity(model, weights, out, device):
    """The hand-written engine must agree with PyTorch for this architecture."""
    dump = out / "parity.bin"
    result = subprocess.run([str(ROOT / "build" / "nn_parity"), str(weights), str(dump)],
                            check=True, capture_output=True, text=True)
    print(result.stdout, end="", flush=True)
    passed = True
    for n, raw, glob, policy, ownership, score in read_dump(dump):
        with torch.no_grad():
            p, o = model(torch.from_numpy(raw.copy()).to(device),
                         torch.from_numpy(glob.copy()).to(device))
            s = expected_score(o)
        tv = 0.5 * (p.softmax(1) - torch.from_numpy(policy.copy()).to(device).softmax(1)).abs().sum(1).max().item()
        own = (o - torch.from_numpy(ownership.copy()).to(device)).abs().max().item()
        sc = (s - torch.from_numpy(score.copy()).to(device)).abs().max().item()
        ok = tv <= MAX_POLICY_TV and own <= MAX_OWNERSHIP_ERROR and sc <= MAX_SCORE_ERROR
        print(f"parity {n}x{n}: policy TV {tv:.2e}, ownership {own:.2e}, score {sc:.3f} {'ok' if ok else 'FAILED'}",
              flush=True)
        if n == 9:
            passed = ok
    dump.unlink()
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "runs" / "main")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--channels", type=int, default=128)
    parser.add_argument("--blocks", type=int, default=10)
    parser.add_argument("--gpool-blocks", type=int, nargs="+", default=[4, 7])
    parser.add_argument("--through", type=int, default=None, help="last generation to use")
    parser.add_argument("--min-rows", type=int, default=100_000)
    parser.add_argument("--pairs", type=int, default=300)
    parser.add_argument("--visits", type=int, default=100)
    parser.add_argument("--seed", type=int, default=5)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    source_state = json.loads((args.source / "state.json").read_text())
    through = source_state["generation"] - 1 if args.through is None else args.through
    with open(args.source / "ladder.csv", newline="") as f:
        row = next(r for r in csv.DictReader(f) if int(r["generation"]) == through)
    reference = args.source / "nets" / Path(source_state["best_history"][int(row["net"])]).name
    print(f"replaying generations 0-{through}; reference network {reference.name}", flush=True)

    cfg = Config(channels=args.channels, blocks=args.blocks, gpool_blocks=tuple(args.gpool_blocks))
    model = Net(cfg).to(device)
    ema = copy.deepcopy(model)
    optimizer = torch.optim.SGD(T.param_groups(model), lr=T.LR_START, momentum=T.MOMENTUM, nesterov=True)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    replay = T.Replay(source_state["size"], T.WINDOW_MAX)
    state = {"steps": 0, "samples_trained": 0}
    grad_norms = deque(maxlen=1000)
    rows_total = bucket = 0
    window = args.min_rows
    started = time.time()
    for generation in range(through + 1):
        rows, _ = T.load_generation(args.source / "data" / f"gen_{generation:05d}", generation, rng)
        replay.add(rows)
        rows_total += len(rows)
        bucket += T.TRAIN_SAMPLES_PER_ROW * len(rows)
        if rows_total < args.min_rows or bucket < T.BATCH:
            continue
        window = T.window_size(rows_total, args.min_rows)
        steps = bucket // T.BATCH
        bucket -= steps * T.BATCH
        info = T.train_steps(model, ema, optimizer, replay, window, steps, state, grad_norms, rng, device)
        if generation % 5 == 0 or generation == through:
            print(f"gen {generation}: rows {rows_total:,}, steps {state['steps']:,}, "
                  f"policy CE {info['train_policy_ce']:.3f}, ownership CE {info['train_ownership_ce']:.4f}, "
                  f"clip {info['clip_rate']:.3f}, {(time.time() - started) / 60:.1f} min", flush=True)

    T.reestimate_batch_norm(ema, replay, window, rng, device)
    weights = args.out / "net.bin"
    export_weights(ema, weights)
    save_checkpoint(ema, args.out / "net.pt", through=through, reference=str(reference))
    if not check_engine_parity(ema, weights, args.out, device):
        sys.exit("the engine does not match PyTorch for this architecture on 9x9")

    match_json = args.out / "match.json"
    match = subprocess.run([str(ROOT / "build" / "match"), "--a", str(weights), "--b", str(reference),
                            "--pairs", str(args.pairs), "--visits", str(args.visits),
                            "--seed", str(args.seed + 1000), "--json", str(match_json)],
                           check=True, capture_output=True, text=True)
    print(f"{args.blocks}x{args.channels} vs {reference.name} at equal visits: {match.stdout}", end="", flush=True)
    (args.out / "result.json").write_text(json.dumps({
        "through": through, "reference": str(reference), "blocks": args.blocks, "channels": args.channels,
        "steps": state["steps"], "minutes": (time.time() - started) / 60,
        "match": json.loads(match_json.read_text())}, indent=1) + "\n")
    print("shadow training finished", flush=True)


if __name__ == "__main__":
    main()
