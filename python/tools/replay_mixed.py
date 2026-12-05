#!/usr/bin/env python
"""Redoes a combined ladder's training from a checkpoint at another learning rate, on the games it already played
(the user's request, 2026-12-04: the combined ladder as if it had trained at 0.002 from the start).

For every finished generation of RUN, in order: add its games to the per-size buffers (surprise weights from the
replayed network, as the ladder does), train the recorded number of steps on the recorded windows, export a candidate
per size and gate it against the replay's best (the ladder's gate: 100 pairs per size, kept unless the mean margin is
below -2 SE). At --check-at, a 1,600-game check per size of the replay's best against the starting networks
(RUN/nets/net{N}_00000.bin), then the life-and-death tests (runs/ld_bench, runs/ld_bench9) of that best.
The self-play games are the ones RUN played: only the training, gates and tests are redone.

  python python/tools/replay_mixed.py --run runs/mixed --init runs/mixed_c192/checkpoint.pt --lr 0.002 \\
      --out runs/mixed/replay002 --through 13 --check-at 10

OUT/checkpoint.pt holds the final weights, optimizer and the replay's best network files ("best"), for
mixed_ladder.py --reset-from. OUT/replay.jsonl has one line per generation.
"""
import argparse
import copy
import json
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
import train as T  # noqa: E402
import mixed_ladder as M  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--through", type=int, required=True, help="the last generation to replay")
    parser.add_argument("--check-at", type=int, default=10, help="after this generation: checks and life-and-death tests")
    parser.add_argument("--check-pairs", type=int, default=800)
    parser.add_argument("--windows", default="", help="SIZE:ROWS,... fixed training windows instead of the recorded ones")
    parser.add_argument("--tag", default="r002", help="names the life-and-death result files")
    args = parser.parse_args()
    run, out = args.run, args.out
    (out / "nets").mkdir(parents=True, exist_ok=True)
    assert not (out / "checkpoint.pt").exists(), "this replay is done"
    device = "cuda"
    T.LR = args.lr
    T.AMP_DTYPE = torch.bfloat16

    state0 = json.loads((run / "state.json").read_text())
    sizes = state0["sizes"]
    seed_runs = {int(n): (Path(p), g) for n, (p, g) in state0["seed_runs"].items()}
    metrics = {}
    for line in open(run / "metrics.jsonl"):
        r = json.loads(line)
        metrics[r["generation"]] = r
    assert all(g in metrics for g in range(args.through + 1)), "a generation to replay has no record"
    ladder_args = json.loads((run / "replay_args.json").read_text())  # The ladder's settings, written by the caller.

    class A:  # The ladder's match settings, per size.
        pass
    margs = A()
    margs.engine_dir, margs.match_visits, margs.match_pairs = ROOT / "build", 100, 100
    margs.policy_temperature, margs.uniform_prior = ladder_args["policy_temperature"], ladder_args["uniform_prior"]
    margs.exploration = {int(k): v for k, v in ladder_args["exploration"].items()}

    init = torch.load(args.init, map_location="cpu", weights_only=False)
    variant = init["variant"]
    model = T.build_model(variant).to(device)
    weights = init.get("ema") or init["model"]
    model.load_state_dict(weights)
    ema = copy.deepcopy(model)
    optimizer = torch.optim.SGD(T.param_groups(model), lr=args.lr, momentum=T.MOMENTUM, nesterov=True)
    optimizer.load_state_dict(init["optimizer"])
    for group in optimizer.param_groups:
        group["lr"] = args.lr
    grad_norms = deque(init.get("grad_norms", []), maxlen=1000)
    state = {"steps": init["state"]["steps"], "samples_trained": 10 ** 9}
    rng = np.random.default_rng(12345)

    def weigh(rows):
        return T.surprise_weights(T.policy_surprise(ema, rows, device), ladder_args["surprise_weight"])

    # The buffers as at the start: seed rows (oldest first), enough for the largest window used.
    fixed = {int(k): int(v) for k, v in (w.split(":") for w in args.windows.split(",") if w)}
    window_max = {int(k): max(v, fixed.get(int(k), 0)) for k, v in ladder_args["window_max"].items()}
    replays = {n: T.Replay(n, window_max[n], np.uint8) for n in sizes}
    recent_held = {n: deque(maxlen=T.SCALE_GENERATIONS) for n in sizes}
    begin = time.time()
    for n in sizes:
        need = fixed.get(n) or max(metrics[g]["sizes"][str(n)]["window"] for g in range(args.through + 1))
        seed_run, last = seed_runs[n]
        parts, count = [], 0
        for g in range(last, -1, -1):
            path = seed_run / "data" / f"gen_{g:05d}"
            if not path.exists():
                continue
            train_rows, _ = T.load_generation(path, g, rng)
            parts.append((path, g, train_rows, T.next_visits(path, train_rows)))
            count += len(train_rows)
            if count >= need:
                break
        for path, g, train_rows, reply in reversed(parts):
            replays[n].add(train_rows, reply, weigh(train_rows))
        for path, g, _, _ in parts[:T.SCALE_GENERATIONS][::-1]:
            recent_held[n].append(M.load_held(path, g))
        print(f"{n}x{n}: {count:,} seed rows from {len(parts)} generations ({time.time() - begin:.0f} s)", flush=True)
        del parts

    best = {n: str(run / "nets" / f"net{n}_00000.bin") for n in sizes}
    log = open(out / "replay.jsonl", "a")
    for g in range(args.through + 1):
        started = time.time()
        record = {"generation": g, "lr": args.lr, "sizes": {}}
        for n in sizes:
            path = run / f"data{n}" / f"gen_{g:05d}"
            train_rows, held_rows = T.load_generation(path, g, rng)
            replays[n].add(train_rows, T.next_visits(path, train_rows), weigh(train_rows))
            recent_held[n].append(held_rows)
        windows = {n: fixed.get(n) or metrics[g]["sizes"][str(n)]["window"] for n in sizes}
        steps = metrics[g]["train"]["steps"]
        mixed = M.Mixed(replays, windows, {n: 1.0 for n in sizes}, rng)
        record["train"] = T.train_steps(model, ema, optimizer, mixed, None, steps, state, grad_norms, rng, device)
        torch.cuda.empty_cache()
        ema.eval()
        gates, candidates = {}, {}
        for n in sizes:
            candidates[n] = out / "nets" / f"net{n}_{g + 1:05d}.bin"
            T.export_net(ema, candidates[n], T.export_scale(ema, list(recent_held[n]), M.KOMI[n], device), n)
        torch.cuda.empty_cache()
        for n in sizes:
            sa = copy.copy(margs)
            sa.size, sa.exploration = n, margs.exploration[n]
            gates[n] = T.play_match(out, candidates[n], best[n], sa, 7 + 1000 * n + g)
            record["sizes"][str(n)] = {"gate": gates[n], "window": windows[n]}
        margin = float(np.mean([gates[n]["mean_margin_a"] for n in sizes]))
        se = float(np.sqrt(sum(gates[n]["standard_error"] ** 2 for n in sizes)) / len(sizes))
        accepted = margin >= -2 * se
        if accepted:
            best = {n: str(candidates[n]) for n in sizes}
        record.update(gate={"mean_margin": margin, "standard_error": se, "accepted": accepted}, best=best,
                      minutes=(time.time() - started) / 60)
        print(f"replay gen {g}: " + ", ".join(f"{n}x{n} gate {gates[n]['mean_margin_a']:+.2f} +/- "
                                               f"{gates[n]['standard_error']:.2f}" for n in sizes)
              + f"; mean {margin:+.2f} +/- {se:.2f} {'accepted' if accepted else 'REJECTED'}, "
              f"{record['minutes']:.1f} min", flush=True)

        if g == args.check_at:
            record["checks"] = {}
            for n in sizes:
                sa = copy.copy(margs)
                sa.size, sa.exploration = n, margs.exploration[n]
                match = T.play_match(out, Path(best[n]), run / "nets" / f"net{n}_00000.bin", sa,
                                     100_000_000 + g, args.check_pairs)
                record["checks"][str(n)] = match
                print(f"replay check {n}x{n}: generation {g} vs the start: {match['mean_margin_a']:+.2f} +/- "
                      f"{match['standard_error']:.2f} points, {match['wins_a']}-{match['wins_b']}-{match['draws']}",
                      flush=True)
            for bench, n in (("ld_bench", 13), ("ld_bench9", 9)):
                for r, visits in ((1, "2,400,4000"), (2, "400,4000"), (3, "400,4000")):
                    result = ROOT / "runs" / bench / f"results_{args.tag}g{g}_r{r}.jsonl"
                    if not result.exists():
                        subprocess.run([sys.executable, str(ROOT / "runs" / bench / "run.py"), str(result),
                                        f"{args.tag}g{g}={best[n]}", "--visits", visits], check=True, cwd=ROOT)
            print(f"replay life-and-death tests done (results_{args.tag}g{g}_r*.jsonl)", flush=True)
        log.write(json.dumps(record) + "\n")
        log.flush()

    torch.save({"variant": variant, "model": model.state_dict(), "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(), "grad_norms": list(grad_norms),
                "state": {"variant": variant, "steps": state["steps"]}, "best": {str(n): best[n] for n in sizes},
                "lr": args.lr, "through": args.through, "windows": fixed}, out / "checkpoint.pt")
    print(f"done: {out / 'checkpoint.pt'}; best {best}", flush=True)


if __name__ == "__main__":
    main()
