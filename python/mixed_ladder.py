#!/usr/bin/env python
"""The combined ladder (the user's plan, 2026-12-04): one network plays and learns several board sizes at once.

Each generation, the best network plays its share of self-play games on every size (by default 500 games of 13x13
and 1,000 of 9x9, about the same number of positions), with the single-size ladders' settings per size (life and
death start positions included). Each size keeps its own replay buffer and held-out games; every training batch
is one size, chosen by --shares. Then the candidate is exported once per size and gated on every size; the gate
uses the mean of the per-size margins, keeping the candidate unless that mean is below -2 standard errors (the
same fail-safe as the single-size ladders). Every --check-every generations a large progress match per size.

Starts from a trained checkpoint (--init, e.g. runs/mixed_c192/checkpoint.pt) and, until it has data of its own,
fills each replay buffer from an earlier single-size ladder (--seed-run SIZE:RUN:LAST). Resumes from RUN/latest.pt.
To stop: touch RUN/STOP (it stops after the generation).

Files: RUN/data{N}/gen_*, RUN/nets/net{N}_*.bin, RUN/swings{N}/, RUN/branch_positions{N}.txt, RUN/metrics.jsonl,
RUN/checks{N}.jsonl, RUN/ladder.csv, RUN/latest.pt, RUN/state.json, RUN/selfplay.log, RUN/match.log.
"""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import shutil
import signal
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import train as T  # noqa: E402

KOMI = {9: 7.0, 13: 7.5, 19: 7.5}
# Local games per chunk, by size, for sizes other machines share: remote games are counted again after each chunk.
# 19x19 only; 13x13 games are quick, so this machine plays its whole shortfall at once.
LOCAL_CHUNK = {19: 200}
REMOTE_MAX_AGE = 5  # Remote games may come from networks this many generations older than the current one (user, 2026-12-08).


def per_size(text, cast, sizes):
    """'a,b' -> {size: value}, one value per size in order (a single value applies to all)."""
    values = [cast(v) for v in str(text).split(",")]
    if len(values) == 1:
        values = values * len(sizes)
    if len(values) != len(sizes):
        sys.exit(f"expected {len(sizes)} values in {text!r}")
    return dict(zip(sizes, values))


class SizeArgs:
    """The view of the arguments that train.py's helpers (play_match, search_flags) expect, for one size."""

    def __init__(self, args, n):
        self.size, self.engine_dir, self.match_visits = n, args.engine_dir, args.match_visits
        self.match_pairs, self.policy_temperature = args.match_pairs, args.policy_temperature
        self.uniform_prior, self.exploration = args.uniform_prior, args.exploration[n]


class Mixed:
    """Stands in for train.py's Replay in train_steps: each call picks a size by its share, then samples that
    size's own window."""

    def __init__(self, replays, windows, shares, rng):
        self.replays, self.windows, self.rng = replays, windows, rng
        self.sizes = list(replays)
        p = np.array([shares[n] for n in self.sizes], np.float64)
        self.p = p / p.sum()

    def pick(self):
        return self.sizes[self.rng.choice(len(self.sizes), p=self.p)]

    def sample_with_reply(self, count, window, rng):
        n = self.pick()
        return self.replays[n].sample_with_reply(count, self.windows[n], rng)

    def sample(self, count, window, rng):
        n = self.pick()
        return self.replays[n].sample(count, self.windows[n], rng)


def sources(run, n, generation, seed_runs):
    """Generation folders of size n, newest first: this run's own, then the seed ladder's, as
    (data path, swings folder, generation number for the held-out split)."""
    for g in range(generation - 1, -1, -1):
        yield run / f"data{n}" / f"gen_{g:05d}", run / f"swings{n}", g
    if n in seed_runs:
        seed_run, last = seed_runs[n]
        for g in range(last, -1, -1):
            yield seed_run / "data" / f"gen_{g:05d}", seed_run / "swings", g


def recorded_rows(run, n=None):
    """{generation: training rows} from a run's metrics.jsonl (a single-size ladder's, or this ladder's for size n)."""
    rows = {}
    path = run / "metrics.jsonl"
    if path.exists():
        for line in open(path):
            r = json.loads(line)
            if n is None:
                rows[r["generation"]] = r["new_rows"]
            elif str(n) in r["sizes"]:  # A size added later has no rows in the generations before it.
                rows[r["generation"]] = r["sizes"][str(n)]["new_rows"]
    return rows


def plan_load(run, n, generation, seed_runs, want):
    """The generation folders whose rows fill a window of `want` rows, OLDEST first, chosen from the recorded row
    counts, so they can go straight into the buffer one at a time (holding them all first would double the memory)."""
    counts = recorded_rows(run, n)
    if n in seed_runs:
        seed = recorded_rows(seed_runs[n][0])
    chosen, total = [], 0
    for path, _, g in sources(run, n, generation, seed_runs):
        if not path.exists():
            continue
        own = path.parent.parent == run
        chosen.append((path, g))
        total += (counts if own else seed).get(g, 0)
        if total >= want:
            break
    return chosen[::-1]


def selfplay_flags(args, n, with_starts):
    """Self-play settings for size N other than the network, output, game count, seed, threads and file paths."""
    return [*T.search_flags(SizeArgs(args, n)), "--full-visits", args.full_visits, "--cheap-visits", args.cheap_visits,
            *(["--forced-playouts", args.forced_playouts] if args.forced_playouts > 0 else []),
            *(["--start-fraction", args.branch_fraction[n]] if with_starts else []),
            "--start-first", 1,
            "--branch-deep-visits", args.branch_deep_visits, "--branch-deep-moves", args.branch_deep_moves,
            "--branch-mid-visits", args.branch_mid_visits, "--branch-mid-moves", args.branch_mid_moves,
            "--branch-tail-moves", args.branch_tail_moves,
            "--high-opening-fraction", args.high_opening_fraction,
            *(["--empty-fraction", args.empty_fraction[n], "--temperature-moves", args.temperature_moves[n],
               "--opening-temperature", args.opening_temperature[n]] if args.empty_fraction[n] > 0 else [])]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def previous_net(state, n, args):
    """The network the newest plays against in size N's games (--vs-previous), or None."""
    if n not in args.vs_previous:
        return None
    previous = state.get("previous", {}).get(str(n))
    if not previous:  # A run from before --vs-previous: the best before the current one, from the history.
        history = [h[str(n)] for h in state.get("best_history", []) if str(n) in h]
        previous = next((h for h in reversed(history) if h != state["best"][str(n)]), None)
    return previous if previous and previous != state["best"][str(n)] else None


def check_games_plan(state, n, generation, args):
    """(games, network) of this generation's check for size N: at every check_every-th generation, the first
    --check-games local games are the newest network against the one from check_every generations earlier, as
    training data like any other (the user's design, 2026-12-09). (0, None) when there is none."""
    games = args.check_games.get(n, 0)
    history = [h.get(str(n)) for h in state.get("best_history", [])]
    if (games <= 0 or n not in args.vs_previous or generation < args.check_every
            or generation % args.check_every or len(history) <= generation - args.check_every):
        return 0, None
    return games, history[generation - args.check_every]


def vs_previous_result(stats):
    """The newest network's result against the previous one in a generation's games (selfplay's a_* stats, local
    and remote summed): margin per game from the newest's side, its standard error, the games."""
    games = stats.get("a_games", 0)
    if games < 2:
        return None
    mean = stats["a_margin_sum"] / games
    variance = max(0.0, stats["a_margin_sq_sum"] / games - mean * mean) * games / (games - 1)
    return {"games": games, "margin": mean, "se": math.sqrt(variance / games), "black_games": stats.get("a_black_games")}


def serve_file(work, path, name=None):
    """Copies PATH into WORK/files (once, or again when its content changed: a rewound run reuses names like
    net19_00001.bin) for the work server; returns its {"name", "sha256"}."""
    files = work / "files"
    files.mkdir(parents=True, exist_ok=True)
    name = name or Path(path).name
    if not (files / name).exists() or sha256(files / name) != sha256(Path(path)):
        shutil.copyfile(path, files / (name + ".tmp"))
        os.replace(files / (name + ".tmp"), files / name)
    return {"name": name, "sha256": sha256(files / name)}


def publish_job(work, n, generation, weights, starts, use_starts, args, weights_b=None):
    """Posts this generation's self-play task for size N (WORK/tasks/selfplay<N>.json) for python/tools/work_server.py.
    With weights_b, the games are between the two networks (selfplay --weights-b)."""
    (work / "tasks").mkdir(parents=True, exist_ok=True)
    files = {"weights": serve_file(work, weights)}
    if weights_b:
        files["weights_b"] = serve_file(work, weights_b)
    use_starts = use_starts and starts.exists()
    if use_starts:
        files["starts"] = serve_file(work, starts, f"branch_positions{n}_g{generation:05d}.txt")
    # The target lets the server give workers another size once this one has a generation's games waiting; 19x19
    # first when both are short.
    task = {"kind": "selfplay", "size": n, "generation": generation, "files": files,
            "target": args.games_per_size[n], "priority": 1 if n == 19 else 0, "games_per_job": 400,
            "args": ["--weights", "{file:weights}", *(["--weights-b", "{file:weights_b}"] if weights_b else []),
                     *(["--start-positions", "{file:starts}"] if use_starts else []),
                     *[str(a) for a in selfplay_flags(args, n, use_starts)]]}
    tmp = work / "tasks" / f"selfplay{n}.json.tmp"
    tmp.write_text(json.dumps(task))
    os.replace(tmp, work / "tasks" / f"selfplay{n}.json")
    # Remove served files no task names any more, once workers have had hours to finish jobs that use them.
    named = set()
    for path in (work / "tasks").glob("*.json"):
        try:
            named |= {spec["name"] for spec in json.loads(path.read_text()).get("files", {}).values()}
        except (OSError, ValueError, AttributeError, KeyError):
            pass
    for old in (work / "files").iterdir():
        if old.name not in named and time.time() - old.stat().st_mtime > 6 * 3600:
            old.unlink()


def ready_remote(work, n, generation):
    """The finished remote jobs of size N, oldest first, as (folder, job, stats); drops those whose network is more
    than REMOTE_MAX_AGE generations old."""
    ready = work / "ready" / f"selfplay{n}"
    jobs = []
    for job_dir in sorted(ready.iterdir()) if ready.exists() else []:  # Job ids start with their issue time.
        try:
            job = json.loads((job_dir / "job.json").read_text())
            stats = json.loads((job_dir / "stats.json").read_text())
        except (OSError, ValueError):
            continue
        if job["generation"] < generation - REMOTE_MAX_AGE or job["generation"] > generation:
            # A job from a later generation than this one belongs to a run that was rewound (or another run).
            shutil.rmtree(job_dir)
            print(f"{n}x{n}: dropped remote job {job['id']} (generation {job['generation']})", flush=True)
            continue
        jobs.append((job_dir, job, stats))
    return jobs


def plan_remote(work, n, generation, target):
    """How many games the finished remote jobs give toward this generation's TARGET: whole jobs, oldest first, until
    the target is reached (the last job may go over it, rather than this machine playing games the waiting jobs
    could replace). The rest wait for the next generation (the user's design, 2026-12-08: a fixed number of games
    per generation; this machine plays the shortfall)."""
    covered = 0
    for _, _, stats in ready_remote(work, n, generation):
        if covered >= target:
            break
        covered += stats["games"]
    return covered


def import_remote(work, n, generation, out, stats, cap):
    """Moves finished remote jobs of size N, oldest first, into OUT (this generation's games) until their games reach
    CAP (plan_remote's count), and adds their stats to STATS. Later jobs stay for the next generation."""
    record = {"jobs": 0, "games": 0, "workers": {}, "waiting_jobs": 0}
    for job_dir, job, remote_stats in ready_remote(work, n, generation):
        if record["games"] >= cap:
            record["waiting_jobs"] += 1  # Oldest first, as plan_remote counted them: the rest waits.
            continue
        for f in job_dir.glob("*.gosp"):
            os.replace(f, out / f"remote-{job['id']}-{f.name}")
        stale = job["generation"] != generation  # Its a_* stats measure an older pair of networks: games only.
        for key, value in remote_stats.items():
            if isinstance(value, (int, float)) and key != "seconds" and not (stale and key.startswith("a_")):
                stats[key] = stats.get(key, 0) + value
        if stale and remote_stats.get("a_games"):
            record["stale_measured_games"] = record.get("stale_measured_games", 0) + remote_stats["a_games"]
        record["jobs"] += 1
        record["games"] += remote_stats["games"]
        record["workers"][job["worker"]] = record["workers"].get(job["worker"], 0) + remote_stats["games"]
        shutil.rmtree(job_dir)
    return record


def swing_pool(run, n, generation, seed_runs, args):
    """The life-and-death start positions of the newest swing_generations generations of size n (this run's, then
    the seed ladder's), each once, family-capped. Finds and saves this run's newest generation's swings."""
    pool_span = args.swing_generations
    span = 2 * pool_span if args.swing_family_cap > 0 else pool_span
    found_lines, pool, family_starts = 0, [], {}
    listed = []
    for k, (source, swings, g) in enumerate(sources(run, n, generation + 1, seed_runs)):
        if k >= span:
            break
        listed.append((k, source, swings, g))
    for k, source, swings, g in reversed(listed):  # Oldest first.
        swings.mkdir(exist_ok=True)
        found, traced = swings / f"gen_{g:05d}.txt", swings / f"gen_{g:05d}.starts.txt"
        in_pool = k < pool_span
        if not found.exists() and source.exists() and in_pool and swings.parent == run:
            found.write_text("".join(line + "\n" for line in T.swing_positions(
                source, g, args.swing_points[n], args.swing_chain[n])))
        if not found.exists():
            continue
        lines = found.read_text().split("\n")[:-1]
        if in_pool:
            pool += lines
        if args.swing_family_cap > 0:
            if not traced.exists() and source.exists() and swings.parent == run:
                traced.write_text("".join(t + "\n" for t in T.swing_starts(source, g, lines)))
            if traced.exists():
                for line, start in zip(lines, traced.read_text().split("\n")[:-1]):
                    family_starts.setdefault(line, start)
    found_lines = len(pool)
    pool = list(dict.fromkeys(pool))
    largest = dropped = None
    if args.swing_family_cap > 0:
        capped, largest = T.cap_families(pool, family_starts, args.swing_family_cap)
        dropped, pool = len(pool) - len(capped), capped
    return pool, {"pool": len(pool), "found": found_lines, "largest_family": largest, "family_capped": dropped}


def size_check(run, n, state, args):
    """As train.progress_check, per size: checks{n}.jsonl chains the best networks every check_every generations.
    A size with --check-games is checked in its self-play instead (check_games_plan)."""
    if args.check_every <= 0 or args.check_games.get(n, 0) > 0:
        return
    path = run / f"checks{n}.jsonl"
    generation, net = max(0, state["generation"] - 1), Path(state["best"][str(n)]).name
    lines = path.read_text().splitlines() if path.exists() else []
    if not lines:
        record = {"generation": generation, "net": net, "match": None}
    else:
        last = json.loads(lines[-1])
        if generation - last["generation"] < args.check_every:
            return
        pairs = args.check_pairs[n]
        print(f"check {n}x{n}: generation {generation} ({net}) vs generation {last['generation']} ({last['net']}), "
              f"{2 * pairs} games", flush=True)
        match = T.play_match(run, run / "nets" / net, run / "nets" / last["net"], SizeArgs(args, n),
                             args.seed * 100_000_000 + generation, pairs, progress=100)
        record = {"generation": generation, "net": net, "from_generation": last["generation"],
                  "from_net": last["net"], "visits": args.match_visits, "match": match}
        print(f"check {n}x{n} done: generation {generation} vs {last['generation']}: {match['mean_margin_a']:+.2f} +/- "
              f"{match['standard_error']:.2f} points, {match['wins_a']}-{match['wins_b']}-{match['draws']}, "
              f"{match['seconds'] / 60:.1f} min", flush=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--init", type=Path, help="checkpoint to start from (first run only): 'variant', 'ema', 'model'")
    parser.add_argument("--seed-run", action="append", default=[], help="SIZE:RUN:LAST, data to fill the buffers from")
    parser.add_argument("--sizes", default="13,9")
    parser.add_argument("--games", default="500,1000", help="self-play games per generation, per size")
    parser.add_argument("--shares", default="0.5,0.5", help="share of the training batches, per size")
    parser.add_argument("--exploration", default="3.5,2.5", help="per size, as the single-size ladders")
    parser.add_argument("--branch-fraction", default="0.1,0.2", help="per size, as the single-size ladders")
    parser.add_argument("--swing-points", default="20,10", help="per size")
    parser.add_argument("--swing-chain", default="10,5", help="per size")
    parser.add_argument("--window-max", default="2000000", help="most rows in the replay buffer, per size")
    parser.add_argument("--window-min", default="0", help="fewest rows in the training window, per size (when there are "
                        "enough); equal to --window-max for a fixed window")
    parser.add_argument("--min-rows", type=int, default=100_000)
    parser.add_argument("--max-gens", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--full-visits", type=int, default=400)
    parser.add_argument("--cheap-visits", type=int, default=80)
    parser.add_argument("--match-pairs", type=int, default=100)
    parser.add_argument("--match-visits", type=int, default=100)
    parser.add_argument("--check-every", type=int, default=10)
    parser.add_argument("--check-games", default="0", help="per size: with --vs-previous, every check_every-th "
                        "generation's first this-many local games are the newest network against the one check_every "
                        "generations earlier (training data too); replaces the match-tool check for that size")
    parser.add_argument("--check-pairs", default="800", help="per size")
    parser.add_argument("--vs-previous", default="", help="sizes whose games are played between the newest network "
                        "and the previous one (selfplay --weights-b): they measure each generation's progress "
                        "(the user's design, 2026-12-08); with --gate-sizes none every candidate is kept")
    parser.add_argument("--remote-vs-previous", type=int, default=0, help="1: workers' jobs are newest-vs-previous "
                        "too (needs workers built with selfplay --weights-b); 0: they play the newest against itself")
    parser.add_argument("--gate-sizes", default="", help="the sizes whose gate matches decide (default all); the "
                        "others follow the decision without a gate match (19x19 while it starts: its matches are dear)")
    parser.add_argument("--add-sizes", type=int, default=0,
                        help="1: --sizes may add sizes to an existing run (each starts with no data, its best network "
                             "the current one exported for it, and a new check chain)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--policy-temperature", type=float, default=1.4)
    parser.add_argument("--uniform-prior", type=float, default=0.02)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--forced-playouts", type=float, default=2.0)
    parser.add_argument("--surprise-weight", type=float, default=0.5)
    parser.add_argument("--branch-share", type=float, default=0.02)
    parser.add_argument("--branch-deep-visits", type=int, default=4000)
    parser.add_argument("--branch-deep-moves", type=int, default=8)
    parser.add_argument("--branch-mid-visits", type=int, default=1600)
    parser.add_argument("--branch-mid-moves", type=int, default=8)
    parser.add_argument("--branch-tail-moves", type=int, default=16)
    parser.add_argument("--swing-share", type=float, default=0.5)
    parser.add_argument("--swing-family-cap", type=float, default=0.05)
    parser.add_argument("--swing-generations", type=int, default=10)
    parser.add_argument("--high-opening-fraction", type=float, default=0.95)
    parser.add_argument("--remove-sizes", type=int, default=0, help="1: allow --sizes to drop sizes the run had")
    parser.add_argument("--remote-sizes", default="", help="sizes whose self-play other machines share: the ladder "
                        "publishes jobs in RUN/work for python/tools/work_server.py and adds the finished games")
    parser.add_argument("--empty-fraction", default="0", help="per size: games from the empty board (not from a start "
                        "position or the random opening), their first --temperature-moves moves sampled from the visits")
    parser.add_argument("--temperature-moves", default="0", help="per size")
    parser.add_argument("--opening-temperature", default="1", help="per size")
    parser.add_argument("--bf16", type=int, default=1, help="bfloat16 autocast in training (1 = on)")
    parser.add_argument("--reset-from", type=Path,
                        help="once per checkpoint: go back to its weights (and optimizer), with its 'best' networks (from "
                             "replay_mixed.py) or else net{N}_00000 as the best; the run's games, counters and windows "
                             "are kept")
    parser.add_argument("--engine-dir", type=Path, default=ROOT / "build")
    args = parser.parse_args()
    sizes = [int(v) for v in args.sizes.split(",")]
    games = per_size(args.games, int, sizes)
    shares = per_size(args.shares, float, sizes)
    args.exploration = per_size(args.exploration, float, sizes)
    branch_fraction = per_size(args.branch_fraction, float, sizes)
    args.swing_points = per_size(args.swing_points, float, sizes)
    args.swing_chain = per_size(args.swing_chain, int, sizes)
    window_max = per_size(args.window_max, int, sizes)
    window_min = per_size(args.window_min, int, sizes)
    args.check_pairs = per_size(args.check_pairs, int, sizes)
    args.check_games = per_size(args.check_games, int, sizes)
    args.remote_sizes = [int(x) for x in args.remote_sizes.split(",") if x]
    args.games_per_size = games
    args.branch_fraction = branch_fraction
    args.empty_fraction = per_size(args.empty_fraction, float, sizes)
    args.temperature_moves = per_size(args.temperature_moves, int, sizes)
    args.opening_temperature = per_size(args.opening_temperature, float, sizes)
    gate_sizes = ([] if args.gate_sizes == "none" else [int(v) for v in args.gate_sizes.split(",")]
                  if args.gate_sizes else sizes)
    args.vs_previous = [int(x) for x in args.vs_previous.split(",") if x]
    if not set(args.vs_previous) <= set(sizes):
        sys.exit("--vs-previous must be some of --sizes")
    if not set(args.remote_sizes) <= set(sizes):
        sys.exit("--remote-sizes must be some of --sizes")
    if not set(gate_sizes) <= set(sizes) or (not gate_sizes and not args.vs_previous):
        sys.exit("--gate-sizes must be some of --sizes ('none' needs --vs-previous)")
    seed_runs = {}
    for spec in args.seed_run:
        n, path, last = spec.split(":")
        seed_runs[int(n)] = (Path(path), int(last))
    T.LR = args.lr
    if args.bf16:
        T.AMP_DTYPE = torch.bfloat16

    run = args.run
    (run / "nets").mkdir(parents=True, exist_ok=True)
    for n in sizes:
        (run / f"data{n}").mkdir(exist_ok=True)
    device = "cuda"
    torch.manual_seed(args.seed)

    latest = run / "latest.pt"
    if latest.exists():
        ckpt = torch.load(latest, map_location=device, weights_only=False)
        variant, weights = ckpt["state"]["variant"], None
    else:
        if args.init is None:
            sys.exit("a new run needs --init")
        ckpt = None
        init = torch.load(args.init, map_location="cpu", weights_only=False)
        variant = init["variant"] if "variant" in init else init["state"]["variant"]
        weights = init.get("ema") or init["model"]
    model = T.build_model(variant).to(device)
    ema = copy.deepcopy(model)
    optimizer = torch.optim.SGD(T.param_groups(model), lr=args.lr, momentum=T.MOMENTUM, nesterov=True)
    grad_norms = deque(maxlen=1000)
    if ckpt:
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        state = ckpt["state"]
        grad_norms.extend(ckpt.get("grad_norms", []))
        if state["sizes"] != sizes:
            added = [n for n in sizes if n not in state["sizes"]]
            removed = [n for n in state["sizes"] if n not in sizes]
            if (added and not args.add_sizes) or (removed and not args.remove_sizes):
                sys.exit(f"this run uses sizes {state['sizes']} (--add-sizes 1 adds sizes, --remove-sizes 1 drops them)")
            # A dropped size keeps its data, networks and checks on disk; it just stops being played and trained.
            for n in added:
                # The current weights, exported for the new size (no win head until it has held-out games).
                name = f"net{n}_{state['candidate']:05d}.bin"
                net = T.build_model(variant).to(device)
                net.load_state_dict(ckpt["ema"])
                T.export_net(net, run / "nets" / name, None, n)
                state["best"][str(n)] = str(run / "nets" / name)
                state["rows_total"][str(n)] = 0
                with open(run / f"checks{n}.jsonl", "a") as f:
                    f.write(json.dumps({"generation": state["generation"] - 1, "net": name, "match": None,
                                        "added": True}) + "\n")
                (run / f"data{n}").mkdir(exist_ok=True)
            state["sizes"] = sizes
            state.setdefault("size_changes", []).append({"generation": state["generation"], "sizes": sizes})
            # The CSV's columns follow the sizes: start a new file, keeping the old one.
            ladder_csv = run / "ladder.csv"
            if ladder_csv.exists():
                ladder_csv.rename(run / f"ladder_until_{state['generation']:05d}.csv")
            T.save_state(run, model, ema, optimizer, state, grad_norms)
            print(f"sizes {sizes} (added {added}, removed {removed}): best {state['best']}", flush=True)
        print(f"resuming at generation {state['generation']}, candidate {state['candidate']}", flush=True)
        if args.reset_from and str(args.reset_from) not in [r["from"] for r in state.get("resets", [])]:
            init = torch.load(args.reset_from, map_location="cpu", weights_only=False)
            if (init["variant"] if "variant" in init else init["state"]["variant"]) != variant:
                sys.exit(f"{args.reset_from} is not a {variant}")
            weights = init.get("ema") or init["model"]
            model.load_state_dict(weights)
            ema.load_state_dict(weights)
            if "optimizer" in init:
                optimizer.load_state_dict(init["optimizer"])
            grad_norms.clear()
            grad_norms.extend(init.get("grad_norms", []))
            for n in sizes:
                if "best" in init:  # A replay's best networks (python/tools/replay_mixed.py), copied into this run.
                    name = f"net{n}_reset{len(state.get('resets', [])) + 1}_{Path(init['best'][str(n)]).stem}.bin"
                    shutil.copyfile(init["best"][str(n)], run / "nets" / name)
                else:
                    name = f"net{n}_00000.bin"
                state["best"][str(n)] = str(run / "nets" / name)
                # The progress checks start a new chain from the new best.
                with open(run / f"checks{n}.jsonl", "a") as f:
                    f.write(json.dumps({"generation": state["generation"] - 1, "net": name,
                                        "match": None, "reset_from": str(args.reset_from)}) + "\n")
            state["best_history"].append(dict(state["best"]))
            state.setdefault("resets", []).append({"from": str(args.reset_from), "generation": state["generation"],
                                                   "lr": args.lr})
            T.save_state(run, model, ema, optimizer, state, grad_norms)
            print(f"reset to the weights of {args.reset_from} before generation {state['generation']}; "
                  f"best: {state['best']}", flush=True)
    else:
        model.load_state_dict(weights)
        ema.load_state_dict(weights)
        if "optimizer" in init:
            optimizer.load_state_dict(init["optimizer"])
        grad_norms.extend(init.get("grad_norms", []))
        rows_total = {}
        for n in sizes:  # Each size's window continues from its seed ladder's size.
            rows_total[str(n)] = 0
            if n in seed_runs:
                seed_state = torch.load(seed_runs[n][0] / "latest.pt", map_location="cpu", weights_only=False)["state"]
                rows_total[str(n)] = int(seed_state["rows_total"])
        # samples_trained far past the warm-up, so training runs at --lr from the start.
        state = {"sizes": sizes, "variant": variant, "generation": 0, "candidate": 0, "net_version": 0,
                 "best": {}, "best_history": [], "rows_total": rows_total, "bucket": 0, "steps": 0,
                 "samples_trained": 10 ** 9, "rating_points": 0.0, "init": str(args.init),
                 "seed_runs": {str(n): [str(p), g] for n, (p, g) in seed_runs.items()}}
    for group in optimizer.param_groups:
        group["lr"] = args.lr

    # Anything newer than the saved state came from an interrupted generation. Its finished folders (with their
    # stats.json) are kept for the generation loop to reuse; unfinished ones go, and so do later generations.
    for n in sizes:
        for path in (run / f"data{n}").iterdir():
            name = path.name.removesuffix(".tmp")
            g = int(name.split("_")[1])
            if path.name.endswith(".tmp") or g > state["generation"] or (
                    g == state["generation"] and not (path / "stats.json").exists()):
                shutil.rmtree(path)

    rng = np.random.default_rng(args.seed + 1000 * state["generation"])
    replays = {n: T.Replay(n, window_max[n], np.uint8) for n in sizes}
    holdouts = {n: T.Replay(n, T.HOLDOUT_CAPACITY) for n in sizes}
    recent_held = {n: deque(maxlen=T.SCALE_GENERATIONS) for n in sizes}
    windows = {}

    def weigh(path, rows):
        return T.surprise_weights(T.cached_surprise(run / "surprise_cache", path, ema, rows, device), args.surprise_weight)

    begin = time.time()
    for n in sizes:
        windows[n] = min(max(T.window_size(state["rows_total"][str(n)], args.min_rows), window_min[n]), window_max[n])
        plan, count = plan_load(run, n, state["generation"], seed_runs, windows[n]), 0
        for k, (path, g) in enumerate(plan):  # Oldest first, straight into the buffers.
            train_rows, held_rows = T.load_generation(path, g, rng)
            replays[n].add(train_rows, T.next_visits(path, train_rows),
                           weigh(path, train_rows) if args.surprise_weight > 0 else None)
            holdouts[n].add(held_rows)
            if k >= len(plan) - T.SCALE_GENERATIONS:
                recent_held[n].append(load_held(path, g))
            count += len(train_rows)
            del train_rows, held_rows
        print(f"{n}x{n}: window {windows[n]:,} rows, loaded {count:,} from {len(plan)} generations "
              f"({time.time() - begin:.0f} s)", flush=True)
    torch.cuda.empty_cache()

    if not state["best"]:  # A new run: the starting network is the first best, per size.
        ema.eval()
        for n in sizes:
            best = run / "nets" / f"net{n}_00000.bin"
            T.export_net(ema, best, T.export_scale(ema, list(recent_held[n]), KOMI[n], device), n)
            state["best"][str(n)] = str(best)
        state["best_history"].append({str(n): state["best"][str(n)] for n in sizes})
        T.save_state(run, model, ema, optimizer, state, grad_norms)

    stop = {"flag": False}

    def request_stop(*_):
        stop["flag"] = True
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    ladder = run / "ladder.csv"
    fields = ["generation", "net_version", "candidate"]
    for n in sizes:
        fields += [f"games{n}", f"rows{n}", f"moves{n}", f"policy_kl{n}", f"ownership_ce{n}", f"gate{n}", f"gate_se{n}"]
    fields += ["gate", "gate_se", "promoted", "rating_points", "minutes"]
    if not ladder.exists():
        with open(ladder, "w", newline="") as f:
            csv.writer(f).writerow(fields)

    work = run / "work"
    done = 0
    while not stop["flag"] and not (run / "STOP").exists():
        if args.max_gens and done >= args.max_gens:
            break
        for n in sizes:
            size_check(run, n, state, args)
        started = time.time()
        generation = state["generation"]
        for n in args.remote_sizes:
            publish_job(work, n, generation, state["best"][str(n)], run / f"branch_positions{n}.txt",
                        branch_fraction[n] > 0, args, previous_net(state, n, args) if args.remote_vs_previous else None)
        record = {"generation": generation, "lr": args.lr, "sizes": {}}
        new_rows = 0
        for i, n in enumerate(sizes):
            final = run / f"data{n}" / f"gen_{generation:05d}"
            tmp = final.with_name(final.name + ".tmp")
            stats_path = run / f"selfplay_stats{n}.json"
            starts = run / f"branch_positions{n}.txt"
            if final.exists():
                # This generation stopped after this size's games were in place (e.g. the process was killed while
                # training): use them as they are. Their stats sit beside them (stats.json, with any remote games).
                stats = json.loads((final / "stats.json").read_text())
                remote = stats.pop("remote", None)
                print(f"{n}x{n}: reusing the games already in {final}", flush=True)
            else:
                # A size other machines share has a fixed number of games per generation (the user's design,
                # 2026-12-08): finished remote games first, oldest first; this machine plays the shortfall, in chunks
                # of LOCAL_CHUNK games, looking again for remote games after each chunk.
                local, chunk_index, stats = 0, 0, None
                check_left, check_net = check_games_plan(state, n, generation, args)
                check_stats = {}
                tmp.mkdir(parents=True, exist_ok=True)
                while True:
                    covered = plan_remote(work, n, generation, games[n] - local) if n in args.remote_sizes else 0
                    shortfall = games[n] - local - covered
                    if n in args.remote_sizes:
                        print(f"{n}x{n}: {covered} remote games ready, {local} played here, "
                              f"{max(0, shortfall)} to go", flush=True)
                    if shortfall <= 0 and check_left <= 0:
                        break
                    count = min(shortfall, LOCAL_CHUNK.get(n, shortfall)) if n in args.remote_sizes else shortfall
                    checking = check_left > 0
                    if checking:  # The check's games come first, played here even if remote games cover the rest.
                        count = min(check_left, LOCAL_CHUNK.get(n, check_left))
                    part = tmp / f"local{chunk_index:02d}"
                    b = check_net if checking else previous_net(state, n, args)
                    T.run_logged([args.engine_dir / "selfplay", "--weights", state["best"][str(n)],
                                  *(["--weights-b", b] if b else []), "--out", part,
                                  "--size", n, "--games", count, "--workers", args.workers, "--batch", args.batch,
                                  "--seed", args.seed * 100000 + 10000 * i + generation + 1000 * chunk_index,
                                  "--game-id-offset", local, "--stats", stats_path,
                                  *(["--start-positions", starts] if branch_fraction[n] > 0 and starts.exists()
                                    else []),
                                  *selfplay_flags(args, n, branch_fraction[n] > 0 and starts.exists())],
                                 run / "selfplay.log")
                    for f in part.glob("*.gosp"):
                        os.replace(f, tmp / f"{part.name}-{f.name}")
                    part.rmdir()
                    part_stats = json.loads(stats_path.read_text())
                    if checking:  # Its results measure the check, not newest against previous.
                        for key in [k for k in part_stats if k.startswith("a_")]:
                            check_stats[key] = check_stats.get(key, 0) + part_stats.pop(key)
                        check_left -= count
                    if stats is None:
                        stats = part_stats
                    else:
                        for key, value in part_stats.items():
                            if isinstance(value, (int, float)):
                                stats[key] = stats.get(key, 0) + value
                    local += count
                    chunk_index += 1
                if stats is None:
                    stats = {"games": 0, "seconds": 0.0}
                remote = import_remote(work, n, generation, tmp, stats, covered) if n in args.remote_sizes else None
                if remote is not None:
                    remote["local_games"] = local
                if check_stats:
                    stats["check"] = dict(vs_previous_result(check_stats) or {}, against=Path(check_net).name,
                                          from_generation=generation - args.check_every)
                (tmp / "stats.json").write_text(json.dumps(dict(stats, remote=remote)))
                os.replace(tmp, final)
            vs = vs_previous_result(stats) if n in args.vs_previous else None
            check = stats.get("check")
            if check:  # The check's chain, as checks{n}.jsonl has for the match-tool checks.
                with open(run / f"checks{n}.jsonl", "a") as f:
                    f.write(json.dumps({"generation": generation, "from_generation": check["from_generation"],
                                        "net": Path(state["best"][str(n)]).name, "from_net": check["against"],
                                        "selfplay": check}) + "\n")
            train_rows, held_rows = T.load_generation(final, generation, rng)
            newest = T.evaluate(ema, train_rows, device)
            kl = T.policy_surprise(ema, train_rows, device)
            T.save_surprise(run / "surprise_cache", final, train_rows, kl)
            weights = T.surprise_weights(kl, args.surprise_weight) if args.surprise_weight > 0 else None
            swing_record = None
            if branch_fraction[n] > 0:
                extra = []
                if args.swing_share > 0:
                    pool, swing_record = swing_pool(run, n, generation, seed_runs, args)
                    surprising = max(1, int(args.branch_share * len(train_rows)))
                    target = round(args.swing_share / (1 - args.swing_share) * surprising) if pool else 0
                    extra = [pool[j % len(pool)] for j in range(target)]
                    swing_record["lines"] = len(extra)
                T.write_start_positions(starts, train_rows, kl, args.branch_share, extra)
            replays[n].add(train_rows, T.next_visits(final, train_rows), weights)
            holdouts[n].add(held_rows)
            recent_held[n].append(held_rows)
            state["rows_total"][str(n)] += len(train_rows)
            windows[n] = min(max(T.window_size(state["rows_total"][str(n)], args.min_rows), window_min[n]), window_max[n])
            new_rows += len(train_rows)
            record["sizes"][str(n)] = {"selfplay": stats, "remote": remote, "vs_previous": vs, "check": check,
                                       "new_rows": len(train_rows), "newest": newest,
                                       "swings": swing_record, "window": windows[n],
                                       "selfplay_minutes": None}
        torch.cuda.empty_cache()

        state["bucket"] += T.TRAIN_SAMPLES_PER_ROW * new_rows
        steps = state["bucket"] // T.BATCH
        state["bucket"] -= steps * T.BATCH
        mixed = Mixed(replays, windows, shares, rng)
        record["train"] = T.train_steps(model, ema, optimizer, mixed, None, steps, state, grad_norms, rng, device)
        record["train"]["steps"] = steps
        T.reestimate_batch_norm(ema, mixed, None, rng, device)
        torch.cuda.empty_cache()  # The engines need the GPU memory that training cached.

        state["candidate"] += 1
        candidates, gates = {}, {}
        for n in sizes:
            held = T.holdout_rows(holdouts[n], rng)
            record["sizes"][str(n)]["holdout"] = T.evaluate(ema, held, device)
            scale = T.export_scale(ema, list(recent_held[n]), KOMI[n], device)
            record["sizes"][str(n)]["win_scale"] = scale
            candidates[n] = run / "nets" / f"net{n}_{state['candidate']:05d}.bin"
            T.export_net(ema, candidates[n], scale, n)
        torch.cuda.empty_cache()
        for n in sizes:
            gates[n] = T.play_match(run, candidates[n], state["best"][str(n)], SizeArgs(args, n),
                                    args.seed * 7 + 1000 * n + generation) if n in gate_sizes else None
            record["sizes"][str(n)]["gate"] = gates[n]
        if gate_sizes:
            margin = float(np.mean([gates[n]["mean_margin_a"] for n in gate_sizes]))
            se = float(np.sqrt(sum(gates[n]["standard_error"] ** 2 for n in gate_sizes)) / len(gate_sizes))
            accepted = margin >= -2 * se
        else:
            # No gates: every candidate is kept; this generation's games measured the previous candidate against
            # the network before it (the user's design, 2026-12-08). A bad stretch shows there, and the
            # per-generation checkpoints (checkpoints/) allow going back.
            measured = [record["sizes"][str(n)]["vs_previous"] for n in args.vs_previous
                        if record["sizes"][str(n)].get("vs_previous")]
            margin = float(np.mean([m["margin"] for m in measured])) if measured else 0.0
            se = float(np.sqrt(sum(m["se"] ** 2 for m in measured)) / len(measured)) if measured else 0.0
            accepted = True
        record["gate"] = {"mean_margin": margin, "standard_error": se, "accepted": accepted, "sizes": gate_sizes}
        if accepted:
            state["net_version"] += 1
            for n in sizes:
                state.setdefault("previous", {})[str(n)] = state["best"][str(n)]
                state["best"][str(n)] = str(candidates[n])
            state["best_history"].append({str(n): str(candidates[n]) for n in sizes})
            state["rating_points"] += margin
        state["generation"] += 1
        done += 1
        T.save_state(run, model, ema, optimizer, state, grad_norms)
        if not gate_sizes:  # Every generation kept: keep each one's training state too, to go back to.
            (run / "checkpoints").mkdir(exist_ok=True)
            shutil.copyfile(run / "latest.pt", run / "checkpoints" / f"gen_{generation:05d}.pt")

        minutes = (time.time() - started) / 60
        record["minutes"] = minutes
        with open(run / "metrics.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
        fmt = lambda v, d=3: "" if v is None else f"{v:.{d}f}"  # noqa: E731
        row = [generation, state["net_version"], state["candidate"]]
        for n in sizes:
            s = record["sizes"][str(n)]
            g = max(s["selfplay"]["games"], 1)
            gate = gates[n] or {}
            row += [s["selfplay"]["games"], s["new_rows"], fmt(s["selfplay"]["moves"] / g, 1),
                    fmt(s["newest"]["policy_kl"]), fmt(s["newest"]["ownership_ce"], 4),
                    fmt(gate.get("mean_margin_a"), 2), fmt(gate.get("standard_error"), 2)]
        row += [fmt(margin, 2), fmt(se, 2), int(accepted), fmt(state["rating_points"], 1), fmt(minutes, 2)]
        with open(ladder, "a", newline="") as f:
            csv.writer(f).writerow(row)
        parts = [f"{n}x{n} gate {fmt(gates[n]['mean_margin_a'], 2)} +/- {fmt(gates[n]['standard_error'], 2)}"
                 for n in gate_sizes]
        parts += [f"{n}x{n} {record['sizes'][str(n)]['selfplay']['games']} games (no gate)"
                  for n in sizes if n not in gate_sizes and n not in args.vs_previous]
        for n in args.vs_previous:
            c = record["sizes"][str(n)].get("check")
            if c and c.get("games"):
                parts.append(f"{n}x{n} check vs generation {c['from_generation']}: {c['margin']:+.2f} +/- {c['se']:.2f} "
                             f"({c['games']} games)")
            v = record["sizes"][str(n)].get("vs_previous")
            parts.append(f"{n}x{n} {record['sizes'][str(n)]['selfplay']['games']} games, newest vs previous "
                         + (f"{v['margin']:+.2f} +/- {v['se']:.2f} ({v['games']} games)" if v else "(no previous)"))
        print(f"gen {generation} net {state['net_version']}: " + ", ".join(parts)
              + f"; mean {margin:+.2f} +/- {se:.2f} {'accepted' if accepted else 'REJECTED'}, {minutes:.1f} min",
              flush=True)
    print("stopped cleanly", flush=True)


def load_held(path, generation):
    """A generation's held-out rows, from their own random stream (as train.py), for the margin scale."""
    return T.load_generation(path, generation, np.random.default_rng(generation))[1]


if __name__ == "__main__":
    main()
