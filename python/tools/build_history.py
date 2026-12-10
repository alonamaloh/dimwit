#!/usr/bin/env python
"""Writes a training history of several runs and board sizes to disk, in order, for from-scratch training
(python/tools/scratch_train.py; the user's plan, 2026-12-10).

Each generation is read the way the ladder reads it (train.load_generation: full searches of finished games, at most
64 rows per game, the same 5% of games held out, keyed by the generation number given), with the next position's
search for the reply head. Rows go to OUT/<size>/{train,held}/<field>.bin, one flat file per field, appended in
order, so a trainer can memory-map them. OUT/steps.json lists the generations in order with each size's row range
[start, end) in the training files. --append adds generations to an existing history.

Sources are RUN:SIZE:FIRST:LAST (data in RUN/data<SIZE>/gen_NNNNN), and are interleaved generation by generation in
the order given within a generation step: "--step-group" sources share a step (the combined ladder's 13x13 and
19x19 of the same generation).

  python python/tools/build_history.py --out runs/history \\
      --group runs/mixed:13:0:123,runs/mixed:19:43:123 --group runs/halfwit_try1:19:1:10 --group runs/halfwit:19:0:12
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
import train as T  # noqa: E402


def fields(n):
    area = n * n
    return {"raw": ("<i2", (4, n, n)), "visits": ("<u2", (area + 1,)), "ownership": ("i1", (n, n)),
            "prev_pass": ("u1", ()), "reply": ("<u2", (area + 1,)), "move_number": ("<u2", ())}


def open_history(folder, n, part="train"):
    """Memory-maps one size's rows. Returns (count, {field: array})."""
    folder = Path(folder) / str(n) / part
    count = json.loads((folder / "meta.json").read_text())["rows"]
    return count, {name: np.memmap(folder / f"{name}.bin", dtype=dtype, mode="r", shape=(count, *shape))
                   for name, (dtype, shape) in fields(n).items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--group", action="append", required=True,
                        help="comma-separated RUN:SIZE:FIRST:LAST sources whose generations share steps")
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    out = args.out
    steps_path = out / "steps.json"
    if args.append:
        steps = json.loads(steps_path.read_text())
    else:
        assert not steps_path.exists(), f"{steps_path} exists (use --append)"
        steps = []
    rng = np.random.default_rng(args.seed + len(steps))
    counts = {}
    files = {}

    def writer(n, part):
        key = (n, part)
        if key not in files:
            folder = out / str(n) / part
            folder.mkdir(parents=True, exist_ok=True)
            meta = folder / "meta.json"
            counts[key] = json.loads(meta.read_text())["rows"] if meta.exists() else 0
            files[key] = {name: open(folder / f"{name}.bin", "ab") for name in fields(n)}
        return files[key]

    started = time.time()
    for group in args.group:
        sources = []
        for spec in group.split(","):
            run, n, first, last = spec.split(":")
            sources.append((Path(run), int(n), int(first), int(last)))
        for g in range(min(s[2] for s in sources), max(s[3] for s in sources) + 1):
            step = {"label": [], "rows": {}}
            for run, n, first, last in sources:
                if not first <= g <= last:
                    continue
                path = run / f"data{n}" / f"gen_{g:05d}"
                train_rows, held_rows = T.load_generation(path, g, rng)
                for part, rows in (("train", train_rows), ("held", held_rows)):
                    if len(rows) == 0:
                        continue
                    f = writer(n, part)
                    values = {"raw": rows["raw"], "visits": rows["visits"], "ownership": rows["ownership"],
                              "prev_pass": rows["prev_pass"], "reply": T.next_visits(path, rows),
                              "move_number": rows["move_number"]}
                    for name, (dtype, shape) in fields(n).items():
                        f[name].write(np.ascontiguousarray(values[name], dtype=dtype).reshape(len(rows), *shape)
                                      .tobytes())
                    if part == "train":
                        step["rows"][str(n)] = [counts[(n, part)], counts[(n, part)] + len(rows)]
                    counts[(n, part)] += len(rows)
                step["label"].append(f"{run.name}:{n}:{g}")
                del train_rows, held_rows
            if step["rows"]:
                steps.append(step)
            if len(steps) % 10 == 0:
                print(f"{len(steps)} steps ({step['label']}): " +
                      ", ".join(f"{n}x{n} {p} {c:,}" for (n, p), c in sorted(counts.items())) +
                      f"; {(time.time() - started) / 60:.1f} min", flush=True)
            # Record progress after every step, so a stop loses nothing written.
            for (n, part), fs in files.items():
                for fh in fs.values():
                    fh.flush()
                (out / str(n) / part / "meta.json").write_text(json.dumps({"rows": counts[(n, part)]}))
            steps_path.write_text(json.dumps(steps))
    for fs in files.values():
        for fh in fs.values():
            fh.close()
    print(f"done: {len(steps)} steps; " + ", ".join(f"{n}x{n} {p} {c:,}" for (n, p), c in sorted(counts.items())) +
          f"; {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
