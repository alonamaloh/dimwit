#!/usr/bin/env python
"""Collects a run's training rows into one dataset on disk, for offline training over several passes.

Each generation is read the way the ladder reads it: full searches of finished games, at most 64
rows per game, and the same 5% of games held out. Training and held-out rows go to separate
folders, one flat file per field, so a trainer can memory-map them. The run is only read.

  python python/tools/build_dataset.py --run runs/main --first 150 --last 431 --out runs/dataset_g150_431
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

FIELDS = {  # name: (dtype, shape of one row)
    "raw": ("<i2", (4, 9, 9)),
    "visits": ("<u2", (82,)),
    "ownership": ("i1", (9, 9)),
    "prev_pass": ("u1", ()),
    "reply": ("<u2", (82,)),
    "move_number": ("<u2", ()),
    "generation": ("<i2", ()),
}


def open_dataset(folder):
    """Memory-maps a folder written by this tool. Returns (count, {field: array})."""
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    count = meta["rows"]
    arrays = {name: np.memmap(folder / f"{name}.bin", dtype=dtype, mode="r", shape=(count, *shape))
              for name, (dtype, shape) in FIELDS.items()}
    return count, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "main")
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--last", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    started = time.time()
    counts = {"train": 0, "held": 0}
    files = {}
    for part in counts:
        (args.out / part).mkdir(parents=True, exist_ok=True)
        files[part] = {name: open(args.out / part / f"{name}.bin", "wb") for name in FIELDS}
    for generation in range(args.first, args.last + 1):
        path = args.run / "data" / f"gen_{generation:05d}"
        train_rows, held_rows = T.load_generation(path, generation, rng)
        for part, rows in (("train", train_rows), ("held", held_rows)):
            if len(rows) == 0:
                continue
            values = {"raw": rows["raw"], "visits": rows["visits"], "ownership": rows["ownership"],
                      "prev_pass": rows["prev_pass"], "reply": T.next_visits(path, rows),
                      "move_number": rows["move_number"],
                      "generation": np.full(len(rows), generation, np.int16)}
            for name, (dtype, shape) in FIELDS.items():
                array = np.ascontiguousarray(values[name], dtype=dtype).reshape(len(rows), *shape)
                files[part][name].write(array.tobytes())
            counts[part] += len(rows)
        if generation % 20 == 0:
            print(f"generation {generation}: {counts['train']:,} training and {counts['held']:,} held-out rows, "
                  f"{(time.time() - started) / 60:.1f} min", flush=True)
    for part in counts:
        for f in files[part].values():
            f.close()
        (args.out / part / "meta.json").write_text(json.dumps(
            {"rows": counts[part], "first": args.first, "last": args.last, "run": str(args.run)}, indent=1) + "\n")
    print(f"done: {counts['train']:,} training and {counts['held']:,} held-out rows from generations "
          f"{args.first}-{args.last}, {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
