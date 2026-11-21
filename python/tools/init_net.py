#!/usr/bin/env python
"""Creates a randomly initialized network: a checkpoint plus exported weights."""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gonet.model import Config, Net, export_weights, save_checkpoint  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="output path without extension")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    model = Net(Config()).eval()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(model, out.with_suffix(".pt"))
    export_weights(model, out.with_suffix(".bin"))
    print(f"wrote {out.with_suffix('.pt')} and {out.with_suffix('.bin')}")


if __name__ == "__main__":
    main()
