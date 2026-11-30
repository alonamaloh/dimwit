#!/usr/bin/env python
"""Combines round-robin matches into one strength per network, in Elo and in points per game.

Each match directory DIR/A__B holds chunked_match.py's summary.json. Elo comes from A's win rate
(after komi, draws as half a win) and is the main result when K > 0; points are A's mean margin.
Strengths are fitted by weighted least squares (weights 1 / SE^2), so every difference uses the
indirect matches as well as the direct one. The chi-square tests whether one strength per network
explains all the matches. For networks named SIZE_then and SIZE_now it also reports the effects of
training time and size, and whether they depend on each other.

  python python/tools/round_robin_report.py runs/main/round_robin/matches
"""
import json
import math
import sys
from pathlib import Path

import numpy as np


def fit(matches):
    """[(a, b, margin, se)] -> names, strengths (mean zero), their covariance, chi-square, dof."""
    names = sorted({n for a, b, _, _ in matches for n in (a, b)})
    x = np.zeros((len(matches), len(names)))
    for i, (a, b, _, _) in enumerate(matches):
        x[i, names.index(a)], x[i, names.index(b)] = 1, -1
    y = np.array([m[2] for m in matches])
    w = 1 / np.array([m[3] for m in matches]) ** 2
    if np.linalg.matrix_rank(x) < len(names) - 1:
        raise ValueError("the matches do not connect all the networks")
    covariance = np.linalg.pinv(x.T @ (w[:, None] * x))
    strength = covariance @ (x.T @ (w * y))
    return names, strength, covariance, float((w * (y - x @ strength) ** 2).sum()), len(matches) - len(names) + 1


def elo(rate, error):
    """The Elo difference for a win rate, with its standard error (delta method)."""
    if not 0 < rate < 1:
        raise ValueError(f"a win rate of {rate} has no finite Elo")
    return 400 * math.log10(rate / (1 - rate)), 400 / math.log(10) * error / (rate * (1 - rate))


def report(title, matches, digits):
    names, strength, covariance, chi2, dof = fit(matches)
    print(f"\n== {title}: fitted strengths (mean zero); consistency chi-square {chi2:.1f} on {dof} dof")
    for i in np.argsort(-strength):
        print(f"  {names[i]:12} {strength[i]:+.{digits}f}")

    def contrast(label, weights):
        if not all(n in names for n in weights):
            return
        v = np.array([weights.get(n, 0.0) for n in names])
        print(f"  {label:46} {v @ strength:+.{digits}f} +/- {np.sqrt(v @ covariance @ v):.{digits}f}")

    print("  combined estimates (all matches):")
    contrast("progress, c128 (now - then)", {"c128_now": 1, "c128_then": -1})
    contrast("progress, c192 (now - then)", {"c192_now": 1, "c192_then": -1})
    contrast("progress, average of both sizes", {"c128_now": .5, "c192_now": .5, "c128_then": -.5, "c192_then": -.5})
    contrast("size, then (c192 - c128)", {"c192_then": 1, "c128_then": -1})
    contrast("size, now (c192 - c128)", {"c192_now": 1, "c128_now": -1})
    contrast("size, average of then and now", {"c192_now": .5, "c192_then": .5, "c128_now": -.5, "c128_then": -.5})
    contrast("change in c192's lead (now - then)", {"c192_now": 1, "c128_now": -1, "c192_then": -1, "c128_then": 1})


def main():
    root = Path(sys.argv[1])
    points, ratings = [], []
    print(f"{'match':26} {'games':>5} {'W-L-D':>12} {'win rate':>15} {'Elo':>12} {'points':>15}")
    for path in sorted(root.glob("*__*/summary.json")):
        a, b = path.parent.name.split("__")
        s = json.loads(path.read_text())
        points.append((a, b, s["mean_margin_a"], s["standard_error"]))
        rating = elo(s["win_rate_a"], s["win_rate_error"])
        ratings.append((a, b, *rating))
        record = f"{s['wins_a']}-{s['wins_b']}-{s['draws']}"
        print(f"{a + ' vs ' + b:26} {s['games']:5d} {record:>12} {s['win_rate_a']:7.1%} +/-{s['win_rate_error']:5.1%} "
              f"{rating[0]:+5.0f} +/-{rating[1]:3.0f} {s['mean_margin_a']:+7.2f} +/-{s['standard_error']:.2f}")
    if not points:
        sys.exit(f"no matches in {root}")
    report("Elo", ratings, 0)
    report("points per game", points, 2)


if __name__ == "__main__":
    main()
