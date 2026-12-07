"""Share of key chains judged right (mean ownership from the owner's side has the sign of its fate), per kind
(race_lost, race_won) and both, with the standard error, and the mean log loss; per network and visits.
  analyze.py FILE [FILE ...]"""
import json, math, sys, collections
from pathlib import Path
here = Path(__file__).parent
R = [json.loads(l) for f in sys.argv[1:] for l in open(here / f)]
cells = collections.defaultdict(list)
for r in R:
    for c in r["chains"]:
        if c["key"]: cells[(r["net"], r["visits"], r["kind"])].append(c)
right = lambda c: (c["alive"] > 0) == (c["outcome"] == "survived")
loss = lambda c: -math.log((1 + max(-.98, min(.98, c["alive"])) * (1 if c["outcome"] == "survived" else -1)) / 2)
nets = list(dict.fromkeys(r["net"] for r in R)); V = sorted({r["visits"] for r in R})
for net in nets:
    for v in V:
        parts = []
        for kind in ("race_lost", "race_won", None):
            cs = [c for (n, vv, k), l in cells.items() if n == net and vv == v and (kind is None or k == kind) for c in l]
            if not cs: continue
            p = sum(map(right, cs)) / len(cs)
            parts.append(f"{kind or 'all':9s} {100*p:3.0f}% +/- {100*math.sqrt(p*(1-p)/len(cs)):2.0f} (n {len(cs)}, loss {sum(map(loss, cs))/len(cs):.2f})")
        print(f"{net:10s} {v:5d}: " + " | ".join(parts))
