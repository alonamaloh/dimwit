"""Round-robin tournament of search settings (or networks), fitted as one model.

Every pair of players plays the same number of games, in blocks: each block plays every pair once (in a fixed
shuffled order), so stopping after any whole block leaves a balanced design. Each (block, pair) is one run of the
match tool (colors alternate within its pairs of games), and its result is appended to RESULTS as a JSON line;
rerunning skips what is done, so a stopped tournament resumes.

The fit is least squares on score margins (the margin version of Bradley-Terry): each run's mean margin m of player
i over player j, with standard error s, is an observation of theta_i - theta_j, weighted by its number of games (one variance per game, pooled from the
runs' standard errors). The reference
player is fixed at 0. With all pairs played equally, a difference between two players has half the variance it would
have if both had only played the reference (the star design), for the same number of games.

Decide the players, games per pair and visits before the first game (match-statistics rule), and confirm the winner
with a fresh match against the reference: the best of a field is biased upward.

  round_robin.py CONFIG.json            play (or resume), then print the fit
  round_robin.py CONFIG.json --fit      print the fit of what has been played

CONFIG: {"match": "build-next/match", "results": "runs/rr/x.jsonl", "size": 13, "visits": 1600, "blocks": 4,
         "parallel": 12 (optional: runs played together in one match process; default the pairs of one block),
         "pairs_per_block": 25, "seed": 1, "reference": "incumbent",
         "common": ["--komi", "7.5", "--win-weight", "20", ...],
         "players": {"incumbent": {"weights": "net.bin", "flags": []},
                     "hn": {"weights": "net.bin", "flags": ["--constant-sigma", "169", ...]}}}
A player's flags are match-tool search options (given without the -b suffix; the driver adds it for player B)."""
import itertools, json, math, random, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Options the match tool takes for each player separately (the -b form for player B).
PER_PLAYER = {"--policy-temperature", "--uniform-prior", "--fpu-reduction", "--exploration", "--fixed-sigma-prior",
              "--constant-sigma", "--exploration-growth", "--exploration-base", "--sigma-min", "--visits"}


def as_b(flags):
    out = []
    for k, v in zip(flags[::2], flags[1::2]):
        if k not in PER_PLAYER: raise ValueError(f"{k} is not a per-player match option")
        out += [k + "-b", v]
    return out


def check(flags):
    if len(flags) % 2: raise ValueError(f"flags must come in pairs: {flags}")
    for k in flags[::2]:
        if k not in PER_PLAYER: raise ValueError(f"{k} is not a per-player match option")


def schedule(cfg):
    names = list(cfg["players"])
    pairs = list(itertools.combinations(names, 2))
    rng = random.Random(cfg.get("seed", 1))
    out = []
    for block in range(cfg["blocks"]):
        order = pairs[:]
        rng.shuffle(order)
        for i, (a, b) in enumerate(order):
            # Alternate which player is A from block to block (the tool alternates colors within a run anyway).
            if (block + i) % 2: a, b = b, a
            out.append((block, a, b))
    return out


def done_runs(path):
    if not path.exists(): return {}
    runs = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        runs[(r["block"], r["a"], r["b"])] = r
    return runs


def round_line(cfg, block, a, b, names):
    """One pairing of a --round file: PAIRS SEED A key value ... B key value ..."""
    seed = cfg.get("seed", 1) * 1000003 + block * 1009 + names.index(a) * 31 + names.index(b)
    words = [str(cfg["pairs_per_block"]), str(seed), "A"]
    for k, v in zip(cfg["players"][a]["flags"][::2], cfg["players"][a]["flags"][1::2]): words += [k[2:], str(v)]
    words.append("B")
    for k, v in zip(cfg["players"][b]["flags"][::2], cfg["players"][b]["flags"][1::2]): words += [k[2:], str(v)]
    return " ".join(words)


def play(cfg, path):
    """Plays the missing runs in schedule order, cfg["parallel"] at a time (default the pairs of one block), all
    in one match process (--round): its games share the network's batches, which runs of a few games alone leave
    mostly empty. Needs one network for all players. Results are recorded when each process ends."""
    runs = done_runs(path)
    todo = [x for x in schedule(cfg) if x not in runs]
    print(f"{len(runs)} runs done, {len(todo)} to play", flush=True)
    weights = {p["weights"] for p in cfg["players"].values()}
    if len(weights) != 1: sys.exit("round mode needs one network for all players")
    for p in cfg["players"].values():
        if "--visits" in p["flags"][::2]: sys.exit("round mode plays every player at cfg visits")
    width = cfg.get("parallel", len(cfg["players"]) * (len(cfg["players"]) - 1) // 2)
    names = sorted(cfg["players"])
    pending = todo[:]
    while pending:
        batch, pending = pending[:width], pending[width:]
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as spec:
            spec.write("".join(round_line(cfg, *x, names) + "\n" for x in batch))
            spec_path = Path(spec.name)
        out = spec_path.with_suffix(".json")
        cmd = [str(ROOT / cfg["match"]), "--a", next(iter(weights)), "--b", next(iter(weights)),
               "--size", str(cfg["size"]), "--visits", str(cfg["visits"]), "--round", str(spec_path),
               "--json", str(out), *cfg.get("common", [])]
        start = time.time()
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if proc.returncode != 0:
            sys.exit(f"match failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-2000:]}")
        results = json.loads(out.read_text()); out.unlink(); spec_path.unlink()
        seconds = round(time.time() - start, 1)
        for (block, a, b), m in zip(batch, results):
            rec = dict(block=block, a=a, b=b, games=m["games"], margin=m["mean_margin_a"], se=m["standard_error"],
                       wins_a=m["wins_a"], wins_b=m["wins_b"], draws=m["draws"], seconds=seconds)
            with path.open("a") as f: f.write(json.dumps(rec) + "\n")
            print(f"{time.strftime('%H:%M:%S')} block {block} {a} vs {b}: {rec['margin']:+.2f} +/- {rec['se']:.2f} "
                  f"({rec['wins_a']}-{rec['wins_b']}-{rec['draws']})", flush=True)
        print(f"{time.strftime('%H:%M:%S')} {len(batch)} runs in {seconds:.0f} s", flush=True)


def solve(A, y):
    """Solves A x = y (A symmetric positive definite, small) by Gauss-Jordan; returns x and A^-1."""
    n = len(A)
    M = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] + [y[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        if abs(piv) < 1e-12: raise ValueError("the design does not connect all players")
        M[c] = [v / piv for v in M[c]]
        for r in range(n):
            if r != c and M[r][c]:
                f = M[r][c]
                M[r] = [v - f * w for v, w in zip(M[r], M[c])]
    return [M[i][-1] for i in range(n)], [M[i][n:2 * n] for i in range(n)]


def fit(cfg, path):
    runs = list(done_runs(path).values())
    names = list(cfg["players"])
    ref = cfg.get("reference", names[0])
    free = [p for p in names if p != ref]
    idx = {p: i for i, p in enumerate(free)}
    k = len(free)
    # One variance per game, pooled over all runs: weighting each run by its own estimated SE would let noisy
    # small-sample SEs decide the weights.
    var_game = sum(r["se"] ** 2 * r["games"] for r in runs) / len(runs)
    A = [[0.0] * k for _ in range(k)]; y = [0.0] * k
    for r in runs:
        w = r["games"] / var_game
        x = [0.0] * k
        if r["a"] in idx: x[idx[r["a"]]] += 1
        if r["b"] in idx: x[idx[r["b"]]] -= 1
        for i in range(k):
            y[i] += w * x[i] * r["margin"]
            for j in range(k): A[i][j] += w * x[i] * x[j]
    theta, cov = solve(A, y)
    resid = sum((r["margin"] - ((theta[idx[r["a"]]] if r["a"] in idx else 0) -
                                (theta[idx[r["b"]]] if r["b"] in idx else 0))) ** 2 * r["games"] / var_game
                for r in runs)
    games = sum(r["games"] for r in runs)
    blocks = len({r["block"] for r in runs})
    print(f"\n{games} games in {len(runs)} runs ({blocks} blocks started); reference {ref} = 0")
    print(f"goodness of fit: chi^2 {resid:.1f} on {len(runs) - k} degrees of freedom")
    rows = sorted(((theta[idx[p]], math.sqrt(cov[idx[p]][idx[p]])) if p in idx else (0.0, 0.0), p) for p in names)
    for (t, s), p in reversed(rows):
        print(f"  {p:24s} {t:+6.2f} +/- {s:.2f} points per game")
    print("\npairwise (row minus column, +/- SE):")
    print(" " * 26 + "".join(f"{p[:12]:>14s}" for p in names))
    val = lambda p: theta[idx[p]] if p in idx else 0.0
    def var(p, q):
        v = 0.0
        for u, sgn_u in ((p, 1), (q, -1)):
            for w, sgn_w in ((p, 1), (q, -1)):
                if u in idx and w in idx: v += sgn_u * sgn_w * cov[idx[u]][idx[w]]
        return v
    for p in names:
        cells = "".join(f"{'':>14s}" if p == q else f"{val(p) - val(q):+7.2f}+/-{math.sqrt(max(var(p, q), 0)):.2f}".rjust(14)
                        for q in names)
        print(f"  {p:24s}{cells}")


def main():
    cfg_path = Path(sys.argv[1])
    cfg = json.loads(cfg_path.read_text())
    for p in cfg["players"].values(): check(p["flags"])
    path = ROOT / cfg["results"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if "--fit" not in sys.argv[2:]: play(cfg, path)
    fit(cfg, path)


if __name__ == "__main__":
    main()
