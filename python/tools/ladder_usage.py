#!/usr/bin/env python
"""Does the network use its ladder plane, and do ladders get played right in self-play?

On positions from the given generations, the engine's ladder reader (the codes the network sees)
marks chains. For each kind of chain this reports, from the mover's side:

  - use: the raw network's ownership of the chain and policy on the key move, with the real ladder
    plane and with the plane zeroed (no ladder information), and the policy change (KL);
  - play: the search's share of visits on the key move (full searches only);
  - outcome: the chain's final ownership in the game (+1 the mover's, -1 the opponent's).

Each marked kind has an unmarked control of the same shape: an atari the reader says escapes,
a two-liberty chain whose ladder fails. Key moves: for a chain in atari, its liberty (running
for my chain, capturing for theirs); for a two-liberty chain, its two liberties (atari on theirs,
extending mine). A sample of chains in atari is also re-read by ladder_probe.py's independent
reader (no node budget, depth 40), as a check on the engine's reader.

  python python/tools/ladder_usage.py --run runs/main --generations 652 653 654
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "tools"))

import ladder_probe as lp  # noqa: E402
from gonet.data import read_file  # noqa: E402
from gonet.ladder import ladder_codes  # noqa: E402
from nakade_probe import load  # noqa: E402

N = 9
AREA = N * N

# (kind, owner, liberties, code): owner 1 = the mover's chain, 2 = the opponent's.
KINDS = [
    ("my atari, cannot escape (1)", 1, 1, 1),
    ("my atari, escapes", 1, 1, 0),
    ("their atari, cannot escape (5)", 2, 1, 5),
    ("their atari, would escape", 2, 1, 0),
    ("their 2 libs, my ladder (2)", 2, 2, 2),
    ("their 2 libs, no ladder", 2, 2, 0),
    ("my 2 libs, their ladder (3)", 1, 2, 3),
    ("my 2 libs, no ladder", 1, 2, 0),
]
# The code the reader puts on a chain of each (owner, liberties) shape when the ladder works.
SHAPE_CODE = {(1, 1): 1, (2, 1): 5, (2, 2): 2, (1, 2): 3}


class Exhausted(Exception):
    pass


def budgeted_reader(nodes):
    """ladder_probe's escapes(), stopped after a node budget so pathological cases cannot hang."""
    left = [0]
    captured, escapes = lp.captured, lp.escapes

    def counted(f):
        def g(*args, **kwargs):
            left[0] -= 1
            if left[0] < 0:
                raise Exhausted
            return f(*args, **kwargs)
        return g

    lp.captured, lp.escapes = counted(captured), counted(escapes)

    def read(board, target):
        left[0] = nodes
        try:
            return lp.escapes(board, target, 40)
        except Exhausted:
            return None
    return read


def chains(stones):
    """[(owner, members as flat indices, liberties as flat indices)] for a flat 81-array of 0/1/2."""
    seen, out = np.zeros(AREA, bool), []
    for p in range(AREA):
        if stones[p] == 0 or seen[p]:
            continue
        color, todo, members, libs = stones[p], [p], [p], set()
        seen[p] = True
        while todo:
            q = todo.pop()
            x, y = q % N, q // N
            for r in ([q - 1] if x > 0 else []) + ([q + 1] if x < N - 1 else []) + \
                     ([q - N] if y > 0 else []) + ([q + N] if y < N - 1 else []):
                if stones[r] == 0:
                    libs.add(r)
                elif stones[r] == color and not seen[r]:
                    seen[r] = True
                    members.append(r)
                    todo.append(r)
        out.append((int(color), members, sorted(libs)))
    return out


@torch.no_grad()
def network(model, raw, codes, prev_pass, device, batch=512):
    """Policy probabilities [B, 82] and ownership tanh [B, 81] with the real and the zeroed plane."""
    out = {"real": ([], []), "zero": ([], [])}
    for start in range(0, len(raw), batch):
        r = torch.from_numpy(np.ascontiguousarray(raw[start:start + batch])).to(device)
        c = torch.from_numpy(np.ascontiguousarray(codes[start:start + batch])).to(device)[:, None]
        g = torch.from_numpy(prev_pass[start:start + batch].astype(np.float32)).to(device)[:, None]
        for name, plane in (("real", c), ("zero", torch.zeros_like(c))):
            policy, own = model(torch.cat([r, plane], 1), g)
            out[name][0].append(policy.float().softmax(1).cpu().numpy())
            out[name][1].append(torch.tanh(own.float()).reshape(len(r), -1).cpu().numpy())
    return {k: (np.concatenate(v[0]), np.concatenate(v[1])) for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "main")
    parser.add_argument("--checkpoint", type=Path, help="default: the run's latest.pt")
    parser.add_argument("--generations", type=int, nargs="+", required=True)
    parser.add_argument("--positions", type=int, default=60000, help="positions sampled")
    parser.add_argument("--reread", type=int, default=300, help="chains in atari re-read per kind")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = np.concatenate([read_file(f)[1] for g in args.generations
                           for f in sorted((args.run / "data" / f"gen_{g:05d}").glob("*.gosp"))])
    data = data[rng.permutation(len(data))[: args.positions]]
    raw = np.array(data["raw"])
    codes = ladder_codes(raw[:, :1])
    print(f"{len(data)} positions from generations {args.generations}; "
          f"{(codes.reshape(len(data), -1) > 0).any(1).mean():.1%} have a ladder mark", flush=True)

    model, variant = load(args.checkpoint or args.run / "latest.pt")
    model = model.to(device)
    out = network(model, raw, codes, np.array(data["prev_pass"]), device)
    p_real, own_real = out["real"]
    p_zero, own_zero = out["zero"]
    kl = (p_real * (np.log(p_real + 1e-9) - np.log(p_zero + 1e-9))).sum(1)
    marked = (codes.reshape(len(data), -1) > 0).any(1)
    print(f"network {args.checkpoint or args.run / 'latest.pt'} ({variant})")
    print(f"policy KL(real || plane zeroed): marked positions {kl[marked].mean():.4f} "
          f"(median {np.median(kl[marked]):.4f}, 90th percentile {np.percentile(kl[marked], 90):.4f}); "
          f"unmarked {kl[~marked].mean():.1e} (identical inputs)")

    rows = defaultdict(lambda: defaultdict(list))
    reread_pool = defaultdict(list)
    for i in range(len(data)):
        stones = raw[i, 0].reshape(-1)
        code = codes[i].reshape(-1)
        final = data["ownership"][i].reshape(-1).astype(np.float32)
        visits = data["visits"][i].astype(np.float64)
        full = bool(data["has_policy"][i]) and visits.sum() > 0
        for owner, members, libs in chains(stones):
            n_libs = len(libs)
            if n_libs > 2:
                continue
            is_marked = SHAPE_CODE[(owner, n_libs)] in set(code[members].tolist())
            for kind, k_owner, k_libs, k_code in KINDS:
                if owner != k_owner or n_libs != k_libs or (k_code != 0) != is_marked:
                    continue
                r = rows[kind]
                r["size"].append(len(members))
                r["own_real"].append(own_real[i, members].mean())
                r["own_zero"].append(own_zero[i, members].mean())
                r["final"].append(final[members].mean())
                r["p_real"].append(p_real[i, libs].sum())
                r["p_zero"].append(p_zero[i, libs].sum())
                if full:
                    r["visits"].append(visits[libs].sum() / visits.sum())
                if k_code == 2:
                    starts = np.flatnonzero(code == 4)
                    r["start_real"].append(p_real[i, starts].sum())
                    r["start_zero"].append(p_zero[i, starts].sum())
                    if full:
                        r["start_visits"].append(visits[starts].sum() / visits.sum())
                if n_libs == 1:
                    reread_pool[kind].append((i, members[0]))

    print(f"\n{'chain kind':32} {'count':>6} {'size':>5} | {'own real':>8} {'zeroed':>7} {'final':>6} | "
          f"{'key move: prior':>15} {'zeroed':>7} {'visits':>7}")
    for kind, *_ in KINDS:
        r = rows[kind]
        if not r["size"]:
            print(f"{kind:32} {0:6d}")
            continue
        m = {k: float(np.mean(v)) if v else float("nan") for k, v in r.items()}
        print(f"{kind:32} {len(r['size']):6d} {m['size']:5.1f} | {m['own_real']:+8.3f} {m['own_zero']:+7.3f} "
              f"{m['final']:+6.3f} | {m['p_real']:15.3f} {m['p_zero']:7.3f} {m['visits']:7.3f}")
        size = np.array(r["size"])
        for name, lo, hi in (("1 stone", 1, 1), ("2 stones", 2, 2), ("3-4 stones", 3, 4), ("5+ stones", 5, 999)):
            sel = (size >= lo) & (size <= hi)
            if sel.sum() == 0 or (lo == 1 and sel.all()):
                continue
            b = {k: np.array(v)[sel] for k, v in r.items() if len(v) == len(size)}
            print(f"{'  ' + name:32} {int(sel.sum()):6d} {'':5} | {b['own_real'].mean():+8.3f} "
                  f"{b['own_zero'].mean():+7.3f} {b['final'].mean():+6.3f} | {b['p_real'].mean():15.3f} "
                  f"{b['p_zero'].mean():7.3f}")
        if "start_real" in r:
            print(f"{'  ladder start (4)':32} {'':6} {'':5} | {'':8} {'':7} {'':6} | "
                  f"{m['start_real']:15.3f} {m['start_zero']:7.3f} {m['start_visits']:7.3f}")

    # Outcome detail for the chains that matter most.
    for kind in ("my atari, cannot escape (1)", "their 2 libs, my ladder (2)", "my 2 libs, their ladder (3)"):
        f = np.array(rows[kind]["final"])
        if len(f):
            print(f"{kind}: ended the mover's {np.mean(f > 0.5):.1%}, the opponent's {np.mean(f < -0.5):.1%}, "
                  f"mixed or neutral {np.mean(np.abs(f) <= 0.5):.1%}")

    read = budgeted_reader(20000)
    print("\nindependent re-read (ladder_probe.py reader) of chains in atari:")
    for kind in ("my atari, cannot escape (1)", "my atari, escapes", "their atari, cannot escape (5)",
                 "their atari, would escape"):
        pool = reread_pool[kind]
        if not pool:
            continue
        pick = [pool[j] for j in rng.permutation(len(pool))[: args.reread]]
        verdicts = []
        for i, p in pick:
            board = [[0] * N for _ in range(N)]
            stones = raw[i, 0]
            for y in range(N):
                for x in range(N):
                    board[y][x] = int(stones[y, x])
            verdicts.append(read(board, (p % N, p // N)))
        expect_escape = "escape" in kind and "cannot" not in kind
        odd = [(pick[j], v) for j, v in enumerate(verdicts) if v is not None and v != expect_escape]
        for (i, p), v in odd[:2]:
            print(f"    disagreement ({kind}; re-read says {'escapes' if v else 'cannot escape'}), "
                  f"chain at {'ABCDEFGHJ'[p % N]}{N - p // N}, X to move, codes in brackets:")
            for y in range(N):
                cells = []
                for x in range(N):
                    q = y * N + x
                    c = ".XO"[raw[i, 0, y, x]] if q != p else "#"
                    cells.append(c + (str(codes[i, y, x]) if codes[i, y, x] else " "))
                print("      " + " ".join(cells))
        esc = sum(v is True for v in verdicts)
        dead = sum(v is False for v in verdicts)
        skipped = sum(v is None for v in verdicts)
        print(f"  {kind:32} {len(pick):4d} re-read: escapes {esc}, cannot escape {dead}, over budget {skipped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
