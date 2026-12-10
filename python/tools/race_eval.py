#!/usr/bin/env python
"""Test sets and paired evaluation for the capturing-race input experiment (2026-12-10).

  build: python python/tools/race_eval.py build --out runs/race_replay/sets
  eval:  python python/tools/race_eval.py eval --sets runs/race_replay/sets --out runs/race_replay/eval \\
             ladder10=runs/halfwit/checkpoints/gen_00010.pt race10=runs/race_replay/race/ema_00010.pt
  compare: python python/tools/race_eval.py compare --out runs/race_replay/eval ladder10 race10

Sets (fixed once built; none of their games is ever trained on):
  general  held-out rows of Halfwit generations 8-10 (train.py's 5% split by game);
  race     held-out rows of generations 1-10 with a close capturing race: an own and an opponent chain that touch,
           each of at least 4 stones and at most 3 liberties, their liberty counts within one of each other, exactly
           one of them dead at the end of the game. The measured points are the stones of all such pairs;
  cgos     positions from halfwit-19-0's CGOS games 10, 20 and 30 moves before a chain of at least 3 stones (with
           at least 2 liberties then, touching an enemy chain of at most 5) was captured: its stones (target dead)
           and those of the enemy chains touching it that were never captured (target alive).
Per row: policy KL (general and race), ownership cross-entropy on the measured points (all points for general),
and the squared score error (general). compare prints the paired differences, with standard errors over games.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
import train as T  # noqa: E402
import mixed_ladder as M  # noqa: E402
from gonet.data import record_dtype  # noqa: E402
from gonet.model import expected_score  # noqa: E402

N = 19
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def chains(stone):
    """stone [n, n] (0 empty, 1, 2) -> (label [n, n] (-1 empty), list of (colour, points, liberties))."""
    n = stone.shape[0]
    label = -np.ones((n, n), np.int32)
    out = []
    for y in range(n):
        for x in range(n):
            if stone[y, x] == 0 or label[y, x] >= 0:
                continue
            c, k = stone[y, x], len(out)
            pts, libs, todo = [], set(), [(y, x)]
            label[y, x] = k
            while todo:
                yy, xx = todo.pop()
                pts.append((yy, xx))
                for dy, dx in DIRS:
                    a, b = yy + dy, xx + dx
                    if 0 <= a < n and 0 <= b < n:
                        if stone[a, b] == 0:
                            libs.add((a, b))
                        elif stone[a, b] == c and label[a, b] < 0:
                            label[a, b] = k
                            todo.append((a, b))
            out.append((c, pts, libs))
    return label, out


def neighbours_of_chain(label, pts, n):
    near = set()
    for y, x in pts:
        for dy, dx in DIRS:
            a, b = y + dy, x + dx
            if 0 <= a < n and 0 <= b < n and label[a, b] >= 0:
                near.add(int(label[a, b]))
    return near


def race_mask(row):
    """The stones of the race pairs of a training row (see the module doc), or None."""
    stone, own = row["raw"][0], row["ownership"]
    label, cs = chains(stone)
    mask = np.zeros(stone.shape, bool)
    for i, (c, pts, libs) in enumerate(cs):
        if c != 1 or len(pts) < 4 or len(libs) > 3:
            continue
        dead_i = np.mean([own[y, x] for y, x in pts]) < 0
        for j in neighbours_of_chain(label, pts, stone.shape[0]):
            cj, pj, lj = cs[j]
            if cj != 2 or len(pj) < 4 or len(lj) > 3 or abs(len(lj) - len(libs)) > 1:
                continue
            dead_j = np.mean([own[y, x] for y, x in pj]) > 0
            if dead_i != dead_j:
                for y, x in pts + pj:
                    mask[y, x] = True
    return mask if mask.any() else None


# ---- SGF replay for the CGOS set ----
NODE = re.compile(r";([BW])\[([a-s]{0,2})\]")


def play(stone, c, y, x):
    """Plays colour c at (y, x) on a [n, n] board in place (with captures)."""
    n = stone.shape[0]
    stone[y, x] = c
    o = 3 - c
    for dy, dx in DIRS:
        a, b = y + dy, x + dx
        if not (0 <= a < n and 0 <= b < n) or stone[a, b] != o:
            continue
        group, seen, todo, free = [], {(a, b)}, [(a, b)], False
        while todo and not free:
            p, q = todo.pop()
            group.append((p, q))
            for ey, ex in DIRS:
                u, v = p + ey, q + ex
                if 0 <= u < n and 0 <= v < n and (u, v) not in seen:
                    if stone[u, v] == 0:
                        free = True
                        break
                    if stone[u, v] == o:
                        seen.add((u, v))
                        todo.append((u, v))
        if not free:
            for p, q in seen:
                stone[p, q] = 0


def cgos_rows(sgf_dir, bot):
    """Rows (record dtype) and masks for the cgos set."""
    rows, masks, games = [], [], []
    for gi, f in enumerate(sorted(Path(sgf_dir).glob("*.sgf"))):
        t = f.read_text(errors="replace")
        pb = re.search(r"PB\[([^\]]*)\]", t).group(1).strip()
        me = 1 if pb == bot else 2
        moves = [(1 if m.group(1) == "B" else 2, m.group(2)) for m in NODE.finditer(t)]
        boards = []
        stone = np.zeros((N, N), np.int8)
        for c, s in moves:
            boards.append(stone.copy())  # Before move k.
            if len(s) == 2:
                play(stone, c, ord(s[1]) - 97, ord(s[0]) - 97)
        boards.append(stone.copy())
        final_label, _ = chains(boards[-1])
        # Captures: a chain present before move k and gone (all its stones empty) after it.
        for k in range(1, len(moves)):
            before, after = boards[k], boards[k + 1]
            gone = (before != 0) & (after == 0)
            if gone.sum() < 3:
                continue
            label, cs = chains(before)
            for i in set(label[gone].tolist()):
                c, pts, libs = cs[i]
                if len(pts) < 3 or not all(gone[y, x] for y, x in pts):
                    continue
                for back in (10, 20, 30):
                    s = k - back
                    if s < 0:
                        continue
                    snap = boards[s]
                    sl, scs = chains(snap)
                    ids = {int(sl[y, x]) for y, x in pts if snap[y, x] == c}
                    ids.discard(-1)
                    doomed = [p for j in ids for p in scs[j][1]]
                    if len(doomed) < 3 or min(len(scs[j][2]) for j in ids) < 2:
                        continue
                    enemy = set()
                    for j in ids:
                        enemy |= {e for e in neighbours_of_chain(sl, scs[j][1], N) if scs[e][0] != c}
                    if not enemy or min(len(scs[e][2]) for e in enemy) > 5:
                        continue
                    # Enemy chains never captured: all their stones still there at the end.
                    alive = [p for e in enemy for p in scs[e][1]
                             if all(boards[-1][y, x] == scs[e][0] for y, x in scs[e][1])]
                    to_move = moves[s][0] if s < len(moves) else 3 - moves[-1][0]
                    row = np.zeros((), record_dtype(N))
                    rel = np.where(snap == 0, 0, np.where(snap == to_move, 1, 2)).astype(np.int16)
                    l2, c2 = chains(snap)
                    libs_plane = np.zeros((N, N), np.int16)
                    size_plane = np.zeros((N, N), np.int16)
                    for cc, pp, ll in c2:
                        for y, x in pp:
                            libs_plane[y, x], size_plane[y, x] = len(ll), len(pp)
                    row["raw"][0], row["raw"][1], row["raw"][2] = rel, libs_plane, size_plane
                    row["game_id"], row["move_number"], row["to_move"] = gi, s, to_move
                    own = np.zeros((N, N), np.int8)
                    mask = np.zeros((N, N), bool)
                    for y, x in doomed:  # Dead: owned by the other colour.
                        own[y, x] = 1 if (3 - c) == to_move else -1
                        mask[y, x] = True
                    for y, x in alive:
                        own[y, x] = 1 if snap[y, x] == to_move else -1
                        mask[y, x] = True
                    row["ownership"] = own
                    rows.append(row)
                    masks.append(mask)
                    games.append(gi)
    return np.array(rows, dtype=record_dtype(N)), np.array(masks), np.array(games)


def build(out):
    out.mkdir(parents=True, exist_ok=True)
    run = ROOT / "runs" / "halfwit"
    general = np.concatenate([M.load_held(run / "data19" / f"gen_{g:05d}", g) for g in (8, 9, 10)])
    np.save(out / "general.npy", general)
    held = np.concatenate([M.load_held(run / "data19" / f"gen_{g:05d}", g) for g in range(1, 11)])
    keep, masks = [], []
    for i, row in enumerate(held):
        m = race_mask(row)
        if m is not None:
            keep.append(i)
            masks.append(m)
    np.save(out / "race.npy", held[keep])
    np.save(out / "race_mask.npy", np.array(masks))
    rows, cmask, games = cgos_rows(ROOT / "runs" / "cgos" / "19x19" / "halfwit-19-0", "halfwit-19-0")
    np.save(out / "cgos.npy", rows)
    np.save(out / "cgos_mask.npy", cmask)
    summary = {"general": len(general), "general_games": len(np.unique(general["game_id"])),
               "race": len(keep), "race_games": len(np.unique(held[keep]["game_id"])),
               "race_points": int(np.array(masks).sum()), "cgos": len(rows),
               "cgos_games": len(np.unique(games)), "cgos_points": int(cmask.sum())}
    (out / "summary.json").write_text(json.dumps(summary))
    print(summary)


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    variant = ck.get("variant") or ck["state"]["variant"]
    model = T.build_model(variant).to(device)
    model.load_state_dict(ck["ema"])
    return model.eval()


@torch.no_grad()
def per_row(model, rows, mask, device):
    """Per-row policy KL, ownership CE (over mask, or all points) and squared score error."""
    out = {"kl": [], "own": [], "sq": []}
    chunk = T.eval_chunk(rows)
    for start in range(0, len(rows), chunk):
        part = rows[start:start + chunk]
        raw, glob, policy, own = T.to_batch(np.array(part["raw"]), part["visits"], part["ownership"],
                                            part["prev_pass"], device, False)
        p, o = model(raw, glob)
        p, o = p.float(), o.float()
        valid = policy.sum(1) > 0
        logp = F.log_softmax(p, 1)
        kl = torch.where(valid, (policy * (policy.clamp_min(1e-12).log() - logp)).sum(1).nan_to_num(), torch.nan)
        ce = F.binary_cross_entropy_with_logits(2 * o, (1 + own) / 2, reduction="none")
        if mask is not None:
            m = torch.from_numpy(mask[start:start + chunk].reshape(len(part), -1)).to(device).float()
            own_ce = (ce * m).sum(1) / m.sum(1).clamp_min(1)
        else:
            own_ce = ce.mean(1)
        sq = (expected_score(o) - own.sum(1)) ** 2
        out["kl"].append(kl.cpu().numpy())
        out["own"].append(own_ce.cpu().numpy())
        out["sq"].append(sq.cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def evaluate(sets, out, models, device="cuda"):
    out.mkdir(parents=True, exist_ok=True)
    data = {"general": (np.load(sets / "general.npy"), None),
            "race": (np.load(sets / "race.npy"), np.load(sets / "race_mask.npy")),
            "cgos": (np.load(sets / "cgos.npy"), np.load(sets / "cgos_mask.npy"))}
    for spec in models:
        label, path = spec.split("=", 1)
        model = load_model(path, device)
        result = {}
        for name, (rows, mask) in data.items():
            r = per_row(model, rows, mask, device)
            for k, v in r.items():
                result[f"{name}_{k}"] = v
            result[f"{name}_game"] = rows["game_id"].astype(np.int64)
        np.savez(out / f"{label}.npz", **result)
        print(label, {k: round(float(np.nanmean(v)), 4) for k, v in result.items() if not k.endswith("_game")},
              flush=True)
        del model
        torch.cuda.empty_cache()


def compare(out, a, b):
    """Paired differences b - a, with standard errors from per-game sums."""
    ra, rb = np.load(out / f"{a}.npz"), np.load(out / f"{b}.npz")
    for key in sorted(ra.files):
        if key.endswith("_game"):
            continue
        name = key.split("_")[0]
        d = rb[key] - ra[key]
        ok = ~np.isnan(d)
        if not ok.any():
            continue
        games = ra[f"{name}_game"][ok]
        d = d[ok]
        _, g = np.unique(games, return_inverse=True)
        per_game = np.bincount(g, weights=d)
        counts = np.bincount(g)
        mean = d.mean()
        # SE of the mean with games as clusters.
        se = np.sqrt(np.sum((per_game - counts * mean) ** 2)) / len(d)
        print(f"{key:12} {a} {np.nanmean(ra[key]):.4f}  {b} {np.nanmean(rb[key]):.4f}  "
              f"diff {mean:+.4f} +/- {se:.4f} ({mean / se if se > 0 else float('nan'):+.1f} SE), "
              f"{len(d)} rows, {len(counts)} games")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("eval")
    p.add_argument("--sets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("models", nargs="+", help="LABEL=CHECKPOINT")
    p = sub.add_parser("compare")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("a")
    p.add_argument("b")
    args = parser.parse_args()
    if args.cmd == "build":
        build(args.out)
    elif args.cmd == "eval":
        evaluate(args.sets, args.out, args.models)
    else:
        compare(args.out, args.a, args.b)


if __name__ == "__main__":
    main()
