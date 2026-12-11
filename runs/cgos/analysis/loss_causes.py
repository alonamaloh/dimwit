"""Why a bot lost its CGOS games: for each loss, the stretch where its own score estimate fell most (the "collapse"),
the region whose ownership flipped against it there, and a rough cause for that region (from the bot's own recorded
ownership maps; no engine needed).

  python3 runs/cgos/analysis/loss_causes.py DIR BOT [--window 20] [--json out.json]

Ownership and scores are the bot's CC analysis (mover's view). The collapse is the largest drop of the bot's score
over --window plies (between two of its own moves). Flipped points: the bot's ownership went from >= +0.3 at the
start of the collapse to <= -0.3 at its end. Causes, checked in order:
  opening      the collapse starts before ply 50;
  race         a dying chain of the bot (>= 3 stones) touched an opponent chain the bot thought it owned (>= +0.3);
  group died   a chain of the bot (>= 3 stones) in the region died, with no such opponent chain next to it;
  enemy lived  opponent stones in the region the bot thought dead (>= +0.3) ended up the opponent's;
  territory    only empty points flipped (an invasion or reduction the bot misjudged);
  gradual      the collapse is under a third of the bot's total score loss (no single turning point).
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from big_losses_lib import N, NODE, eyes, group, nb, play  # noqa: E402

CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+"
COLS = "ABCDEFGHJKLMNOPQRST"
vx = lambda p: f"{COLS[p % N]}{N - p // N}"


def cc_of(props):
    m = re.search(r"CC\[((?:[^\]\\]|\\.)*)\]", props)
    if not m:
        return None
    try:
        return json.loads(m.group(1).replace("\\]", "]"))
    except ValueError:
        return None


def analyse(path, bot, window, close=None):
    t = path.read_text(errors="replace")
    pb = re.search(r"PB\[([^\]]*)\]", t).group(1).strip()
    pw = re.search(r"PW\[([^\]]*)\]", t).group(1).strip()
    res = re.search(r"RE\[([^\]]*)\]", t).group(1).strip()
    me = 1 if pb == bot else 2
    opp = pw if me == 1 else pb
    rating = re.search(r"%sR\[(\d+)" % ("W" if me == 1 else "B"), t)
    info = {"game": path.stem, "opponent": opp, "opp_rating": int(rating.group(1)) if rating else None,
            "color": "B" if me == 1 else "W", "result": res}
    if res[:1] == info["color"]:
        return None
    b = [0] * (N * N)
    boards, mine, theirs = [], [], []  # boards[k]: before ply k; mine: (ply, score, own) after the bot's move
    for k, m in enumerate(NODE.finditer(t)):
        c = 1 if m.group(1) == "B" else 2
        s = m.group(2)
        boards.append(list(b))
        if s:
            play(b, (ord(s[1]) - 97) * N + (ord(s[0]) - 97), c)
        cc = cc_of(m.group(3))
        if cc and cc.get("score") is not None:
            o = cc.get("ownership")
            own = [CHARS.index(ch) / 31 - 1 for ch in o] if isinstance(o, str) and len(o) == N * N else None
            (mine if c == me else theirs).append((k + 1, cc["score"], cc.get("winrate"), own))
    boards.append(list(b))
    info["plies"] = len(boards) - 1
    mine = [x for x in mine if x[3] is not None]
    if len(mine) < 10:
        info["cause"] = "no analysis"
        return info
    # The collapse: the largest score drop between two of the bot's moves at most `window` plies apart.
    best = (0, 0, 0)
    for i in range(len(mine)):
        if close is not None and (mine[i][1] < close or mine[i][0] < 20):
            continue
        for j in range(i + 1, len(mine)):
            if mine[j][0] - mine[i][0] > window:
                break
            d = mine[i][1] - mine[j][1]
            if d > best[0]:
                best = (d, i, j)
    drop, i, j = best
    if drop == 0:
        info["cause"] = "never close"
        return info
    peak = max(x[1] for x in mine[: max(1, len(mine) // 6)] + mine[:i + 1])
    total = peak - (max(close, mine[-1][1]) if close is not None else mine[-1][1])
    cross = next((x[0] for x in mine if close is not None and x[1] < close and x[0] >= 20), None)
    info["lost_at"] = cross
    k0, k1 = mine[i][0], mine[j][0]
    info.update(start=k0, end=k1, score_before=mine[i][1], score_after=mine[j][1], drop=round(drop, 1),
                total=round(total, 1), final_score=mine[-1][1])
    opp_before = [x for x in theirs if x[0] <= k0]
    if opp_before and opp_before[-1][2] is not None:
        info["opp_winrate_at_start"] = opp_before[-1][2]
    own0, own1 = mine[i][3], mine[j][3]
    last_own = mine[-1][3]
    board = boards[k0]
    flipped = [p for p in range(N * N) if own0[p] >= 0.3 and own1[p] <= -0.3]
    info["flipped"] = len(flipped)
    info["region"] = sorted(vx(p) for p in flipped)[:12]
    # Chains of the bot in the region that died (by the end of the collapse, or by the game's last analysis).
    dead, seen = [], set()
    for p in flipped:
        if board[p] == me and p not in seen:
            g, libs = group(board, p)
            seen |= g
            gone = sum(1 for q in g if boards[k1][q] != me or last_own[q] <= -0.5)
            if len(g) >= 3 and gone >= len(g) / 2:
                touching = set()
                for q in g:
                    for r in nb(q):
                        if board[r] == 3 - me:
                            touching.add(r)
                enemy = {}
                for r in touching:
                    if r not in enemy:
                        eg, el = group(board, r)
                        for q in eg:
                            enemy[q] = (eg, el)
                chains = {id(v[0]): v for v in enemy.values()}.values()
                thought_dead = [(eg, el) for eg, el in chains if sum(own0[q] for q in eg) / len(eg) >= 0.3]
                dead.append({"size": len(g), "libs": len(libs), "eyes": eyes(board, g, me),
                             "at": vx(min(g)), "enemy_min_libs": min((len(el) for _, el in chains), default=0),
                             "race_with": [(len(eg), len(el)) for eg, el in thought_dead]})
    enemy_lived = sum(1 for p in flipped if board[p] == 3 - me)
    info["dead_chains"] = dead
    info["enemy_stones_lived"] = enemy_lived
    if k0 < 50:
        cause = "opening"
    elif total > 0 and min(drop, total) < total / 2 if close is not None else total > 0 and drop < total / 3:
        cause = "gradual"
    elif any(d["race_with"] for d in dead):
        cause = "race"
    elif dead:
        cause = "group died"
    elif enemy_lived >= 3:
        cause = "enemy lived"
    else:
        cause = "territory"
    info["cause"] = cause
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("bot")
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--close", type=float, default=None,
                        help="only collapses that start while the bot's score is at least this (e.g. -8: where a close "
                             "game turned); the total is then the fall from its best to this level")
    args = parser.parse_args()
    rows = [r for f in sorted(args.folder.glob("*.sgf")) if (r := analyse(f, args.bot, args.window, args.close))]
    for r in rows:
        line = (f"{r['game']} {r['color']} vs {r['opponent']} ({r['opp_rating']}) {r['result']}: {r['cause']}")
        if "start" in r:
            line += (f"; plies {r['start']}-{r['end']} score {r['score_before']:+.1f} -> {r['score_after']:+.1f} "
                     f"(drop {r['drop']}, total {r['total']}), {r['flipped']} points flipped, "
                     f"score below the line from ply {r.get('lost_at')}")
            if "opp_winrate_at_start" in r:
                line += f", opponent's win rate at start {r['opp_winrate_at_start']:.2f}"
            for d in r["dead_chains"]:
                line += (f"\n    dead chain {d['at']} size {d['size']} libs {d['libs']} eyes {d['eyes']} "
                         f"enemy min libs {d['enemy_min_libs']} race with {d['race_with']}")
        print(line)
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
