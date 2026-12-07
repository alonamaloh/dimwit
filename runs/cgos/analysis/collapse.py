"""Where each lost game turned: the bot's largest win-rate drop over 10 of its own moves (from its CC analysis), and
the bot's groups at that point that were captured later (size, liberties, eye regions, the fewest liberties of an
adjacent opponent group), plus the stones the bot lost between the drop's start and its end.
  collapse.py DIR BOT N"""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from big_losses_lib import *  # noqa
d, bot = Path(sys.argv[1]), sys.argv[2]
vx = lambda p: f"{'ABCDEFGHJKLMNOPQRST'[p % N]}{N - p // N}"
for f in sorted(d.glob("*.sgf")):
    t = f.read_text(errors="replace")
    pb = re.search(r"PB\[([^\]]*)\]", t).group(1).strip()
    res = re.search(r"RE\[([^\]]*)\]", t).group(1).strip()
    me = 1 if pb == bot else 2
    if res[:1] == ("B" if me == 1 else "W"): continue
    b = [0] * (N * N); boards = []; wr = []; lost_by = {}
    for k, m in enumerate(NODE.finditer(t)):
        c = 1 if m.group(1) == "B" else 2; s = m.group(2)
        cc = re.search(r"CC\[((?:[^\]\\]|\\.)*)\]", m.group(3))
        if c == me and cc:
            try:
                v = json.loads(cc.group(1).replace("\\]", "]")).get("winrate")
                if v is not None: wr.append((k, v))
            except Exception: pass
        boards.append(list(b))
        if s:
            p = (ord(s[1]) - 97) * N + (ord(s[0]) - 97)
            for g in play(b, p, c):
                if c != me:
                    for q in g: lost_by[q] = lost_by.get(q, []) + [k]
    # Largest drop across 10 own moves.
    best = None
    for i in range(len(wr) - 10):
        drop = wr[i][1] - wr[i + 10][1]
        if best is None or drop > best[0]: best = (drop, wr[i][0], wr[i + 10][0], wr[i][1], wr[i + 10][1])
    if not best: continue
    drop, k1, k2, w1, w2 = best
    # Our groups at k1 captured later (any stone of the group captured after k1).
    b1 = boards[k1]; seen = set(); doomed = []
    for p in range(N * N):
        if b1[p] != me or p in seen: continue
        g, libs = group(b1, p); seen |= g
        later = [kk for q in g for kk in lost_by.get(q, []) if kk > k1]
        if later and len(g) >= 5:
            adj = {r for q in g for r in nb(q) if b1[r] == 3 - me}
            doomed.append(dict(size=len(g), at=vx(min(g)), libs=len(libs), eyes=eyes(b1, g, me),
                               opp_min_libs=min((len(group(b1, r)[1]) for r in adj), default=None),
                               captured_at=min(later) + 1))
    doomed.sort(key=lambda x: -x["size"])
    print(json.dumps(dict(file=f.name, res=res, me="B" if me == 1 else "W", drop=f"{w1:.2f}->{w2:.2f}",
                          moves=f"{k1 + 1}-{k2 + 1}", doomed=doomed[:3])))
