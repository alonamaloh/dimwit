"""For one bot's CGOS games: result, the largest group of the bot's stones captured (stones, the move it fell, and,
some moves before, its liberties, its eyes, and the smallest liberty count of an adjacent opponent group: a
capturing race if that one was short too), and the bot's win rate around it.
  big_losses.py DIR BOT N"""
import json, re, sys
from pathlib import Path
d, bot, N = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
NODE = re.compile(r";([BW])\[([a-z]{0,2})\]((?:[A-Z]+\[(?:[^\]\\]|\\.)*\])*)")
L = "ABCDEFGHJKLMNOPQRST"[:N]
def nb(p):
    y, x = divmod(p, N)
    if y > 0: yield p - N
    if y < N - 1: yield p + N
    if x > 0: yield p - 1
    if x < N - 1: yield p + 1
def group(b, p):
    c = b[p]; seen = {p}; stack = [p]; libs = set()
    while stack:
        q = stack.pop()
        for r in nb(q):
            if b[r] == c and r not in seen: seen.add(r); stack.append(r)
            elif b[r] == 0: libs.add(r)
    return seen, libs
def play(b, p, c):
    b[p] = c; captured = []
    for r in nb(p):
        if b[r] == 3 - c:
            g, libs = group(b, r)
            if not libs:
                for q in g: b[q] = 0
                captured.append(g)
    return captured
def eyes(b, g, c):
    """Empty regions bordered only by color c, at least one of whose borders is in g (small regions only)."""
    seen = set(); n = 0
    for p in g:
        for e in nb(p):
            if b[e] != 0 or e in seen: continue
            region = {e}; stack = [e]; ok = True
            while stack:
                q = stack.pop()
                for r in nb(q):
                    if b[r] == 0 and r not in region: region.add(r); stack.append(r)
                    elif b[r] == 3 - c: ok = False
            seen |= region
            if ok and len(region) <= 6: n += 1
    return n
vx = lambda p: f"{L[p % N]}{N - p // N}"
rows = []
for f in sorted(d.glob("*.sgf")):
    t = f.read_text(errors="replace")
    pb = re.search(r"PB\[([^\]]*)\]", t).group(1).strip(); pw = re.search(r"PW\[([^\]]*)\]", t).group(1).strip()
    res = re.search(r"RE\[([^\]]*)\]", t).group(1).strip()
    me = 1 if pb == bot else 2; opp = pw if me == 1 else pb
    won = res[:1] == ("B" if me == 1 else "W")
    b = [0] * (N * N); hist = []; wr = {}; captures = []
    for k, m in enumerate(NODE.finditer(t)):
        c = 1 if m.group(1) == "B" else 2; s = m.group(2)
        cc = re.search(r"CC\[((?:[^\]\\]|\\.)*)\]", m.group(3))
        if c == me and cc:
            try: wr[k] = json.loads(cc.group(1).replace("\\]", "]")).get("winrate")
            except Exception: pass
        hist.append(list(b))
        if s:
            p = (ord(s[1]) - 97) * N + (ord(s[0]) - 97)
            for g in play(b, p, c):
                if c != me: captures.append((len(g), k, g))
    n_moves = len(hist)
    if not captures:
        rows.append(dict(file=f.name, opp=opp, me="B" if me == 1 else "W", res=res, won=won, moves=n_moves)); continue
    size, k, g = max(captures, key=lambda x: x[0])
    # The group as it stood 12 moves earlier (the stones of g still present then).
    k0 = max(0, k - 12); b0 = hist[k0]
    start = next((p for p in g if b0[p] == me), None)
    info = {}
    if start is not None:
        g0, libs0 = group(b0, start)
        adj = {r for p in g0 for r in nb(p) if b0[r] == 3 - me}
        opp_libs = min((len(group(b0, r)[1]) for r in adj), default=None)
        info = dict(libs_before=len(libs0), eyes_before=eyes(b0, g0, me), adj_opp_min_libs=opp_libs, size_before=len(g0))
    before = [v for kk, v in wr.items() if k - 40 <= kk < k - 10 and v is not None]
    after = [v for kk, v in wr.items() if k < kk <= k + 20 and v is not None]
    rows.append(dict(file=f.name, opp=opp, me="B" if me == 1 else "W", res=res, won=won, moves=n_moves,
                     lost_group=size, fell_at=k + 1, at=vx(sorted(g)[0]), **info,
                     wr_before=round(sum(before) / len(before), 2) if before else None,
                     wr_after=round(sum(after) / len(after), 2) if after else None))
for r in rows: print(json.dumps(r))
