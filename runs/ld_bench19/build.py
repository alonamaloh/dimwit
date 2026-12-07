"""A 19x19 capturing-race collection from CGOS games (the user, 2026-12-07, after dimwit-19-69's losses turned on
misread races). Rules, set before any network is run on it:
 - Games: CGOS 19x19, November 2026 (the monthly archive), both players rated 3500 or more, 100+ moves, a result
   (not a timeout or forfeit), replayed and checked move by move.
 - A RACE at a position: a chain of 8+ stones with at most one eye region (an empty region of up to 6 points bordered
   only by its color) and at most 6 liberties, next to an opponent chain of 4+ stones with at most 4 liberties.
   (Tightened before any network ran: without the liberty and size limits, safe groups next to a small chain
   counted as won races, 1,150 of them against 119 lost.)
 - LOST: a race whose chain is captured; the position is 12 moves before the capture. WON: a race at a position
   where the opponent chain is captured within the next 30 moves and the chain is still on the board 30 moves after
   that (or at the end); the position is 12 moves before the opponent chain's capture.
 - At most one LOST and one WON per game (the earliest), so positions are from independent games. The key chain is
   the race's chain; its fate is "captured" (LOST) or "survived" (WON).
 - Kept: up to 150 of each, chosen at random (seed 1); the collection is written to bench.json in the layout of
   runs/ld_bench (moves, side to move, chains with stones, color, outcome, key).
  build.py ARCHIVE_DIR"""
import json, random, re, sys
from pathlib import Path
N = 19; L = "ABCDEFGHJKLMNOPQRST"
NODE = re.compile(r";([BW])\[([a-z]{0,2})\]")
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
    if b[p]: return None
    b[p] = c; captured = []
    for r in nb(p):
        if b[r] == 3 - c:
            g, libs = group(b, r)
            if not libs:
                for q in g: b[q] = 0
                captured.append(frozenset(g))
    if not group(b, p)[1]: return None  # Suicide: not allowed on CGOS.
    return captured
def eye_regions(b, g, c):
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
def race_at(b, g, c):
    """g's chain is in a race at board b: <= 1 eye, <= 6 liberties, and an adjacent opponent chain of 4+ stones with
    <= 4 liberties."""
    if len(g) < 8 or eye_regions(b, g, c) > 1: return False
    if len(group(b, next(iter(g)))[1]) > 6: return False
    for r in {r for q in g for r in nb(q) if b[r] == 3 - c}:
        og, olibs = group(b, r)
        if len(og) >= 4 and len(olibs) <= 4: return True
    return False
vx = lambda p: f"{L[p % N]}{N - p // N}"
def rating(t, tag):
    m = re.search(tag + r"\[(\d+)", t); return int(m.group(1)) if m else 0
lost, won = [], []
files = sorted(Path(sys.argv[1]).rglob("*.sgf"))
for f in files:
    t = f.read_text(errors="replace")
    if re.search(r"SZ\[(\d+)\]", t).group(1) != "19": continue
    if min(rating(t, "WR"), rating(t, "BR")) < 3500: continue
    res = (re.search(r"RE\[([^\]]*)\]", t) or [None, ""])[1].strip()
    if not res or "Time" in res or "Forfeit" in res or "Illegal" in res: continue
    moves = [(c, s) for c, s in NODE.findall(t)]
    if len(moves) < 100: continue
    b = [0] * (N * N); boards = []; caps = []; ok = True
    for k, (c, s) in enumerate(moves):
        boards.append(list(b))
        if not s: continue
        p = (ord(s[1]) - 97) * N + (ord(s[0]) - 97)
        r = play(b, p, 1 if c == "B" else 2)
        if r is None: ok = False; break
        for g in r: caps.append((k, g, 2 if c == "B" else 1))  # Captured chain's color.
    if not ok: continue
    final = b
    vertex_moves = [[c, "pass" if not s else vx((ord(s[1]) - 97) * N + (ord(s[0]) - 97))] for c, s in moves]
    def entry(kind, k0, chain, color, outcome):
        return dict(kind=kind, game=f.stem, gen=0, move=k0, side=moves[k0][0] if k0 < len(moves) else "B",
                    moves=vertex_moves[:k0],
                    chains=[dict(stones=[vx(q) for q in sorted(chain)], color="B" if color == 1 else "W",
                                 outcome=outcome, key=True)])
    got_lost = got_won = False
    for k, g, color in caps:
        k0 = k - 12
        if k0 < 20: continue
        b0 = boards[k0]
        if not got_lost and len(g) >= 8:
            start = next((q for q in g if b0[q] == color), None)
            if start is not None:
                g0, _ = group(b0, start)
                if race_at(b0, g0, color):
                    lost.append(entry("race_lost", k0, g0, color, "captured")); got_lost = True
        if not got_won:
            # The opponent of the captured chain: did one of its chains of 8+ stones next to g win a race?
            winner = 3 - color
            adj = {r for q in g if b0[q] == color for r in nb(q) if b0[r] == winner}
            for r in adj:
                gw, _ = group(b0, r)
                if len(gw) < 8 or not race_at(b0, gw, winner): continue
                later = boards[min(k + 30, len(boards) - 1)] if k + 30 < len(boards) else final
                if all(later[q] == winner for q in gw):
                    won.append(entry("race_won", k0, gw, winner, "survived")); got_won = True; break
rng = random.Random(1)
rng.shuffle(lost); rng.shuffle(won)
bench = {"race_lost": lost[:150], "race_won": won[:150]}
Path(__file__).with_name("bench.json").write_text(json.dumps(bench))
print(f"{len(files)} files; races lost {len(lost)}, won {len(won)}; kept {len(bench['race_lost'])} + {len(bench['race_won'])}")
