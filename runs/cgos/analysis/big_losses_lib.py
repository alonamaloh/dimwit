"""Helpers (from big_losses.py). For one bot's CGOS games: result, the largest group of the bot's stones captured (stones, the move it fell, and,
some moves before, its liberties, its eyes, and the smallest liberty count of an adjacent opponent group: a
capturing race if that one was short too), and the bot's win rate around it.
  big_losses.py DIR BOT N"""
import json, re, sys
from pathlib import Path
N = 19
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
