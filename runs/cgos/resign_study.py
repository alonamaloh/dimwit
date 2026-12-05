"""Would a resignation rule have cost us any CGOS game? For each of our games (runs/cgos/{9x9,13x13}/<bot>/*.sgf):
our win rates on our own moves (the CC analysis), the result from our side. A rule 'resign after N of our moves in a
row below P' fires at the first such run; it is wrong if we then won or drew the game."""
import json, re, sys
from pathlib import Path
from collections import defaultdict
ROOT = Path(__file__).resolve().parents[2]
NODE = re.compile(r";([BW])\[([a-z]{0,2})\]((?:[A-Z]+\[(?:[^\]\\]|\\.)*\])*)")
games = []
for size in ("9x9", "13x13"):
    for bot_dir in sorted((ROOT / "runs/cgos" / size).iterdir()):
        bot = bot_dir.name
        for f in sorted(bot_dir.glob("*.sgf")):
            t = f.read_text(errors="replace")
            pb = re.search(r"PB\[([^\]]*)\]", t).group(1).strip(); pw = re.search(r"PW\[([^\]]*)\]", t).group(1).strip()
            if bot not in (pb, pw): continue
            me = "B" if pb == bot else "W"
            re_ = re.search(r"RE\[([^\]]*)\]", t).group(1).strip()
            won = None if not re_ or re_[0] not in "BW" else re_[0] == me
            draw = re_.startswith("0") or re_.lower().startswith("draw")
            wr, moves = [], 0
            for m in NODE.finditer(t):
                moves += 1
                if m.group(1) != me: continue
                cc = re.search(r"CC\[((?:[^\]\\]|\\.)*)\]", m.group(3))
                w = None
                if cc:
                    try: w = json.loads(cc.group(1).replace("\\]", "]")).get("winrate")
                    except Exception: w = None
                wr.append((moves, w))
            games.append(dict(size=size, bot=bot, file=f.name, me=me, result=re_, won=won, draw=draw, wr=wr, moves=moves))
print(f"{len(games)} games; with win rates: {sum(any(w is not None for _, w in g['wr']) for g in games)}")
for size in ("9x9", "13x13"):
    G = [g for g in games if g["size"] == size and any(w is not None for _, w in g["wr"])]
    lost = sum(1 for g in G if g["won"] is False)
    print(f"\n{size}: {len(G)} games with win rates ({lost} lost, {sum(1 for g in G if g['won'])} won, "
          f"{sum(1 for g in G if g['draw'])} drawn)")
    print("  rule (N moves < P)   fires   wrongly (won/drew after)   moves saved (mean of right firings)")
    for P in (0.005, 0.01, 0.02, 0.05):
        for N in (1, 3, 5, 10):
            fired = wrong = 0; saved = []; bad = []
            for g in G:
                run = 0
                for at, w in g["wr"]:
                    run = run + 1 if (w is not None and w < P) else 0
                    if run >= N:
                        fired += 1
                        if g["won"] or g["draw"]: wrong += 1; bad.append(f"{g['bot']}/{g['file']}({g['result']})")
                        else: saved.append(g["moves"] - at)
                        break
            ms = sum(saved) / len(saved) if saved else 0
            print(f"  N={N:2d} P={P:<5}        {fired:4d}    {wrong:3d} {' '.join(bad[:3])}{' ...' if len(bad) > 3 else ''}"
                  f"{'':4s}{ms:6.1f}")
