"""Replays CGOS games with --resign-settled 1 (800 visits a move from the second half on) and reports the first move
where the engine would resign. Lost games should resign near the end; won games never.
  resign_replay.py SIZE BOT NET KOMI [COUNT]"""
import glob, re, subprocess, sys
from pathlib import Path
size, bot, net, komi = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
count = int(sys.argv[5]) if len(sys.argv) > 5 else 6
n = int(size.split("x")[0])
NODE = re.compile(r";([BW])\[([a-z]{0,2})\]")
L = "ABCDEFGHJKLMNOPQRST"
vertex = lambda c: "pass" if not c else f"{L[ord(c[0])-97]}{n-(ord(c[1])-97)}"
def first_resign(f):
    t = Path(f).read_text(errors="replace")
    me = "B" if re.search(r"PB\[([^\]]*)\]", t).group(1).strip() == bot else "W"
    mv = [(c, vertex(m)) for c, m in NODE.findall(t)]
    p = subprocess.Popen(["build-next/gtp", "--weights", net, "--size", str(n), "--komi", komi, "--win-weight", "20",
                          "--visits", "800", "--quiet", "1", "--resign-settled", "1", "--policy-temperature", "1.4",
                          "--uniform-prior", "0.02"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    def ask(c):
        p.stdin.write(c + "\n"); p.stdin.flush(); out = []
        while True:
            l = p.stdout.readline()
            if not l: return out
            if l.strip() == "" and out: return out
            if l.strip(): out.append(l.strip())
    ask(f"boardsize {n}"); ask(f"komi {komi}")
    found = None
    for i, (c, m) in enumerate(mv):
        if c == me and i >= len(mv) // 2 and "resign" in (ask(f"reg_genmove {c.lower()}") or [""])[0]:
            found = i + 1; break
        ask(f"play {c.lower()} {m}")
    p.stdin.write("quit\n"); p.stdin.flush(); p.wait()
    return me, len(mv), found
lost, won = [], []
for f in sorted(glob.glob(f"runs/cgos/{size}/{bot}/*.sgf")):
    t = Path(f).read_text(errors="replace")
    res = re.search(r"RE\[([^\]]*)\]", t).group(1).strip()
    me = "B" if re.search(r"PB\[([^\]]*)\]", t).group(1).strip() == bot else "W"
    if res and res[0] in "BW" and "Resign" not in res and "Time" not in res:
        (lost if res[0] != me else won).append((f, res))
for f, res in lost[:count] + won[:count // 2 + 1]:
    me, total, found = first_resign(f)
    kind = "lost" if res[0] != me else "won"
    print(f"{Path(f).name} {kind} {res}: {total} moves, resigns at {found}", flush=True)
