"""For a CGOS game's largest win-rate drop (from collapse.py), our engine's view of the board before and after: the
points whose ownership moved most against the bot, and the bot's groups among them (size, liberties, eye regions,
adjacent opponent group's fewest liberties) as they stood before the drop.
  drop_regions.py SGF BOT NET MOVE_FROM MOVE_TO"""
import glob, json, re, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from big_losses_lib import NODE, nb, group, play, eyes  # noqa
N = 19; L = "ABCDEFGHJKLMNOPQRST"
sgf, bot, net, k1, k2 = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
t = Path(sgf).read_text(errors="replace")
me = 1 if re.search(r"PB\[([^\]]*)\]", t).group(1).strip() == bot else 2
mv = [(m.group(1), m.group(2)) for m in NODE.finditer(t)]
vx = lambda s: "pass" if not s else f"{L[ord(s[0]) - 97]}{N - (ord(s[1]) - 97)}"
def ownership_after(k):
    out = tempfile.mkdtemp()
    p = subprocess.Popen(["build-next/gtp", "--weights", net, "--size", "19", "--komi", "7.5", "--win-weight", "20",
                          "--visits", "3000", "--quiet", "1", "--analysis-dir", out, "--policy-temperature", "1.4",
                          "--uniform-prior", "0.02"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    def ask(c):
        p.stdin.write(c + "\n"); p.stdin.flush(); res = []
        while True:
            l = p.stdout.readline()
            if not l: return res
            if l.strip() == "" and res: return res
            if l.strip(): res.append(l.strip())
    ask("boardsize 19"); ask("komi 7.5")
    for c, s in mv[:k]: ask(f"play {c.lower()} {vx(s)}")
    nxt = "b" if (mv[k][0] if k < len(mv) else "B") == "B" else "w"
    ask(f"genmove {nxt}")
    p.stdin.write("quit\n"); p.stdin.flush(); p.wait()
    last = None
    for f in glob.glob(out + "/*"):
        for l in open(f):
            d = json.loads(l)
            if "ownership" in d and isinstance(d["ownership"], list): last = d
    return [v / 100 for v in last["ownership"]], last.get("win")
b = [0] * (N * N)
for k, (c, s) in enumerate(mv[:k1]):
    if s: play(b, (ord(s[1]) - 97) * N + (ord(s[0]) - 97), 1 if c == "B" else 2)
o1, w1 = ownership_after(k1); o2, w2 = ownership_after(k2)
sign = 1 if me == 1 else -1
moved = sorted(range(N * N), key=lambda p: sign * (o2[p] - o1[p]))  # Most against the bot first.
lost_pts = [p for p in moved if sign * (o2[p] - o1[p]) < -0.5]
seen = set(); groups = []
for p in lost_pts:
    if b[p] != me or p in seen: continue
    g, libs = group(b, p); seen |= g
    adj = {r for q in g for r in nb(q) if b[r] == 3 - me}
    groups.append(dict(size=len(g), at=f"{L[min(g) % N]}{N - min(g) // N}", libs=len(libs), eyes=eyes(b, g, me),
                       opp_min_libs=min((len(group(b, r)[1]) for r in adj), default=None),
                       own_before=round(sign * sum(o1[q] for q in g) / len(g), 2), own_after=round(sign * sum(o2[q] for q in g) / len(g), 2)))
print(json.dumps(dict(sgf=Path(sgf).name, win_black=(w1, w2), points_lost=len(lost_pts),
                      groups=sorted(groups, key=lambda x: -x["size"])[:4],
                      region=sorted({f"{L[p % N]}{N - p // N}" for p in lost_pts})[:30])))
