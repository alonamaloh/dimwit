"""Runs the 19x19 capturing-race collection (bench.json, from build.py) with each network at 2, 400 and 4,000 visits,
(K=0, exploration 3.5, T 1.4, 2% uniform, komi 7.5; early stopping off). One JSON line per position.
  run.py OUT NAME=WEIGHTS [NAME=WEIGHTS ...] [--limit N] [--visits 2,400,4000]"""
import json, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
args = sys.argv[1:]
def opt(k, d):
    if k in args: i = args.index(k); v = args[i + 1]; del args[i:i + 2]; return v
    return d
limit = int(opt("--limit", 0)); visits = [int(v) for v in opt("--visits", "2,400,4000").split(",")]
out = Path(args[0]); nets = [a.split("=", 1) for a in args[1:]]
bench = json.loads((ROOT / "runs/ld_bench19/bench.json").read_text())
tests = [(k, x) for k, v in bench.items() for x in v]
if limit: tests = tests[:limit]
A = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"; LET = "ABCDEFGHJKLMNOPQRST"
assert not out.exists(), "the output file exists"
begin = time.time()
with out.open("w") as f:
    for net, weights in nets:
        for v in visits:
            cmd = [str(ROOT / "build-ld/gtp"), "--weights", weights, "--size", "19", "--komi", "7.5", "--seed", "1", "--visits", str(v),
                   "--early-stop", "0", "--send-analysis", "1", "--quiet", "1", "--policy-temperature", "1.4", "--uniform-prior", "0.02",
                   "--win-weight", "0", "--exploration", "3.5"]
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=ROOT)
            def ask(line):
                p.stdin.write(line + "\n"); p.stdin.flush(); got = []
                while True:
                    s = p.stdout.readline()
                    if not s: raise RuntimeError(f"the engine stopped at: {line}")
                    if s.strip() == "":
                        if got: break
                        continue
                    got.append(s.rstrip("\n"))
                if not got[0].startswith("="): raise RuntimeError(f"{line}: {got}")
                return got
            start = time.time()
            for kind, x in tests:
                ask("clear_board"); ask("komi 7.5")
                for c, m in x["moves"]: ask(f"play {c.lower()} {m}")
                reply = ask(f"cgos-genmove_analyze {x['side'].lower()}")
                a = json.loads(next(s for s in reply if s.startswith("{"))); own = [A.index(ch) / 31 - 1 for ch in a["ownership"]]
                res = []
                for ch in x["chains"]:
                    o = sum(own[(19 - int(q[1:])) * 19 + LET.index(q[0])] for q in ch["stones"]) / len(ch["stones"])
                    res.append(dict(alive=round(o * (1 if ch["color"] == x["side"] else -1), 3), outcome=ch["outcome"], key=ch["key"], n=len(ch["stones"])))
                f.write(json.dumps(dict(net=net, visits=v, got=a["visits"], kind=kind, game=x["game"], gen=x["gen"], move=x["move"],
                                        score=a["score"], chains=res)) + "\n"); f.flush()
            p.stdin.write("quit\n"); p.stdin.flush(); p.wait(30)
            print(f"{net} {v} visits: {len(tests)} positions in {time.time() - start:.1f} s", flush=True)
print(f"finished in {(time.time() - begin) / 60:.1f} min", flush=True)
