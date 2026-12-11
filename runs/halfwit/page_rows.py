#!/usr/bin/env python3
"""Halfwit's generation rows for the progress page (collection data/halfwit/generations of https://claude.ai/artifact/8uEcAi7ZAcJHbMYFEH9J8L), from runs/halfwit/metrics.jsonl.
Writes batch files of {op, collection, doc_id, data} to the directory given (default ./rows_halfwit).
Run with the project's .venv python: a 10-generation check's wins are read from its games (numpy, gonet).

  /home/alvaro/claude/go/.venv/bin/python page_rows.py OUT"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "python"))
from gonet.data import read_file  # noqa: E402

KOMI = 7.5  # Self-play has no komi (score objective); wins are counted at CGOS's komi.


def check_score(generation, games):
    """The newest network's score (wins + half the draws, at KOMI) in a check: the generation's first `games` local
    games (chunks local00, local01, ...; network A plays Black in even game ids; all of them reproduce the recorded
    margin). Only games from the empty board (move 0, Black to move) or the 5 random moves (move 5, White to move)
    count, not those from start positions (branched; Black to move after their stones), at the user's word
    (2026-12-11). Returns {"score", "games": counted games, "all_games"}."""
    cache = HERE / "check_wins.json"
    known = json.loads(cache.read_text()) if cache.exists() else {}
    if known.get(str(generation), {}).get("version") == 2:
        return known[str(generation)]
    folder = HERE / "data19" / f"gen_{generation:05d}"
    first = {}
    chunks = sorted({f.name.split("-")[0] for f in folder.glob("local*.gosp")})
    for chunk in chunks:
        if len(first) >= games:
            break
        for f in sorted(folder.glob(f"{chunk}-*.gosp")):
            d = read_file(f)[1]
            for r in d:
                g = int(r["game_id"])
                if g not in first or r["move_number"] < first[g]["move_number"]:
                    first[g] = r
    score, counted = 0.0, 0
    for g, r in first.items():
        if not ((r["move_number"] == 0 and r["to_move"] == 1) or (r["move_number"] == 5 and r["to_move"] == 2)):
            continue
        counted += 1
        own = int(r["ownership"].astype(int).sum())
        black = (own if r["to_move"] == 1 else -own) - KOMI
        a = black if g % 2 == 0 else -black
        score += 1.0 if a > 0 else 0.5 if a == 0 else 0.0
    result = {"score": score, "games": counted, "all_games": len(first), "version": 2}
    known[str(generation)] = result
    cache.write_text(json.dumps(known))
    return result

out = Path(sys.argv[1] if len(sys.argv) > 1 else "rows_halfwit")
out.mkdir(parents=True, exist_ok=True)
docs = []
for line in open(HERE / "metrics.jsonl"):
    m = json.loads(line)
    s = m["sizes"]["19"]
    v = s.get("vs_previous") or {}
    remote = s.get("remote") or {}
    row = {"generation": m["generation"], "minutes": round(m["minutes"], 1),
           "games19": s["selfplay"]["games"], "remote_games": remote.get("games"), "local_games": remote.get("local_games"),
           "rows19": s["new_rows"], "kl19": round(s["holdout"]["policy_kl"], 4), "own19": round(s["holdout"]["ownership_ce"], 4),
           "vs_margin": round(v["margin"], 3) if v else None, "vs_se": round(v["se"], 3) if v else None,
           "vs_games": v.get("games") if v else None}
    c = s.get("check")  # The 10-generation check (self-play, newest vs check_every generations earlier).
    if c:
        row.update(check_from=c["from_generation"], check_margin=round(c["margin"], 3), check_se=round(c["se"], 3),
                   check_games=c["games"])
        w = check_score(m["generation"], c["games"])
        if w["all_games"] == c["games"]:
            row.update(check_score=w["score"], check_score_games=w["games"], check_komi=KOMI)
    docs.append({"op": "set", "collection": "data/halfwit/generations", "doc_id": f"h{m['generation']:05d}", "data": row})
(out / "batch0.json").write_text(json.dumps(docs))
print(len(docs), "rows")
