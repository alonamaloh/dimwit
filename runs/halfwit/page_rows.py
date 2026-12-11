#!/usr/bin/env python3
"""Halfwit's generation rows for the progress page (collection data/halfwit/generations of https://claude.ai/artifact/8uEcAi7ZAcJHbMYFEH9J8L), from runs/halfwit/metrics.jsonl.
Writes batch files of {op, collection, doc_id, data} to the directory given (default ./rows_halfwit)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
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
    docs.append({"op": "set", "collection": "data/halfwit/generations", "doc_id": f"h{m['generation']:05d}", "data": row})
(out / "batch0.json").write_text(json.dumps(docs))
print(len(docs), "rows")
