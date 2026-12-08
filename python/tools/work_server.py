#!/usr/bin/env python3
"""Hands self-play and match jobs to workers on other machines and collects their results (stdlib only).

A client (the ladder) posts TASKS as files in WORK/tasks; the server cuts them into JOBS for workers
(python/tools/selfplay_worker.py), which play each job on their own GPU and upload what it produced.

  selfplay task: open-ended. Every job plays as many games as the worker chooses (up to a game-id range of its own)
                 with the task's network and settings; finished jobs wait in WORK/ready/<task>/ for the client.
  match task:    a fixed number of chunks, each PAIRS pairs of games between two networks with its own seed
                 (seed + chunk index). Chunks a worker abandons are handed out again after the task's timeout. Each
                 finished chunk's result.json waits in WORK/ready/<task>/<chunk>/, and WORK/tasks/<task>.state.json
                 says which chunks are done. Several chunks pool exactly: wins and draws add, and the means and
                 standard errors combine by their game counts (pool_matches below).

Match tasks come first, as the client waits for them. Among self-play tasks, one whose "target" (games per generation)
is not yet covered by its finished games plus the games being played comes first; then higher "priority", then the
least covered. So when one size has enough games waiting, workers get another size (the user's idea, 2026-12-08).

Task file (WORK/tasks/<name>.json, written atomically by the client):
  {"kind": "selfplay" | "match", "size": N, "generation": G, "priority": 0,
   "files": {"role": {"name": served file, "sha256": hex}},   # served from WORK/files
   "args": [...],         # program arguments; "{file:role}" stands for the local copy of that file
   # match only:
   "chunks": C, "pairs": P, "seed": S, "timeout": 3600,
   # self-play only, optional:
   "target": games the client takes per generation,
   "games_per_job": games in each job (else the worker's --games)}
The worker adds its own thread settings, and for self-play the game count, seed, output paths and game-id offset; for
a match the --pairs, --seed and --json of its chunk come with the job.

Every request needs the shared token (header X-Token; the file WORK/token, made on first start, never committed).

    python3 python/tools/work_server.py --work runs/mixed/work --port 8790
"""
import argparse
import json
import math
import os
import re
import secrets
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

FIRST_OFFSET = 1 << 24  # Local games number from 0; remote ranges start far above.
RANGE = 1 << 16  # Game ids per self-play job, so a job may play at most this many games.
NAME = re.compile(r"^[A-Za-z0-9_.-]{1,120}$")
UPLOAD = re.compile(r"^(selfplay-[0-9]+-[0-9]+\.gosp|stats\.json|result\.json)$")
MAX_UPLOAD = 1 << 31


def write_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value))
    os.replace(tmp, path)


def pool_matches(results):
    """One match result from several chunks' match --json results (same networks and settings, distinct seeds)."""
    games = sum(r["games"] for r in results)
    if games == 0:
        return None
    mean = sum(r["games"] * r["mean_margin_a"] for r in results) / games
    se = math.sqrt(sum((r["games"] * r["standard_error"]) ** 2 for r in results)) / games
    wins_a, wins_b, draws = (sum(r[k] for r in results) for k in ("wins_a", "wins_b", "draws"))
    rate = (wins_a + draws / 2) / games
    return {"games": games, "mean_margin_a": mean, "standard_error": se, "wins_a": wins_a, "wins_b": wins_b,
            "draws": draws, "capped": sum(r.get("capped", 0) for r in results), "win_rate_a": rate,
            "win_rate_error": math.sqrt(rate * (1 - rate) / games),
            "mean_moves": sum(r["games"] * r.get("mean_moves", 0) for r in results) / games,
            "seconds": sum(r.get("seconds", 0) for r in results), "chunks": len(results)}


class Work:
    def __init__(self, root):
        self.root = Path(root)
        for d in ("files", "tasks", "jobs", "incoming", "ready"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        token = self.root / "token"
        if not token.exists():
            token.write_text(secrets.token_hex(16) + "\n")
            token.chmod(0o600)
        self.token = token.read_text().strip()
        self.lock = threading.Lock()
        self.playing = {}  # Self-play job id -> (task, games, issued): games handed out and not yet finished.

    def backlog(self, task):
        """Games of a self-play task finished and waiting, plus those being played (jobs older than 3 hours are
        taken as abandoned)."""
        games = 0
        for stats in self.root.glob(f"ready/{task}/*/stats.json"):
            try:
                games += json.loads(stats.read_text())["games"]
            except (OSError, ValueError, KeyError):
                pass
        now = time.time()
        for job_id, (name, count, issued) in list(self.playing.items()):
            if now - issued > 3 * 3600:
                del self.playing[job_id]
            elif name == task:
                games += count
        return games

    def next_offset(self):
        path = self.root / "state.json"
        state = json.loads(path.read_text()) if path.exists() else {"next_offset": FIRST_OFFSET}
        offset = state["next_offset"]
        if offset + RANGE > 1 << 32:
            offset = FIRST_OFFSET  # Wrapped: ids repeat only across distant generations, which never mix.
        state["next_offset"] = offset + RANGE
        write_json(path, state)
        return offset

    def tasks(self, sizes, kinds):
        out = []
        for path in self.root.glob("tasks/*.json"):
            if path.name.endswith(".state.json"):
                continue
            try:
                task = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if (sizes and task["size"] not in sizes) or (kinds and task["kind"] not in kinds):
                continue
            task["task"] = path.stem
            task["mtime"] = path.stat().st_mtime
            out.append(task)
        for t in out:
            target = t.get("target") if t["kind"] == "selfplay" else None
            t["covered"] = self.backlog(t["task"]) / target if target else 0.0
        # Matches first (the client waits for them), then self-play short of its target, then by priority, then the
        # least covered, then the oldest.
        out.sort(key=lambda t: (t["kind"] != "match", t["covered"] >= 1, -t.get("priority", 0), t["covered"],
                                t["mtime"]))
        return out

    def free_chunk(self, task):
        """The first chunk of a match task neither done nor handed out within its timeout, claimed; None if none."""
        path = self.root / "tasks" / f"{task['task']}.state.json"
        state = json.loads(path.read_text()) if path.exists() else {}
        now = time.time()
        for k in range(task["chunks"]):
            chunk = state.get(str(k))
            if chunk and (chunk.get("done") or now - chunk["issued"] < task.get("timeout", 3600)):
                continue
            state[str(k)] = {"issued": now, "done": False}
            write_json(path, state)
            return k
        return None

    def new_job(self, worker, sizes, kinds, games=400):
        with self.lock:
            for task in self.tasks(sizes, kinds):
                job = {k: task[k] for k in ("task", "kind", "size", "generation", "files", "args") if k in task}
                job_id = f"{int(time.time())}-{secrets.token_hex(4)}"
                job.update({"id": job_id, "worker": worker, "issued": time.strftime("%Y-%m-%d %H:%M:%S")})
                if task["kind"] == "selfplay":
                    count = min(int(task.get("games_per_job") or games), RANGE)
                    job.update({"game_id_offset": self.next_offset(), "max_games": RANGE, "games": count})
                    self.playing[job_id] = (task["task"], count, time.time())
                elif task["kind"] == "match":
                    k = self.free_chunk(task)
                    if k is None:
                        continue
                    job.update({"chunk": k, "args": [*task["args"], "--pairs", str(task["pairs"]),
                                                     "--seed", str(task["seed"] + k)]})
                else:
                    continue
                write_json(self.root / "jobs" / f"{job_id}.json", job)
                return job
        return None

    def job(self, job_id):
        path = self.root / "jobs" / f"{job_id}.json"
        return json.loads(path.read_text()) if NAME.match(job_id) and path.exists() else None

    def finish(self, job):
        """Moves an uploaded job to WORK/ready; for a match chunk, also marks it done. An error message, or None."""
        incoming = self.root / "incoming" / job["id"]
        if job["kind"] == "selfplay":
            if not (incoming / "stats.json").exists() or not list(incoming.glob("*.gosp")):
                return "upload the games and stats.json first"
            name = job["id"]
        else:
            if not (incoming / "result.json").exists():
                return "upload result.json first"
            name = f"chunk{job['chunk']:05d}"
        write_json(incoming / "job.json", job)
        self.playing.pop(job["id"], None)
        ready = self.root / "ready" / job["task"]
        ready.mkdir(parents=True, exist_ok=True)
        with self.lock:
            if (ready / name).exists():
                shutil.rmtree(incoming)  # A chunk handed out again and finished twice: keep the first.
                return None
            os.replace(incoming, ready / name)
            if job["kind"] == "match":
                path = self.root / "tasks" / f"{job['task']}.state.json"
                state = json.loads(path.read_text()) if path.exists() else {}
                state[str(job["chunk"])] = {"issued": state.get(str(job["chunk"]), {}).get("issued", 0), "done": True}
                write_json(path, state)
        return None


class Handler(BaseHTTPRequestHandler):
    work: Work = None

    def log_message(self, fmt, *args):
        print(f"{time.strftime('%H:%M:%S')} {self.client_address[0]} {fmt % args}", flush=True)

    def reply(self, code, body=b"", kind="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def allowed(self):
        if secrets.compare_digest(self.headers.get("X-Token", ""), self.work.token):
            return True
        self.reply(403, {"error": "bad token"})
        return False

    def do_GET(self):
        if not self.allowed():
            return
        url = urlparse(self.path)
        parts = url.path.strip("/").split("/")
        if parts == ["job"]:
            q = parse_qs(url.query)
            worker = q.get("worker", [""])[0]
            sizes = [int(v) for v in q.get("sizes", [""])[0].split(",") if v.isdigit()]
            kinds = [v for v in q.get("kinds", [""])[0].split(",") if v]
            games = q.get("games", ["400"])[0]  # The worker's games per self-play job (older workers: 400).
            if not NAME.match(worker):
                return self.reply(400, {"error": "worker name required"})
            job = self.work.new_job(worker, sizes, kinds, int(games) if games.isdigit() else 400)
            return self.reply(200, job) if job else self.reply(404, {"error": "no job"})
        if len(parts) == 2 and parts[0] == "file" and NAME.match(parts[1]):
            path = self.work.root / "files" / parts[1]
            if not path.is_file():
                return self.reply(404, {"error": "no such file"})
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(path.stat().st_size))
            self.end_headers()
            with open(path, "rb") as f:
                shutil.copyfileobj(f, self.wfile)
            return
        self.reply(404, {"error": "unknown path"})

    def do_POST(self):
        if not self.allowed():
            return
        parts = urlparse(self.path).path.strip("/").split("/")
        job = self.work.job(parts[1]) if len(parts) >= 2 else None
        if job is None:
            return self.reply(404, {"error": "unknown job"})
        incoming = self.work.root / "incoming" / job["id"]
        if parts[0] == "upload" and len(parts) == 3 and UPLOAD.match(parts[2]):
            length = int(self.headers.get("Content-Length", "-1"))
            if not 0 <= length <= MAX_UPLOAD:
                return self.reply(400, {"error": "bad length"})
            incoming.mkdir(parents=True, exist_ok=True)
            tmp = incoming / (parts[2] + ".part")
            with open(tmp, "wb") as f:
                left = length
                while left > 0:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        return self.reply(400, {"error": "short upload"})
                    f.write(chunk)
                    left -= len(chunk)
            os.replace(tmp, incoming / parts[2])
            return self.reply(200, {"ok": True})
        if parts[0] == "done" and len(parts) == 2:
            error = self.work.finish(job)
            if error:
                return self.reply(400, {"error": error})
            print(f"{time.strftime('%H:%M:%S')} job {job['id']} done: {job['worker']}, {job['task']}"
                  f"{' chunk %d' % job['chunk'] if 'chunk' in job else ''}", flush=True)
            return self.reply(200, {"ok": True})
        self.reply(404, {"error": "unknown path"})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=Path, default=Path("runs/mixed/work"))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8790)
    args = parser.parse_args()
    Handler.work = Work(args.work)
    print(f"serving {args.work} on {args.host}:{args.port}; token in {args.work / 'token'}", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
