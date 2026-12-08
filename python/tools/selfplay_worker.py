#!/usr/bin/env python3
"""Plays jobs from the ladder's work server (python/tools/work_server.py) on this machine's GPU (stdlib only).

Jobs are self-play games or chunks of matches between two networks (gates and checks). Build the engine first
(deploy/worker/README.md), then:

    python3 python/tools/selfplay_worker.py --server http://HOST:8790 --token-file TOKEN_FILE

Touch the file named by --stop-file (default: STOP_WORKER in this checkout's top directory) to stop after the current
job, e.g. before a CGOS bot plays on this machine; Ctrl-C stops at once and drops the unfinished job (the server hands
an abandoned match chunk out again).
"""
import argparse
import hashlib
import json
import random
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def request(args, path, data=None, timeout=600):
    req = urllib.request.Request(args.server.rstrip("/") + path, data=data, method="POST" if data is not None else "GET",
                                 headers={"X-Token": args.token})
    return urllib.request.urlopen(req, timeout=timeout)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(args, spec):
    """The local copy of a served file {"name", "sha256"}, downloaded unless the cache holds it."""
    path = args.cache / spec["name"]
    if path.exists() and (spec.get("sha256") is None or file_hash(path) == spec["sha256"]):
        return path
    tmp = path.with_name(path.name + ".part")
    with request(args, f"/file/{spec['name']}") as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    if spec.get("sha256") is not None and file_hash(tmp) != spec["sha256"]:
        raise RuntimeError(f"{spec['name']}: hash mismatch")
    tmp.replace(path)
    return path


def play(args, job, out):
    files = {role: fetch(args, spec) for role, spec in job["files"].items()}
    cmd_args = []
    for a in job["args"]:
        if a.startswith("{file:") and a.endswith("}"):
            a = str(files[a[6:-1]])
        cmd_args.append(a)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    threads = ["--workers", str(args.workers), "--batch", str(args.batch)]
    if job["kind"] == "selfplay":
        games = min(job.get("games", args.games), job["max_games"])  # The server decides when it says.
        cmd = [str(args.engine_dir / "selfplay"), "--out", str(out / "games"), "--size", str(job["size"]),
               "--games", str(games), *threads, "--seed", str(random.getrandbits(40)), "--stats", str(out / "stats.json"),
               "--game-id-offset", str(job["game_id_offset"]), *cmd_args]
        what = f"{games} games"
    elif job["kind"] == "match":
        cmd = [str(args.engine_dir / "match"), "--size", str(job["size"]), *threads, *cmd_args,
               "--json", str(out / "result.json")]
        what = f"match chunk {job['chunk']}"
    else:
        raise RuntimeError(f"unknown job kind {job['kind']}")
    print(f"{time.strftime('%H:%M:%S')} job {job['id']} ({job['task']}): size {job['size']}, {what}", flush=True)
    started = time.time()
    with open(args.log, "a") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    uploads = (sorted((out / "games").glob("*.gosp")) + [out / "stats.json"] if job["kind"] == "selfplay"
               else [out / "result.json"])
    for f in uploads:
        with open(f, "rb") as body:
            request(args, f"/upload/{job['id']}/{f.name}", data=body.read()).read()
    request(args, f"/done/{job['id']}", data=b"").read()
    print(f"{time.strftime('%H:%M:%S')} job {job['id']} uploaded after {(time.time() - started) / 60:.1f} min",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", required=True)
    parser.add_argument("--token", help="the server's runs/mixed/work/token (or --token-file)")
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--sizes", default="", help="only jobs for these board sizes, e.g. 19 (default: any; the server "
                        "decides what's needed, so leave it out unless a machine can't play some size)")
    parser.add_argument("--kinds", default="", help="only these job kinds: selfplay, match (default: any)")
    parser.add_argument("--games", type=int, default=400, help="games per self-play job when the server doesn't say")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--engine-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--name", default=socket.gethostname().split(".")[0])
    parser.add_argument("--cache", type=Path, default=ROOT / "worker_cache")
    parser.add_argument("--stop-file", type=Path, default=ROOT / "STOP_WORKER")
    parser.add_argument("--once", action="store_true", help="play one job and exit")
    args = parser.parse_args()
    if args.token_file:
        args.token = args.token_file.read_text().strip()
    if not args.token:
        sys.exit("--token or --token-file is required")
    args.cache.mkdir(parents=True, exist_ok=True)
    args.log = args.cache / "engine.log"
    query = f"/job?worker={args.name}&sizes={args.sizes}&kinds={args.kinds}&games={args.games}"
    while not args.stop_file.exists():
        try:
            with request(args, query) as r:
                job = json.loads(r.read())
            play(args, job, args.cache / "out")
        except urllib.error.HTTPError as e:
            if e.code != 404:
                print(f"{time.strftime('%H:%M:%S')} server: {e.code} {e.read().decode(errors='replace')[:200]}",
                      flush=True)
            time.sleep(30)
        except (urllib.error.URLError, OSError, RuntimeError, subprocess.CalledProcessError) as e:
            print(f"{time.strftime('%H:%M:%S')} error: {e}; retrying in 60 s", flush=True)
            time.sleep(60)
        if args.once:
            break
    if args.stop_file.exists():
        print(f"{time.strftime('%H:%M:%S')} {args.stop_file} exists: stopped", flush=True)


if __name__ == "__main__":
    main()
