#!/usr/bin/env python3
"""Serves a local page for following games recorded with `gtp --analysis-dir DIR`.

It only reads the recorded files, so stopping it or closing the page cannot affect a game.
It accepts connections from this machine only, and needs nothing beyond the standard library.
To see it from another machine, put a proxy in front, such as `tailscale serve --bg 8765`, and name the
host the browser will use with --allow-host:

  python3 python/tools/watch.py --dir external/cgos-k20p/analysis
  python3 python/tools/watch.py --dir external/cgos-k20p/analysis --allow-host mybox.tailnet-name.ts.net
"""
import argparse
import json
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

WEB = Path(__file__).resolve().parents[2] / "web" / "watch"
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/watch.js": ("watch.js", "text/javascript; charset=utf-8"),
    "/watch.css": ("watch.css", "text/css; charset=utf-8"),
}
GAME_ID = re.compile(r"[A-Za-z0-9_-]{1,100}")
MAX_RESPONSE_BYTES = 8 << 20
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
                               "base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


def complete_records(data):
    """Parses the JSON lines in data. Returns them and the bytes they span."""
    end = data.rfind(b"\n") + 1
    records = []
    for line in data[:end].splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue  # A damaged line should not hide the rest of the game.
        if isinstance(record, dict):
            records.append(record)
    return records, end


class Library:
    """The recorded games in one directory, with summaries cached by file version."""

    def __init__(self, directory):
        self.directory = directory
        self.cache = {}

    def path(self, game_id):
        if not GAME_ID.fullmatch(game_id):
            return None
        path = self.directory / f"{game_id}.jsonl"
        return path if path.is_file() else None

    def summary(self, path):
        stat = path.stat()
        version = (stat.st_size, stat.st_mtime_ns)
        cached = self.cache.get(path.name)
        if cached and cached[0] == version:
            return cached[1]
        summary = {"id": path.stem, "started": "", "started_epoch": 0, "opponent": "", "opponent_rating": "", "size": 0,
                   "result": None, "moves": 0, "engine_color": None, "updated": stat.st_mtime}
        records, _ = complete_records(path.read_bytes())
        for record in records:
            kind = record.get("type")
            if kind == "game":
                for key in ("started", "started_epoch", "opponent", "opponent_rating", "size"):
                    summary[key] = record.get(key, summary[key])
            elif kind == "move":
                summary["moves"] = record.get("ply", summary["moves"])
            elif kind == "undo":
                summary["moves"] = record.get("ply", summary["moves"])
                summary["result"] = None
            elif kind == "result":
                summary["result"] = record.get("result")
            elif kind == "analysis" and record.get("kind") == "search" and summary["engine_color"] is None:
                summary["engine_color"] = record.get("to_move")
        self.cache[path.name] = (version, summary)
        return summary

    def games(self):
        if not self.directory.is_dir():
            return []
        games = []
        for path in self.directory.glob("*.jsonl"):
            try:
                games.append(self.summary(path))
            except OSError:
                continue
        # The epoch, because local times repeat when the clocks go back.
        games.sort(key=lambda game: (game["started_epoch"] or game["updated"], game["id"]), reverse=True)
        return games

    def read(self, game_id, offset):
        path = self.path(game_id)
        if path is None:
            return None
        with path.open("rb") as file:
            size = file.seek(0, 2)
            if offset > size:
                offset = 0  # The file was replaced: start again.
                reset = True
            else:
                reset = False
            file.seek(offset)
            data = file.read(MAX_RESPONSE_BYTES)
        records, used = complete_records(data)
        return {"records": records, "offset": offset + used, "more": offset + used < size and used > 0, "reset": reset}


def make_handler(library, allowed_hosts):
    class Handler(BaseHTTPRequestHandler):
        server_version = "watch"
        sys_version = ""

        def log_message(self, *_):
            pass

        def send_body(self, status, body, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for name, value in SECURITY_HEADERS.items():
                self.send_header(name, value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def send_json(self, value, status=HTTPStatus.OK):
            body = json.dumps(value, separators=(",", ":")).encode()
            self.send_body(status, body, "application/json")

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            # Refusing other Host names stops a web page from reaching this server by DNS rebinding.
            if self.headers.get("Host", "").lower() not in allowed_hosts:
                self.send_json({"error": "forbidden"}, HTTPStatus.FORBIDDEN)
                return
            url = urlsplit(self.path)
            try:
                if url.path in ASSETS:
                    name, content_type = ASSETS[url.path]
                    self.send_body(HTTPStatus.OK, (WEB / name).read_bytes(), content_type)
                elif url.path == "/api/games":
                    self.send_json({"games": library.games()})
                elif url.path == "/api/game":
                    query = parse_qs(url.query)
                    game_id = query.get("id", [""])[0]
                    offset = query.get("offset", ["0"])[0]
                    if not offset.isascii() or not offset.isdigit() or len(offset) > 15:
                        self.send_json({"error": "bad offset"}, HTTPStatus.BAD_REQUEST)
                        return
                    result = library.read(game_id, int(offset))
                    if result is None:
                        self.send_json({"error": "no such game"}, HTTPStatus.NOT_FOUND)
                    else:
                        self.send_json(result)
                else:
                    self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except OSError:
                self.send_json({"error": "could not read the game"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, required=True, help="the engine's --analysis-dir")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--allow-host", action="append", default=[], metavar="HOST",
                        help="also accept requests for this Host name, as a proxy in front such as tailscale serve "
                             "passes it on (add :PORT if the browser's address has one); may be repeated")
    args = parser.parse_args()
    hosts = {f"127.0.0.1:{args.port}", f"localhost:{args.port}"}
    hosts.update(host.lower() for host in args.allow_host)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(Library(args.dir.resolve()), hosts))
    server.daemon_threads = True
    print(f"Watching {args.dir.resolve()}\nOpen http://127.0.0.1:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
