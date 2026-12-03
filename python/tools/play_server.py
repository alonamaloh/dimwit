#!/usr/bin/env python3
"""Serves a page for playing the engine from a phone or any other browser.

There is one game at a time, shared by everyone who opens the page. The engine thinks for a fixed
time per move. By default only this machine can connect. `tailscale serve` can publish the page to
your other devices, or --host 0.0.0.0 opens it to the local network. It needs only the standard
library.

  python3 python/tools/play_server.py --port 8770
  python3 python/tools/play_server.py --port 8770 --size 13 --weights NET  (the net's win head must be for 13x13)
"""
import argparse
import ipaddress
import json
import re
import subprocess
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web" / "play"
GAMES = ROOT / "runs" / "play" / "games"  # Every game, as SGF, rewritten after each change.
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/play.js": ("play.js", "text/javascript; charset=utf-8"),
    "/play.css": ("play.css", "text/css; charset=utf-8"),
}
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
                               "base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}
N = 9  # The board size: --size sets it.
COLUMNS = "ABCDEFGHJKLMNOPQRST"
VERTEX = re.compile(r"[A-HJ-T][1-9][0-9]?")
OWNERSHIP_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+"
# Loopback, private networks and Tailscale's 100.64.0.0/10 range.
ALLOWED_NETWORKS = [ipaddress.ip_network(n) for n in
                    ("127.0.0.0/8", "::1/128", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10",
                     "fd00::/8", "fe80::/10")]


def sgf_text(text):
    return text.replace("\\", "\\\\").replace("]", "\\]")


def is_vertex(text):
    """True if the text names a point on the board."""
    return bool(VERTEX.fullmatch(text)) and COLUMNS.index(text[0]) < N and int(text[1:]) <= N


def to_index(vertex):
    return (N - int(vertex[1:])) * N + COLUMNS.index(vertex[0])


def to_vertex(index):
    return f"{COLUMNS[index % N]}{N - index // N}"


def neighbors(index):
    x, y = index % N, index // N
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        if 0 <= x + dx < N and 0 <= y + dy < N:
            yield (y + dy) * N + x + dx


def chain(board, index):
    color, stones, liberties, todo = board[index], {index}, set(), [index]
    while todo:
        for q in neighbors(todo.pop()):
            if board[q] == ".":
                liberties.add(q)
            elif board[q] == color and q not in stones:
                stones.add(q)
                todo.append(q)
    return stones, liberties


def replay(moves):
    """The board after the moves, one character per point, and the stones each color has captured."""
    board, captures = ["."] * (N * N), {"B": 0, "W": 0}
    for color, move in moves:
        if move == "pass":
            continue
        index = to_index(move)
        board[index] = color
        for q in neighbors(index):
            if board[q] not in (".", color):
                stones, liberties = chain(board, q)
                if not liberties:
                    for s in stones:
                        board[s] = "."
                    captures[color] += len(stones)
    return board, captures


def area_result(board, komi, dead=()):
    """Area score after removing the dead stones, as text like B+3 and Black's margin."""
    board = list(board)
    for index in dead:
        board[index] = "."
    area = {"B": board.count("B"), "W": board.count("W")}
    seen = set()
    for start in range(N * N):
        if board[start] != "." or start in seen:
            continue
        region, touches, todo = {start}, set(), [start]
        while todo:
            for q in neighbors(todo.pop()):
                if board[q] == ".":
                    if q not in region:
                        region.add(q)
                        todo.append(q)
                else:
                    touches.add(board[q])
        seen |= region
        if len(touches) == 1:
            area[touches.pop()] += len(region)
    margin = area["B"] - area["W"] - komi
    if margin == 0:
        return "Draw", 0.0
    return (f"B+{margin:g}" if margin > 0 else f"W+{-margin:g}"), margin


class Gtp:
    def __init__(self, command):
        self.process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True, bufsize=1)

    def ask(self, command):
        """Sends one command. Returns whether it succeeded and the response text."""
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()
        lines = []
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("the engine stopped")
            line = line.rstrip("\n")
            if not line:
                if lines:
                    break
                continue
            lines.append(line)
        status, first = lines[0][:1], lines[0][1:].strip()
        return status == "=", "\n".join([first] + lines[1:]).strip()


class Game:
    """The game everyone sees. Moves change it only while holding self.lock."""

    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        command = [str(args.binary), "--weights", str(args.weights), "--size", str(N), "--komi", f"{args.komi:g}",
                   "--win-weight", f"{args.win_weight:g}", "--seed", "1", "--move-seconds", f"{args.seconds:g}",
                   "--send-analysis", "1", "--quiet", "1", "--human-scoring", "1" if args.human_scoring else "0",
                   *args.engine_flags.split()]
        self.engine = Gtp(command)
        self.check(self.engine.ask(f"boardsize {N}"))
        self.snapshot = {}
        self.start("B")

    @staticmethod
    def check(reply):
        ok, text = reply
        if not ok:
            raise RuntimeError(f"the engine refused: {text}")
        return text

    def to_move(self):
        return "B" if len(self.moves) % 2 == 0 else "W"

    def save(self):
        """Writes the game so far as SGF; each game has one file, rewritten as it goes."""
        if not self.moves:
            return
        engine = "dimwit (" + self.args.weights.name + ")"
        props = [f"GM[1]FF[4]CA[UTF-8]AP[dimwit play_server]SZ[{N}]KM[{self.args.komi:g}]RU[Tromp-Taylor]",
                 f"DT[{time.strftime('%Y-%m-%d', time.localtime(self.started))}]",
                 f"PB[{'Human' if self.human == 'B' else sgf_text(engine)}]",
                 f"PW[{'Human' if self.human == 'W' else sgf_text(engine)}]",
                 f"C[{sgf_text(f'{self.args.seconds:g} s per move, win weight {self.args.win_weight:g}')}]"]
        if self.over and self.result:
            props.append(f"RE[{'0' if self.result == 'Draw' else self.result}]")
        nodes = []
        for i, (color, move) in enumerate(self.moves):
            point = "" if move == "pass" else "abcdefghijklmnopqrs"[to_index(move) % N] + \
                "abcdefghijklmnopqrs"[to_index(move) // N]
            note = self.notes.get(i)
            nodes.append(f";{color}[{point}]" + (f"C[{sgf_text(note)}]" if note else ""))
        if self.dead:
            nodes.append(f";C[{sgf_text('Counted as dead: ' + ' '.join(self.dead))}]")
        GAMES.mkdir(parents=True, exist_ok=True)
        path = GAMES / f"{time.strftime('%Y%m%d_%H%M%S', time.localtime(self.started))}_{N}x{N}.sgf"
        path.write_text("(;" + "".join(props) + "\n" + "\n".join(nodes) + ")\n")

    def publish(self, busy=False, error=None):
        self.save()
        board, captures = replay(self.moves)
        moves = [m for _, m in self.moves]
        self.snapshot = {
            "size": N, "komi": self.args.komi, "seconds": self.args.seconds, "human": self.human,
            "to_move": self.to_move(), "moves": [list(m) for m in self.moves], "board": "".join(board),
            "last": moves[-1] if moves else None, "captures": captures, "busy": busy, "over": self.over,
            "result": self.result, "dead": self.dead, "estimate": self.estimate, "ownership": self.ownership,
            "scoring": self.scoring, "proposed": self.proposed, "strict": self.strict, "error": error,
        }

    def start(self, human):
        self.human, self.moves, self.over, self.result, self.dead = human, [], False, None, []
        # After two passes with stones marked dead, the human accepts or disputes the marking
        # (scoring). A dispute takes the two passes back and plays on under Tromp-Taylor scoring.
        self.scoring, self.proposed, self.strict = False, None, not self.args.human_scoring
        if self.args.human_scoring:
            self.check(self.engine.ask("dimwit-human_scoring on"))
        self.notes, self.started = {}, time.time()  # notes: the engine's estimate, by move number.
        self.estimate = self.ownership = None
        self.check(self.engine.ask("clear_board"))
        self.check(self.engine.ask(f"komi {self.args.komi:g}"))
        if human == "W":
            self.engine_move()
        self.publish()

    def engine_move(self):
        color = self.to_move()
        self.publish(busy=True)
        text = self.check(self.engine.ask(f"cgos-genmove_analyze {color.lower()}"))
        move, analysis = None, {}
        for line in text.splitlines():
            if line.startswith("{"):
                analysis = json.loads(line)
            elif line.startswith("play "):
                move = line.split()[1]
        if move is None:  # A plain genmove answer, without analysis.
            move = text.split()[-1]
        move = move.lower() if move.lower() in ("pass", "resign") else move.upper()
        if move == "resign":
            self.over, self.result = True, f"{self.human}+R"
            return
        self.moves.append((color, move))
        if "winrate" in analysis or "score" in analysis:  # With --win-weight 0 there is only a score.
            self.estimate = {"engine_win": analysis.get("winrate"), "engine_score": analysis.get("score")}
            parts = [f"score {analysis['score']:+.1f}"] if analysis.get("score") is not None else []
            if analysis.get("winrate") is not None:
                parts.append(f"win {100 * analysis['winrate']:.0f}%")
            if analysis.get("visits"):
                parts.append(f"{analysis['visits']} visits")
            self.notes[len(self.moves) - 1] = "dimwit: " + ", ".join(parts)
        owner = analysis.get("ownership")
        if isinstance(owner, str) and len(owner) == N * N:
            sign = 1 if color == "B" else -1  # The string is from the engine's point of view.
            self.ownership = [round(sign * (OWNERSHIP_CHARS.index(c) / 31 - 1), 2) for c in owner]
        self.finish_if_over()

    def finish_if_over(self):
        """After two passes: Tromp-Taylor scoring once disputed (everything on the board counts);
        otherwise the stones the engine judges dead are proposed for removal, for the human to accept."""
        if len(self.moves) >= 2 and self.moves[-1][1] == self.moves[-2][1] == "pass":
            if self.strict:
                self.dead = []
            else:
                dead_text = self.check(self.engine.ask("final_status_list dead"))
                self.dead = [to_vertex(to_index(v)) for v in dead_text.upper().split() if is_vertex(v)]
            board, _ = replay(self.moves)
            result, _ = area_result(board, self.args.komi, [to_index(v) for v in self.dead])
            if self.dead:
                self.scoring, self.proposed = True, result
            else:
                self.over, self.result = True, result

    def accept(self):
        if not self.scoring:
            return "There is nothing to accept."
        self.scoring, self.over, self.result = False, True, self.proposed
        return None

    def dispute(self):
        """Takes back the two passes and plays on under Tromp-Taylor scoring: dead stones must now be
        captured, since everything left on the board counts."""
        if not self.scoring:
            return "There is nothing to dispute."
        self.scoring, self.proposed, self.strict, self.dead = False, None, True, []
        self.moves = self.moves[:-2]
        self.notes = {i: n for i, n in self.notes.items() if i < len(self.moves)}
        if self.moves:
            index = len(self.moves) - 1
            text = "Dead stones disputed after two passes; play resumed under Tromp-Taylor scoring."
            self.notes[index] = (self.notes[index] + ". " if self.notes.get(index) else "") + text
        self.check(self.engine.ask("dimwit-human_scoring off"))
        self.check(self.engine.ask("clear_board"))
        for color, move in self.moves:
            self.check(self.engine.ask(f"play {color.lower()} {move}"))
        if self.to_move() != self.human:
            self.engine_move()
        return None

    def play(self, move):
        if self.over:
            return "The game is over."
        if self.scoring:
            return "Accept or dispute the dead stones first."
        if self.to_move() != self.human:
            return "It is not your turn."
        ok, text = self.engine.ask(f"play {self.human.lower()} {move}")
        if not ok:
            return "That move is not allowed." if "illegal" in text.lower() or move != "pass" else text
        self.moves.append((self.human, move))
        self.finish_if_over()
        if not self.over:
            self.engine_move()
        return None

    def undo(self):
        if not any(color == self.human for color, _ in self.moves):
            return "There is nothing to undo."
        while self.moves:
            color, _ = self.moves.pop()
            if color == self.human:
                break
        self.notes = {i: n for i, n in self.notes.items() if i < len(self.moves)}
        self.over, self.result, self.dead = False, None, []
        self.scoring, self.proposed = False, None
        self.estimate = self.ownership = None
        self.check(self.engine.ask("clear_board"))
        for color, move in self.moves:
            self.check(self.engine.ask(f"play {color.lower()} {move}"))
        return None

    def resign(self):
        if self.over:
            return "The game is over."
        self.over, self.result = True, f"{'W' if self.human == 'B' else 'B'}+R"
        self.scoring, self.dead = False, []
        return None


class Handler(BaseHTTPRequestHandler):
    game = None

    def log_message(self, *args):
        pass

    def allowed(self):
        try:
            address = ipaddress.ip_address(self.client_address[0])
        except ValueError:
            return False
        if address.version == 6 and address.ipv4_mapped:
            address = address.ipv4_mapped
        return any(address in network for network in ALLOWED_NETWORKS)

    def send(self, status, body, content_type="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        for key, value in SECURITY_HEADERS.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self.allowed():
            return self.send(HTTPStatus.FORBIDDEN, {"error": "forbidden"})
        path = self.path.split("?", 1)[0]
        if path == "/api/state":
            return self.send(HTTPStatus.OK, self.game.snapshot)
        if path in ASSETS:
            name, content_type = ASSETS[path]
            return self.send(HTTPStatus.OK, (WEB / name).read_bytes(), content_type)
        self.send(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self):
        if not self.allowed():
            return self.send(HTTPStatus.FORBIDDEN, {"error": "forbidden"})
        length = int(self.headers.get("Content-Length") or 0)
        if length > 1000:
            return self.send(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "too large"})
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            return self.send(HTTPStatus.BAD_REQUEST, {"error": "bad request"})
        game = self.game
        if not game.lock.acquire(blocking=False):
            return self.send(HTTPStatus.CONFLICT, dict(game.snapshot, error="dimwit is still thinking."))
        try:
            path, error = self.path.split("?", 1)[0], None
            if path == "/api/new":
                color = body.get("color")
                if color not in ("B", "W"):
                    return self.send(HTTPStatus.BAD_REQUEST, {"error": "color must be B or W"})
                game.start(color)
            elif path == "/api/move":
                move = str(body.get("move", "")).strip()
                move = "pass" if move.lower() == "pass" else move.upper()
                if move != "pass" and not is_vertex(move):
                    return self.send(HTTPStatus.BAD_REQUEST, {"error": "bad move"})
                error = game.play(move)
            elif path == "/api/undo":
                error = game.undo()
            elif path == "/api/resign":
                error = game.resign()
            elif path == "/api/accept":
                error = game.accept()
            elif path == "/api/dispute":
                error = game.dispute()
            else:
                return self.send(HTTPStatus.NOT_FOUND, {"error": "not found"})
            game.publish(error=error)
            self.send(HTTPStatus.OK, game.snapshot)
        except Exception as e:  # Keep serving; the page shows the problem.
            game.publish(error=f"Something went wrong: {e}")
            self.send(HTTPStatus.INTERNAL_SERVER_ERROR, game.snapshot)
        finally:
            game.lock.release()


def main():
    global N
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--binary", type=Path, default=ROOT / "build-play" / "gtp")
    parser.add_argument("--weights", type=Path, default=ROOT / "deploy" / "cgos" / "net_00375_k20.bin")
    parser.add_argument("--size", type=int, default=9, choices=(9, 13, 19))
    parser.add_argument("--komi", type=float, default=7)
    parser.add_argument("--win-weight", type=float, default=20)
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--engine-flags", default="--policy-temperature 1.4 --uniform-prior 0.02")
    parser.add_argument("--human-scoring", type=int, default=1,
                        help="1: the engine passes when people would, and after two passes the human accepts "
                             "or disputes the dead stones; 0: Tromp-Taylor scoring throughout")
    args = parser.parse_args()
    N = args.size
    Handler.game = Game(args)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"serving on http://{args.host}:{args.port}/ with {args.weights.name}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
