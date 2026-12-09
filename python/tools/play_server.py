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
import signal
import subprocess
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web" / "play"  # --ui analysis serves web/analysis instead: the computer page with the search's numbers.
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
COLUMNS = "ABCDEFGHJKLMNOPQRST"
VERTEX = re.compile(r"[A-HJ-T][1-9][0-9]?")
OWNERSHIP_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+"
# Loopback, private networks and Tailscale's 100.64.0.0/10 range.
ALLOWED_NETWORKS = [ipaddress.ip_network(n) for n in
                    ("127.0.0.0/8", "::1/128", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10",
                     "fd00::/8", "fe80::/10")]


def colorname(color):
    return "Black" if color == "B" else "White"


def parse_sgf(text, n):
    """The root properties and the main line of an SGF game: [(color, "D4" or "pass")], or None for a game with
    setup stones. At each branch it follows the first variation."""
    pos = 0

    def skip():
        nonlocal pos
        while pos < len(text) and text[pos].isspace():
            pos += 1

    def node():
        nonlocal pos
        pos += 1  # The ";".
        props = {}
        while True:
            skip()
            start = pos
            while pos < len(text) and text[pos].isalpha():
                pos += 1
            name = "".join(c for c in text[start:pos] if c.isupper())
            if not name:
                return props
            values = []
            while True:
                skip()
                if pos >= len(text) or text[pos] != "[":
                    break
                pos += 1
                value = []
                while pos < len(text) and text[pos] != "]":
                    if text[pos] == "\\" and pos + 1 < len(text):
                        pos += 1
                    value.append(text[pos])
                    pos += 1
                if pos >= len(text):
                    raise ValueError("a property value is not closed")
                pos += 1
                values.append("".join(value))
            props.setdefault(name, values)

    def tree():
        """The nodes of a game tree's main line."""
        nonlocal pos
        skip()
        if pos >= len(text) or text[pos] != "(":
            raise ValueError("no game found")
        pos += 1
        nodes, main = [], None
        while True:
            skip()
            if pos >= len(text):
                raise ValueError("the game is not closed")
            if text[pos] == ";":
                nodes.append(node())
            elif text[pos] == "(":
                child = tree()
                if main is None:
                    main = child
            elif text[pos] == ")":
                pos += 1
                return nodes + (main or [])
            else:
                raise ValueError(f"unexpected {text[pos]!r}")

    start = text.find("(")
    if start < 0:
        raise ValueError("no game found")
    pos = start
    nodes = tree()
    if not nodes:
        raise ValueError("no game found")
    root = {k: v[0] for k, v in nodes[0].items() if v}
    if any(key in props for props in nodes for key in ("AB", "AW", "AE")):
        return root, None
    letters = "abcdefghijklmnopqrs"
    line = []
    for props in nodes:
        for color in ("B", "W"):
            if color not in props:
                continue
            value = props[color][0] if props[color] else ""
            if value == "" or (value == "tt" and n <= 19):
                line.append((color, "pass"))
            elif len(value) == 2 and value[0] in letters[:n] and value[1] in letters[:n]:
                line.append((color, to_vertex(letters.index(value[1]) * n + letters.index(value[0]), n)))
            else:
                raise ValueError(f"the move {color}[{value}] is off the board")
    return root, line


def sgf_text(text):
    return text.replace("\\", "\\\\").replace("]", "\\]")


def is_vertex(text, n):
    """True if the text names a point on the board."""
    return bool(VERTEX.fullmatch(text)) and COLUMNS.index(text[0]) < n and int(text[1:]) <= n


def to_index(vertex, n):
    return (n - int(vertex[1:])) * n + COLUMNS.index(vertex[0])


def to_vertex(index, n):
    return f"{COLUMNS[index % n]}{n - index // n}"


def neighbors(index, n):
    x, y = index % n, index // n
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        if 0 <= x + dx < n and 0 <= y + dy < n:
            yield (y + dy) * n + x + dx


def chain(board, index, n):
    color, stones, liberties, todo = board[index], {index}, set(), [index]
    while todo:
        for q in neighbors(todo.pop(), n):
            if board[q] == ".":
                liberties.add(q)
            elif board[q] == color and q not in stones:
                stones.add(q)
                todo.append(q)
    return stones, liberties


def replay(moves, n):
    """The board after the moves, one character per point, and the stones each color has captured."""
    board, captures = ["."] * (n * n), {"B": 0, "W": 0}
    for color, move in moves:
        if move == "pass":
            continue
        index = to_index(move, n)
        board[index] = color
        for q in neighbors(index, n):
            if board[q] not in (".", color):
                stones, liberties = chain(board, q, n)
                if not liberties:
                    for s in stones:
                        board[s] = "."
                    captures[color] += len(stones)
    return board, captures


def area_result(board, komi, n, dead=()):
    """Area score after removing the dead stones, as text like B+3 and Black's margin."""
    board = list(board)
    for index in dead:
        board[index] = "."
    area = {"B": board.count("B"), "W": board.count("W")}
    seen = set()
    for start in range(n * n):
        if board[start] != "." or start in seen:
            continue
        region, touches, todo = {start}, set(), [start]
        while todo:
            for q in neighbors(todo.pop(), n):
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


# The covariance that the critical-points view shows at full strength, per unit of the value (the user, 2026-12-06:
# an absolute scale, capped, so a quiet position shows little instead of its largest trifle). In win units, the
# key group in CGOS game 284637 right after its losing move peaked near 0.04.
CRITICAL_FULL = {"win": 0.05, "points": 1.0}


def critical_map(raw, units):
    """The search's critical points (ownership's covariance with the value) on a fixed scale, capped at +/-1.
    None without them."""
    if not raw:
        return None
    full = CRITICAL_FULL.get(units, CRITICAL_FULL["win"])
    return [round(max(-1.0, min(1.0, v / full)), 3) for v in raw]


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

    def __init__(self, args, n, weights, komi, win_weight):
        """One game of one board size, with its own engine (the server keeps one per size)."""
        self.args, self.n, self.weights, self.komi, self.win_weight = args, n, weights, komi, win_weight
        # Each size has its own analysis log and saved game; 9x9 keeps the names from before sizes.
        suffix = "" if n == 9 else f"_{n}"
        self.analysis_dir = (Path(f"{args.analysis_dir}{suffix}") if args.analysis_dir else None)
        self.state_file = ROOT / "runs" / "play" / f"state_{args.port}{suffix}.json"
        self.lock = threading.Lock()
        command = [str(args.binary), "--weights", str(weights), "--size", str(n), "--komi", f"{komi:g}",
                   "--win-weight", f"{win_weight:g}", "--seed", "1", "--move-seconds", f"{args.seconds:g}",
                   "--send-analysis", "1", "--quiet", "1", "--human-scoring", "1" if args.human_scoring else "0",
                   *(["--analysis-dir", str(self.analysis_dir), "--monitor-ms", str(args.report_ms)]
                     if self.analysis_dir else []),
                   *args.engine_flags.split()]
        self.command, self.engine = command, None  # Started on the first command (see ask), stopped by suspend.
        self.publish_lock = threading.Lock()
        self.version, self.boot = 0, f"{time.time():.3f}"  # The page keeps the newest state of this server.
        self.live = None     # (ply, color to move) of the search the engine is running now, if any.
        self.session = 0     # Counts the searches, so one search's reports replace each other.
        self.snapshot = {}
        self.auto_analyze = False
        self.check(self.ask(f"boardsize {self.n}"))
        self.start("B")
        self.resume()
        if self.analysis_dir:
            threading.Thread(target=self.follow_log, daemon=True).start()

    def ask(self, command):
        """Every engine command: a search command marks the position its reports belong to; any other
        command ends the engine's search (the engine stops pondering at each command)."""
        searches = command.split()[0] in ("dimwit-analyze", "cgos-genmove_analyze")
        if searches:
            self.session += 1
        self.live = (len(self.moves), self.to_move()) if searches else None
        if self.engine is None:
            self.launch()
        return self.engine.ask(command)

    def launch(self):
        """Starts the engine and puts the game on its board (after suspend, or at the start)."""
        self.engine = Gtp(self.command)
        for command in (f"boardsize {self.n}", f"komi {self.komi:g}", "clear_board"):
            ok, text = self.engine.ask(command)
            if not ok:
                raise RuntimeError(f"the engine refused: {text}")
        if self.args.human_scoring:
            self.engine.ask("dimwit-human_scoring " + ("off" if getattr(self, "strict", False) else "on"))
        for color, move in getattr(self, "moves", []):
            self.engine.ask(f"play {color.lower()} {move}")

    def suspend(self):
        """Stops the engine, freeing its GPU memory, while another board size is shown; the game stays."""
        if self.engine is None:
            return
        self.live = None
        try:
            self.engine.ask("quit")
        except RuntimeError:
            pass
        try:
            self.engine.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.engine.process.kill()
        self.engine = None

    def follow_log(self):
        """Reads the engine's analysis log as it grows: about once a second, the search's candidates and
        ownership for the position it is searching."""
        directory, started = self.analysis_dir, time.time()
        current, offset, partial = None, 0, ""
        while True:
            time.sleep(0.05)
            try:
                files = [f for f in directory.glob("*.jsonl") if f.stat().st_mtime >= started - 1]
                if not files:
                    continue
                newest = max(files, key=lambda f: f.stat().st_mtime)
                if newest != current:
                    current, offset, partial = newest, 0, ""
                with open(current) as f:
                    f.seek(offset)
                    text = f.read()
                    offset = f.tell()
                lines = (partial + text).split("\n")
                partial = lines.pop()
                for line in lines:
                    if line.startswith('{"type":"analysis"'):
                        self.take_report(json.loads(line))
            except Exception as e:  # Keep following; a bad line or a vanished file is not fatal.
                print(f"analysis log: {e}", flush=True)

    def take_report(self, report):
        live, session = self.live, self.session
        if not live or report.get("ply") != live[0] or report.get("to_move") != live[1] or not report.get("visits"):
            return
        ply = live[0]
        black_win = report.get("win")
        analysis = {"ply": ply, "to_move": live[1], "visits": report["visits"], "score": round(report["score"], 2),
                    "winrate": None if black_win is None else round(black_win, 4), "chosen": None,
                    "ownership": [round(v / 100, 2) for v in report.get("ownership", [])] or None,
                    "critical": critical_map(report.get("critical"), report.get("critical_units")),
                    "session": session, "seconds": report.get("seconds"),
                    "moves": [{"move": m["move"].upper() if m["move"].lower() != "pass" else "pass",
                               "visits": m["visits"], "score": round(m["score"], 2),
                               "winrate": None if m.get("win") is None else round(m["win"], 4),
                               "prior": m.get("prior"), "pv": [v.upper() for v in m.get("pv", [])],
                               "ownership": [round(v / 100, 2) for v in m["ownership"]] if m.get("ownership") else None}
                              for m in report.get("moves", [])]}
        old = self.analyses.get(ply)
        if old and old.get("session") != session and old["visits"] > analysis["visits"]:
            return  # A deeper earlier search of this position stays until this one catches up.
        if self.live != live or len(self.moves) != ply:
            return
        self.analyses[ply] = analysis
        if analysis["ownership"]:
            self.ownership = analysis["ownership"]
        busy = self.snapshot.get("busy", False)
        # Analysis (not the engine's own move) stops at the visit limit: any command ends the engine's search.
        if not busy and analysis["visits"] >= self.args.analysis_visits and self.lock.acquire(blocking=False):
            try:
                if self.live == live:
                    self.check(self.ask("protocol_version"))
            finally:
                self.lock.release()
        self.publish(busy=busy, error=self.snapshot.get("error"))

    @staticmethod
    def check(reply):
        ok, text = reply
        if not ok:
            raise RuntimeError(f"the engine refused: {text}")
        return text

    def to_move(self):
        return "B" if len(self.moves) % 2 == 0 else "W"

    def human_to_move(self):
        """Whether a person plays the side to move: always with two players (human "both")."""
        return self.human in ("both", self.to_move())

    def engine_color(self):
        return None if self.human == "both" else ("W" if self.human == "B" else "B")

    def read_analysis(self, text, color):
        """The search's answer, from Black's point of view: the move it chose and the analysis (or None)."""
        move, raw = None, {}
        for line in text.splitlines():
            if line.startswith("{"):
                raw = json.loads(line)
            elif line.startswith("play "):
                move = line.split()[1]
        if move is None:  # A plain genmove answer, without analysis.
            move = text.split()[-1]
        move = move.lower() if move.lower() in ("pass", "resign") else move.upper()
        if not raw.get("moves"):
            return move, raw, None
        sign = 1 if color == "B" else -1  # The engine reports from the mover's point of view.
        black = lambda v: None if v is None else round(sign * v, 2)
        black_win = lambda v: None if v is None else round(v if color == "B" else 1 - v, 4)
        owner = raw.get("ownership")
        ownership = ([round(sign * (OWNERSHIP_CHARS.index(c) / 31 - 1), 2) for c in owner]
                     if isinstance(owner, str) and len(owner) == self.n * self.n else None)
        analysis = {"ply": len(self.moves), "to_move": color, "visits": raw.get("visits"),
                    "score": black(raw.get("score")), "winrate": black_win(raw.get("winrate")), "chosen": move,
                    "ownership": ownership,
                    "moves": [{"move": m["move"].upper() if m["move"].lower() != "pass" else "pass",
                               "visits": m.get("visits"), "score": black(m.get("score")),
                               "winrate": black_win(m.get("winrate")), "prior": m.get("prior"),
                               "pv": (m.get("pv") or "").upper().split()} for m in raw["moves"]]}
        return move, raw, analysis

    def analyze(self):
        """Searches the position until the next command, reporting as it goes (the engine's dimwit-analyze)."""
        if self.over or self.scoring or not self.human_to_move() or not self.analysis_dir:
            return
        self.check(self.ask("dimwit-analyze"))

    def space(self):
        """The space key. With two players: the search's top move is played. Otherwise dimwit takes the side to move
        (if a person had it) and plays: the analysis's top move at once when it was thinking, else a normal search.
        (While dimwit searches its move, the handler signals it instead: see play_now.)"""
        if self.over or self.scoring:
            return "The game is over."
        analysis = self.analyses.get(len(self.moves))
        top = analysis["moves"][0]["move"] if analysis and analysis.get("moves") else None
        if self.human == "both":
            return self.play(top) if top else "dimwit has not searched this position yet."
        thinking = self.auto_analyze
        if self.human_to_move():
            self.human = "W" if self.to_move() == "B" else "B"
        if thinking and top:
            self.engine_play(top)
        else:
            self.engine_move()
        return None

    def engine_play(self, move):
        """dimwit plays a move already chosen (the analysis's top move)."""
        color = self.to_move()
        ok, _ = self.ask(f"play {color.lower()} {move}")
        if not ok:
            return self.engine_move()
        self.advance(color, move)
        self.finish_if_over()
        self.after_change(engine_replies=False)

    def play_now(self):
        """During dimwit's search: ends it at once, so it plays its top move so far (the engine's SIGUSR1)."""
        try:
            if self.engine is not None:
                self.engine.process.send_signal(signal.SIGUSR1)
        except (ProcessLookupError, OSError):
            pass

    def set_mode(self, human):
        """Who plays which side, from now on: the game goes on. The engine moves if it is now its turn."""
        self.human = human
        self.after_change(engine_replies=True)
        wanted = self.human == "both" or self.auto_analyze
        if self.live and self.human_to_move() and not wanted:
            self.check(self.ask("protocol_version"))  # Any command ends the engine's search.

    def move_stats(self):
        """For each move played: its visits, average score, win rate and prior in the search at its position,
        when that position was searched."""
        stats = []
        for ply, (color, move) in enumerate(self.moves):
            analysis, row = self.analyses.get(ply), None
            if analysis:
                row = next((m for m in analysis["moves"] if m["move"] == move), None)
            stats.append({"ply": ply + 1, "color": color, "move": move, "analyzed": analysis is not None,
                          "searched_visits": analysis["visits"] if analysis else None,
                          "visits": row["visits"] if row else (0 if analysis else None),
                          "score": row["score"] if row else None, "winrate": row["winrate"] if row else None,
                          "prior": row["prior"] if row else None,
                          "best": analysis["moves"][0]["move"] if analysis and analysis["moves"] else None})
        return stats

    def sgf(self, with_future=False):
        """The game as SGF text; with_future adds the moves ahead of the board (to redo) to the main line."""
        engine = "dimwit (" + self.weights.name + ")"
        props = [f"GM[1]FF[4]CA[UTF-8]AP[dimwit play_server]SZ[{self.n}]KM[{self.komi:g}]RU[Tromp-Taylor]",
                 f"DT[{time.strftime('%Y-%m-%d', time.localtime(self.started))}]",
                 f"PB[{'Human' if self.human in ('B', 'both') else sgf_text(engine)}]",
                 f"PW[{'Human' if self.human in ('W', 'both') else sgf_text(engine)}]",
                 f"C[{sgf_text(f'{self.args.seconds:g} s per move, win weight {self.win_weight:g}')}]"]
        if self.over and self.result and not (with_future and self.future):
            props.append(f"RE[{'0' if self.result == 'Draw' else self.result}]")
        nodes = []
        line = self.moves + (self.future if with_future else [])
        for i, (color, move) in enumerate(line):
            point = "" if move == "pass" else "abcdefghijklmnopqrs"[to_index(move, self.n) % self.n] + \
                "abcdefghijklmnopqrs"[to_index(move, self.n) // self.n]
            note = self.notes.get(i)
            analysis = self.analyses.get(i)
            if analysis and analysis.get("score") is not None and not note:
                note = f"dimwit before this move: {analysis['score']:+.1f} for Black, {analysis['visits']} visits"
            nodes.append(f";{color}[{point}]" + (f"C[{sgf_text(note)}]" if note else ""))
        if self.dead and not (with_future and self.future):
            nodes.append(f";C[{sgf_text('Counted as dead: ' + ' '.join(self.dead))}]")
        return "(;" + "".join(props) + "\n" + "\n".join(nodes) + ")\n"

    def save(self):
        """Writes the game so far as SGF; each game has one file, rewritten as it goes."""
        if not self.moves:
            return
        GAMES.mkdir(parents=True, exist_ok=True)
        path = GAMES / f"{time.strftime('%Y%m%d_%H%M%S', time.localtime(self.started))}_{self.n}x{self.n}.sgf"
        path.write_text(self.sgf())

    def load_sgf(self, text):
        """Opens a game from SGF text (its main line), with two players, at its last move. Returns an error or None."""
        size_match = re.search(r"SZ\s*\[\s*(\d+)", text)
        if size_match and size_match.group(1) != str(self.n):
            size = size_match.group(1)
            return f"This game is {size}x{size}; this page plays {self.n}x{self.n}."
        try:
            props, line = parse_sgf(text, self.n)
        except ValueError as e:
            return f"This file could not be read as SGF: {e}"
        size = props.get("SZ", "19")
        if size != str(self.n):
            return f"This game is {size}x{size}; this page plays {self.n}x{self.n}."
        if line is None:
            return "This game has setup stones (such as handicap), which the page cannot load yet."
        note = None
        if "KM" in props:
            try:
                if float(props["KM"]) != self.komi:
                    note = f"Loaded. Its komi is {props['KM']}; this page scores with komi {self.komi:g}."
            except ValueError:
                pass
        self.start("both")
        self.moves = []
        for color, move in line:
            ok, _ = self.ask(f"play {color.lower()} {move}")
            if not ok:
                bad = len(self.moves) + 1
                self.start("both")
                return f"Move {bad} ({colorname(color)} {move}) is not legal under these rules; nothing was loaded."
            self.moves.append((color, move))
        self.resync()
        self.after_change(engine_replies=False)
        return note

    def publish(self, busy=False, error=None):
        with self.publish_lock:
            self.publish_locked(busy, error)

    def publish_locked(self, busy, error):
        self.version += 1
        if not busy:
            self.save()
            self.keep_state()
        board, captures = replay(self.moves, self.n)
        moves = [m for _, m in self.moves]
        self.snapshot = {
            "size": self.n, "komi": self.komi, "seconds": self.args.seconds, "human": self.human,
            "to_move": self.to_move(), "moves": [list(m) for m in self.moves], "board": "".join(board),
            "last": moves[-1] if moves else None, "captures": captures, "busy": busy, "over": self.over,
            "result": self.result, "dead": self.dead, "estimate": self.estimate, "ownership": self.ownership,
            "scoring": self.scoring, "proposed": self.proposed, "strict": self.strict, "error": error,
            "analysis": self.analyses.get(len(self.moves)), "move_stats": self.move_stats(),
            "previous_analysis": self.analyses.get(len(self.moves) - 1),
            "score_history": [{"ply": ply, "score": a["score"], "winrate": a["winrate"], "to_move": a["to_move"],
                               "visits": a["visits"]} for ply, a in sorted(self.analyses.items())],
            "auto_analyze": self.auto_analyze, "version": self.version, "boot": self.boot,
            "analyzing": bool(self.live and self.live[0] == len(self.moves) and not busy),
            "future": [list(m) for m in self.future], "total_moves": len(self.moves) + len(self.future),
        }

    def state_path(self):
        return self.state_file

    def keep_state(self):
        """The game as a file, so a restarted server goes on with it (see resume)."""
        if not self.args.keep_game or not getattr(self, "resumed", False):
            return  # Not before the saved game has been read back.
        data = {"size": self.n, "human": self.human, "moves": self.moves, "future": self.future, "strict": self.strict,
                "strict_from": self.strict_from,
                "over": self.over, "result": self.result, "started": self.started, "auto_analyze": self.auto_analyze,
                "analyses": {str(k): v for k, v in self.analyses.items()}}
        path = self.state_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(path)

    def resume(self):
        """Goes on with the game this server had before it was restarted."""
        path = self.state_path()
        try:
            if not self.args.keep_game or not path.exists():
                return
            data = json.loads(path.read_text())
            if data.get("size") != self.n:
                return
            self.human, self.started = data["human"], data["started"]
            self.moves = [tuple(m) for m in data["moves"]]
            self.future = [tuple(m) for m in data["future"]]
            self.auto_analyze = bool(data.get("auto_analyze"))
            self.analyses = {int(k): v for k, v in data.get("analyses", {}).items()}
            self.strict = bool(data.get("strict"))
            # Where a dispute began strict scoring; older saves lack it: from here on, then.
            self.strict_from = data.get("strict_from", len(self.moves) if self.strict else None)
            if self.strict:
                self.check(self.ask("dimwit-human_scoring off"))
            self.resync()
            if data.get("over") and not self.over:  # A resignation.
                self.over, self.result = True, data.get("result")
            print(f"resumed the game: {len(self.moves)} moves, {len(self.future)} to redo", flush=True)
            self.after_change(engine_replies=False)
            self.publish()
        except Exception as e:  # A bad file: start afresh.
            print(f"could not resume the game: {e}", flush=True)
        finally:
            self.resumed = True
            self.keep_state()

    def start(self, human):
        self.human, self.moves, self.over, self.result, self.dead = human, [], False, None, []
        # After two passes with stones marked dead, the human accepts or disputes the marking
        # (scoring). A dispute takes the two passes back and plays on under Tromp-Taylor scoring.
        self.scoring, self.proposed, self.strict = False, None, not self.args.human_scoring
        self.strict_from = None  # Moves played when a dispute began strict scoring: it holds from there on.
        if self.args.human_scoring:
            self.check(self.ask("dimwit-human_scoring on"))
        self.notes, self.started = {}, time.time()  # notes: the engine's estimate, by move number.
        self.estimate = self.ownership = None
        self.analyses = {}  # The search at each position, by the number of moves played before it.
        self.future = []  # Moves taken back, the next one first, for redo (the line goes on past the board).
        self.check(self.ask("clear_board"))
        self.check(self.ask(f"komi {self.komi:g}"))
        self.after_change(engine_replies=True)
        self.publish()

    def engine_move(self):
        color = self.to_move()
        self.publish(busy=True)
        text = self.check(self.ask(f"cgos-genmove_analyze {color.lower()}"))
        move, analysis, searched = self.read_analysis(text, color)
        if searched:
            self.analyses[len(self.moves)] = searched
        if move == "resign":
            self.over, self.result = True, f"{'W' if color == 'B' else 'B'}+R"
            return
        self.advance(color, move)
        if "winrate" in analysis or "score" in analysis:  # With --win-weight 0 there is only a score.
            self.estimate = {"engine_win": analysis.get("winrate"), "engine_score": analysis.get("score")}
            parts = [f"score {analysis['score']:+.1f}"] if analysis.get("score") is not None else []
            if analysis.get("winrate") is not None:
                parts.append(f"win {100 * analysis['winrate']:.0f}%")
            if analysis.get("visits"):
                parts.append(f"{analysis['visits']} visits")
            self.notes[len(self.moves) - 1] = "dimwit: " + ", ".join(parts)
        owner = analysis.get("ownership")
        if isinstance(owner, str) and len(owner) == self.n * self.n:
            sign = 1 if color == "B" else -1  # The string is from the engine's point of view.
            self.ownership = [round(sign * (OWNERSHIP_CHARS.index(c) / 31 - 1), 2) for c in owner]
        self.finish_if_over()
        self.after_change(engine_replies=False)

    def finish_if_over(self):
        """After two passes: Tromp-Taylor scoring once disputed (everything on the board counts);
        otherwise the stones the engine judges dead are proposed for removal, for the human to accept."""
        if len(self.moves) >= 2 and self.moves[-1][1] == self.moves[-2][1] == "pass":
            if self.strict:
                self.dead = []
            else:
                dead_text = self.check(self.ask("final_status_list dead"))
                self.dead = [to_vertex(to_index(v, self.n), self.n) for v in dead_text.upper().split() if is_vertex(v, self.n)]
            board, _ = replay(self.moves, self.n)
            result, _ = area_result(board, self.komi, self.n, [to_index(v, self.n) for v in self.dead])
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
        self.moves, self.future = self.moves[:-2], []
        self.strict_from = len(self.moves)
        self.notes = {i: n for i, n in self.notes.items() if i < len(self.moves)}
        if self.moves:
            index = len(self.moves) - 1
            text = "Dead stones disputed after two passes; play resumed under Tromp-Taylor scoring."
            self.notes[index] = (self.notes[index] + ". " if self.notes.get(index) else "") + text
        self.check(self.ask("dimwit-human_scoring off"))
        self.check(self.ask("clear_board"))
        for color, move in self.moves:
            self.check(self.ask(f"play {color.lower()} {move}"))
        self.analyses = {k: v for k, v in self.analyses.items() if k <= len(self.moves)}
        if not self.human_to_move():
            self.engine_move()
        return None

    def play(self, move):
        if self.over:
            return "The game is over."
        if self.scoring:
            return "Accept or dispute the dead stones first."
        if not self.human_to_move():
            return "It is not your turn."
        color = self.to_move()
        ok, text = self.ask(f"play {color.lower()} {move}")
        if not ok:
            return "That move is not allowed." if "illegal" in text.lower() or move != "pass" else text
        self.advance(color, move)
        self.finish_if_over()
        self.after_change(engine_replies=True)
        return None

    def advance(self, color, move):
        """Adds a move: the next move of the future keeps the rest of it; any other move starts a new line,
        and the old line's searches and notes go."""
        if self.future and self.future[0] == (color, move):
            self.future.pop(0)
        elif self.future:
            self.future = []
            if self.strict_from is not None and len(self.moves) < self.strict_from:
                self.strict_from = None  # The disputed line is gone.
            self.analyses = {k: v for k, v in self.analyses.items() if k <= len(self.moves)}
            self.notes = {i: n for i, n in self.notes.items() if i < len(self.moves)}
        self.moves.append((color, move))

    def after_change(self, engine_replies):
        """Whose turn now: the engine moves when it is its turn after a person's move or a change of sides (never
        after undo, redo or a jump through the game); with analysis on, a person's position is searched."""
        if self.over or self.scoring:
            return
        if not self.human_to_move():
            if engine_replies:
                self.engine_move()
        elif self.auto_analyze or self.human == "both":
            self.analyze()

    def resync(self):
        """After moving through the game: the engine's board, and no result or dead stones."""
        self.over, self.result, self.dead = False, None, []
        self.scoring, self.proposed = False, None
        self.estimate = None
        analysis = self.analyses.get(len(self.moves))
        self.ownership = analysis["ownership"] if analysis else None
        if self.args.human_scoring and self.strict_from is not None:
            # Undoing past a dispute's two passes goes back to human scoring; redoing past them, to strict
            # scoring again (the user, 2026-12-08).
            strict = len(self.moves) >= self.strict_from
            if strict != self.strict:
                self.strict = strict
                self.check(self.ask("dimwit-human_scoring " + ("off" if strict else "on")))
        self.check(self.ask("clear_board"))
        for color, move in self.moves:
            self.check(self.ask(f"play {color.lower()} {move}"))
        self.finish_if_over()

    def goto(self, ply):
        """Moves through the game to the position after `ply` moves, keeping the moves after it for redo."""
        ply = max(0, min(ply, len(self.moves) + len(self.future)))
        if ply == len(self.moves):
            return None
        while len(self.moves) > ply:
            self.future.insert(0, self.moves.pop())
        while len(self.moves) < ply:
            self.moves.append(self.future.pop(0))
        self.resync()
        self.after_change(engine_replies=False)
        return None

    def jump(self, ply):
        """A jump through the game (the chart, Home, End): as after undo and redo, the person then plays the side
        to move, so dimwit is never left waiting at its turn."""
        error = self.goto(ply)
        if error is None and self.human != "both" and not self.human_to_move():
            self.human = self.to_move()
            self.after_change(engine_replies=False)
        return error

    def redo(self):
        """Replays one move. Against the engine, the person then plays the side to move, as after undo."""
        if not self.future:
            return "There is nothing to redo."
        if self.human != "both":
            self.human = "W" if self.future[0][0] == "B" else "B"
        return self.goto(len(self.moves) + 1)

    def undo(self):
        """Takes back one move, kept in the future for redo. Against the engine, the person then plays the side
        to move: undo toggles between playing Black and playing White."""
        if not self.moves:
            return "There is nothing to undo."
        if self.human != "both":
            self.human = self.moves[-1][0]
        return self.goto(len(self.moves) - 1)

    def resign(self):
        if self.over:
            return "The game is over."
        loser = self.to_move() if self.human == "both" else self.human
        self.over, self.result = True, f"{'W' if loser == 'B' else 'B'}+R"
        self.scoring, self.dead = False, []
        return None


class Handler(BaseHTTPRequestHandler):
    games = {}   # One game per board size.
    size = 9     # The size the page shows.
    size_file = None
    web = WEB

    @property
    def game(self):
        return Handler.games[Handler.size]

    def snap(self, game):
        return dict(game.snapshot, sizes=sorted(Handler.games))

    @staticmethod
    def switch(size):
        """Shows another board size: the other game's engine stops (one engine on the GPU per page) and this game's
        starts again, resuming its analysis if it is on."""
        if size == Handler.size or size not in Handler.games:
            return
        old, new = Handler.games[Handler.size], Handler.games[size]
        if old.snapshot.get("busy") or not old.lock.acquire(blocking=False):
            return  # dimwit is searching its move on this board: switch afterwards.
        try:
            old.suspend()  # Only the size shown keeps an engine on the GPU.
            old.publish()
        finally:
            old.lock.release()
        Handler.size = size
        if Handler.size_file:
            Handler.size_file.write_text(str(size))
        if new.lock.acquire(blocking=False):
            try:
                new.after_change(engine_replies=False)
                new.publish()
            finally:
                new.lock.release()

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
            return self.send(HTTPStatus.OK, self.snap(self.game))
        if path == "/api/sgf":  # The whole game, moves to redo included, as a download.
            data = self.game.sgf(with_future=True).encode()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/x-go-sgf; charset=utf-8")
            self.send_header("Content-Disposition", f'attachment; filename="dimwit_{time.strftime("%Y%m%d_%H%M")}.sgf"')
            self.send_header("Content-Length", str(len(data)))
            for key, value in SECURITY_HEADERS.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)
            return
        if path in ASSETS:
            name, content_type = ASSETS[path]
            return self.send(HTTPStatus.OK, (Handler.web / name).read_bytes(), content_type)
        self.send(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self):
        if not self.allowed():
            return self.send(HTTPStatus.FORBIDDEN, {"error": "forbidden"})
        length = int(self.headers.get("Content-Length") or 0)
        if length > (500_000 if self.path.startswith("/api/load") else 1000):
            return self.send(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "too large"})
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            return self.send(HTTPStatus.BAD_REQUEST, {"error": "bad request"})
        path = self.path.split("?", 1)[0]
        if path == "/api/size":
            try:
                size = int(body.get("size"))
            except (TypeError, ValueError):
                size = None
            if size not in Handler.games:
                return self.send(HTTPStatus.BAD_REQUEST, {"error": f"sizes: {sorted(Handler.games)}"})
            Handler.switch(size)
            return self.send(HTTPStatus.OK, self.snap(self.game))
        if path == "/api/load":  # A file opens in the game of its size.
            found = re.search(r"SZ\s*\[\s*(\d+)", str(body.get("sgf", "")))
            size = int(found.group(1)) if found else 19
            if size not in Handler.games:
                return self.send(HTTPStatus.OK, dict(self.snap(self.game), error=(
                    f"This game is {size}x{size}; this page plays " +
                    " and ".join(f"{n}x{n}" for n in sorted(Handler.games)) + ".")))
            Handler.switch(size)
        game = self.game
        if path == "/api/space" and game.snapshot.get("busy"):
            game.play_now()  # Without the lock: the request that searches holds it.
            return self.send(HTTPStatus.OK, self.snap(game))
        if not game.lock.acquire(blocking=False):
            return self.send(HTTPStatus.CONFLICT, dict(self.snap(game), error="dimwit is still thinking."))
        try:
            path, error = self.path.split("?", 1)[0], None
            if path == "/api/new":
                color = body.get("color")
                if color not in ("B", "W", "both"):
                    return self.send(HTTPStatus.BAD_REQUEST, {"error": "color must be B, W or both"})
                game.start(color)
            elif path == "/api/analyze":
                if not game.human_to_move() and not game.over:
                    error = "dimwit is about to move."
                else:
                    game.analyze()
            elif path == "/api/auto_analyze":
                game.auto_analyze = bool(body.get("on"))
                if game.auto_analyze and game.human_to_move():
                    game.analyze()
                elif not game.auto_analyze and game.human != "both" and game.live:
                    game.check(game.ask("protocol_version"))  # Any command ends the engine's search.
            elif path == "/api/mode":
                human = body.get("human")
                if human not in ("B", "W", "both"):
                    return self.send(HTTPStatus.BAD_REQUEST, {"error": "human must be B, W or both"})
                game.set_mode(human)
            elif path == "/api/move":
                move = str(body.get("move", "")).strip()
                move = "pass" if move.lower() == "pass" else move.upper()
                if move != "pass" and not is_vertex(move, game.n):
                    return self.send(HTTPStatus.BAD_REQUEST, {"error": "bad move"})
                error = game.play(move)
            elif path == "/api/undo":
                error = game.undo()
            elif path == "/api/redo":
                error = game.redo()
            elif path == "/api/space":
                error = game.space()
            elif path == "/api/load":
                error = game.load_sgf(str(body.get("sgf", "")))
            elif path == "/api/goto":
                try:
                    ply = int(body.get("ply"))
                except (TypeError, ValueError):
                    return self.send(HTTPStatus.BAD_REQUEST, {"error": "ply must be a number"})
                error = game.jump(ply)
            elif path == "/api/resign":
                error = game.resign()
            elif path == "/api/accept":
                error = game.accept()
            elif path == "/api/dispute":
                error = game.dispute()
            else:
                return self.send(HTTPStatus.NOT_FOUND, {"error": "not found"})
            game.publish(error=error)
            self.send(HTTPStatus.OK, self.snap(game))
        except Exception as e:  # Keep serving; the page shows the problem.
            game.publish(error=f"Something went wrong: {e}")
            self.send(HTTPStatus.INTERNAL_SERVER_ERROR, self.snap(game))
        finally:
            game.lock.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--binary", type=Path, default=ROOT / "build-play" / "gtp")
    parser.add_argument("--weights", type=Path, default=ROOT / "deploy" / "cgos" / "net_00375_k20.bin")
    parser.add_argument("--size", type=int, default=9, choices=(9, 13, 19))
    parser.add_argument("--komi", type=float, default=7)
    parser.add_argument("--weights13", type=Path,
                        help="also a 13x13 game with this network (its win head made for 13x13), switched on the page")
    parser.add_argument("--komi13", type=float, default=7.5)
    parser.add_argument("--weights19", type=Path,
                        help="also a 19x19 game with this network; it plays pure score (no win head is measured for 19x19)")
    parser.add_argument("--komi19", type=float, default=7.5)
    parser.add_argument("--win-weight", type=float, default=20)
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--engine-flags", default="--policy-temperature 1.4 --uniform-prior 0.02")
    parser.add_argument("--human-scoring", type=int, default=1,
                        help="1: the engine passes when people would, and after two passes the human accepts "
                             "or disputes the dead stones; 0: Tromp-Taylor scoring throughout")
    parser.add_argument("--ui", default="play", choices=("play", "analysis"),
                        help="play: the phone page; analysis: the computer page with the search's numbers")
    parser.add_argument("--report-ms", type=int, default=250,
                        help="how often the engine reports a running search (each report pauses it briefly)")
    parser.add_argument("--analysis-visits", type=int, default=300_000,
                        help="analysis of a position stops after this many visits (the engine's own moves keep their time)")
    parser.add_argument("--keep-game", type=int, default=1,
                        help="1: keep the game in runs/play/state_PORT.json and go on with it after a restart")
    parser.add_argument("--analysis-dir", type=Path,
                        help="where the engine logs its searches, followed for live updates (default with --ui "
                             "analysis: runs/play/analysis_PORT); needs an engine with dimwit-analyze")
    args = parser.parse_args()
    if args.analysis_dir is None and args.ui == "analysis":
        args.analysis_dir = ROOT / "runs" / "play" / f"analysis_{args.port}"
    Handler.web = ROOT / "web" / args.ui
    Handler.games = {args.size: Game(args, args.size, args.weights, args.komi, args.win_weight)}
    if args.weights13 and args.size != 13:
        Handler.games[13] = Game(args, 13, args.weights13, args.komi13, args.win_weight)
    if args.weights19 and args.size != 19:
        Handler.games[19] = Game(args, 19, args.weights19, args.komi19, 0.0)
    Handler.size = args.size
    Handler.size_file = ROOT / "runs" / "play" / f"size_{args.port}.txt"
    try:
        remembered = int(Handler.size_file.read_text())
        if remembered in Handler.games:
            Handler.size = remembered
    except (OSError, ValueError):
        pass
    # Only the size on the page keeps an engine: the other starts when it is shown.
    for size, game in Handler.games.items():
        if size != Handler.size:
            game.suspend()
            game.publish()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"serving on http://{args.host}:{args.port}/ with {', '.join(g.weights.name for g in Handler.games.values())}",
          flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
