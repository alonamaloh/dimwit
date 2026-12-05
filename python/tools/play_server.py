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
                   *(["--analysis-dir", str(args.analysis_dir), "--monitor-ms", str(args.report_ms)]
                     if args.analysis_dir else []),
                   *args.engine_flags.split()]
        self.engine = Gtp(command)
        self.publish_lock = threading.Lock()
        self.version, self.boot = 0, f"{time.time():.3f}"  # The page keeps the newest state of this server.
        self.live = None     # (ply, color to move) of the search the engine is running now, if any.
        self.session = 0     # Counts the searches, so one search's reports replace each other.
        self.snapshot = {}
        self.auto_analyze = False
        self.check(self.ask(f"boardsize {N}"))
        self.start("B")
        self.resume()
        if args.analysis_dir:
            threading.Thread(target=self.follow_log, daemon=True).start()

    def ask(self, command):
        """Every engine command: a search command marks the position its reports belong to; any other
        command ends the engine's search (the engine stops pondering at each command)."""
        searches = command.split()[0] in ("dimwit-analyze", "cgos-genmove_analyze")
        if searches:
            self.session += 1
        self.live = (len(self.moves), self.to_move()) if searches else None
        return self.engine.ask(command)

    def follow_log(self):
        """Reads the engine's analysis log as it grows: about once a second, the search's candidates and
        ownership for the position it is searching."""
        directory, started = Path(self.args.analysis_dir), time.time()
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
                     if isinstance(owner, str) and len(owner) == N * N else None)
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
        if self.over or self.scoring or not self.human_to_move() or not self.args.analysis_dir:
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

    def save(self):
        """Writes the game so far as SGF; each game has one file, rewritten as it goes."""
        if not self.moves:
            return
        engine = "dimwit (" + self.args.weights.name + ")"
        props = [f"GM[1]FF[4]CA[UTF-8]AP[dimwit play_server]SZ[{N}]KM[{self.args.komi:g}]RU[Tromp-Taylor]",
                 f"DT[{time.strftime('%Y-%m-%d', time.localtime(self.started))}]",
                 f"PB[{'Human' if self.human in ('B', 'both') else sgf_text(engine)}]",
                 f"PW[{'Human' if self.human in ('W', 'both') else sgf_text(engine)}]",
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
        with self.publish_lock:
            self.publish_locked(busy, error)

    def publish_locked(self, busy, error):
        self.version += 1
        if not busy:
            self.save()
            self.keep_state()
        board, captures = replay(self.moves)
        moves = [m for _, m in self.moves]
        self.snapshot = {
            "size": N, "komi": self.args.komi, "seconds": self.args.seconds, "human": self.human,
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
        return ROOT / "runs" / "play" / f"state_{self.args.port}.json"

    def keep_state(self):
        """The game as a file, so a restarted server goes on with it (see resume)."""
        if not self.args.keep_game or not getattr(self, "resumed", False):
            return  # Not before the saved game has been read back.
        data = {"size": N, "human": self.human, "moves": self.moves, "future": self.future, "strict": self.strict,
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
            if data.get("size") != N:
                return
            self.human, self.started = data["human"], data["started"]
            self.moves = [tuple(m) for m in data["moves"]]
            self.future = [tuple(m) for m in data["future"]]
            self.auto_analyze = bool(data.get("auto_analyze"))
            self.analyses = {int(k): v for k, v in data.get("analyses", {}).items()}
            self.strict = bool(data.get("strict"))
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
        if self.args.human_scoring:
            self.check(self.ask("dimwit-human_scoring on"))
        self.notes, self.started = {}, time.time()  # notes: the engine's estimate, by move number.
        self.estimate = self.ownership = None
        self.analyses = {}  # The search at each position, by the number of moves played before it.
        self.future = []  # Moves taken back, the next one first, for redo (the line goes on past the board).
        self.check(self.ask("clear_board"))
        self.check(self.ask(f"komi {self.args.komi:g}"))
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
        if isinstance(owner, str) and len(owner) == N * N:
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
        self.moves, self.future = self.moves[:-2], []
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
    game = None
    web = WEB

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
            return self.send(HTTPStatus.OK, (Handler.web / name).read_bytes(), content_type)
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
        if self.path.split("?", 1)[0] == "/api/space" and game.snapshot.get("busy"):
            game.play_now()  # Without the lock: the request that searches holds it.
            return self.send(HTTPStatus.OK, game.snapshot)
        if not game.lock.acquire(blocking=False):
            return self.send(HTTPStatus.CONFLICT, dict(game.snapshot, error="dimwit is still thinking."))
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
                if move != "pass" and not is_vertex(move):
                    return self.send(HTTPStatus.BAD_REQUEST, {"error": "bad move"})
                error = game.play(move)
            elif path == "/api/undo":
                error = game.undo()
            elif path == "/api/redo":
                error = game.redo()
            elif path == "/api/space":
                error = game.space()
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
    N = args.size
    Handler.web = ROOT / "web" / args.ui
    Handler.game = Game(args)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"serving on http://{args.host}:{args.port}/ with {args.weights.name}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
