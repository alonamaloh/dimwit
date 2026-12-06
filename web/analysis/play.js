"use strict";
// The computer page: play Black, play White or two players, with the search's candidates, the visits,
// average score and prior of every move, and an ownership view of the board.

const COLUMNS = "ABCDEFGHJKLMNOPQRST";
const SVG = "http://www.w3.org/2000/svg";
const STARS = {
  9: ["C3", "G3", "E5", "C7", "G7"],
  13: ["D4", "K4", "G7", "D10", "K10"],
  19: ["D4", "K4", "Q4", "D10", "K10", "Q10", "D16", "K16", "Q16"],
};
const STONE_RADIUS = 0.47;  // In steps.
const LABEL_BAND = 3.2;     // Room for a label between the edge stones and the side of the board.

let N = 9, MARGIN = 7, STEP = (100 - 2 * MARGIN) / (N - 1);
let state = null;
let waiting = false;       // A request from this page is in flight.
let pendingMove = null;    // The stone shown while the server answers.
let pendingBoard = null;
let pendingCaptures = 0;
let hoverIndex = null;
let history = new Set();   // Every position so far (positional superko).
let historyKey = "";
// "plain", "ownership" or "critical", remembered by this browser across reloads.
let display = (() => {
  try { const v = localStorage.getItem("dimwit-display"); return v === "ownership" || v === "critical" ? v : "plain"; } catch { return "plain"; }
})();
function setDisplay(value) {
  display = value;
  try { localStorage.setItem("dimwit-display", value); } catch { /* Not remembered: fine. */ }
  render();
}
let pvMove = null;         // The candidate whose line is drawn on the board.
let boardCandidate = null; // The candidate under the pointer on the board, highlighted in the list.
let listHovered = false;   // While the pointer is on the list, its order holds still.
let listPointer = null;    // Where the pointer is on the list, to find its row again after a redraw.
const PV_MOVES = 12;       // How much of a candidate's line the board shows.
let message = null;

const $ = (id) => document.getElementById(id);

function layout() {
  MARGIN = Math.max(7, (50 + LABEL_BAND * (N - 1)) / N);
  STEP = (100 - 2 * MARGIN) / (N - 1);
}
const labelOffset = () => (MARGIN - STONE_RADIUS * STEP) / 2;

// Keeps the newest state from this server; an older answer that arrives late is ignored.
function setState(data) {
  if (state && data.boot === state.boot && data.version < state.version) return false;
  state = data;
  N = data.size;
  layout();
  const key = data.size + JSON.stringify(data.moves);
  if (key !== historyKey) {
    historyKey = key;
    pvMove = null;
    history = new Set();
    let board = Array(N * N).fill(".");
    history.add(board.join(""));
    for (const [color, move] of data.moves) {
      if (move === "pass") continue;
      board = place(board, toIndex(move), color).board || board;
      history.add(board.join(""));
    }
  }
  return true;
}

function neighbors(index) {
  const x = index % N, y = Math.floor(index / N), result = [];
  if (x > 0) result.push(index - 1);
  if (x < N - 1) result.push(index + 1);
  if (y > 0) result.push(index - N);
  if (y < N - 1) result.push(index + N);
  return result;
}

function chainAt(board, index) {
  const color = board[index], stones = new Set([index]), todo = [index];
  let free = false;
  while (todo.length) {
    for (const q of neighbors(todo.pop())) {
      if (board[q] === ".") free = true;
      else if (board[q] === color && !stones.has(q)) { stones.add(q); todo.push(q); }
    }
  }
  return { stones, free };
}

// The board after a stone is played and how many it captured; null if the point is taken or it is suicide.
function place(board, index, color) {
  if (board[index] !== ".") return { board: null, captured: 0 };
  const next = board.slice();
  next[index] = color;
  let captured = 0;
  for (const q of neighbors(index)) {
    if (next[q] === "." || next[q] === color) continue;
    const { stones, free } = chainAt(next, q);
    if (free) continue;
    for (const s of stones) next[s] = ".";
    captured += stones.size;
  }
  if (!chainAt(next, index).free) return { board: null, captured: 0 };
  return { board: next, captured };
}

function tryMove(index) {
  const played = place(state.board.split(""), index, state.to_move);
  if (played.board === null || history.has(played.board.join(""))) return null;
  return played;
}

const humanToMove = () => Boolean(state) && (state.human === "both" || state.to_move === state.human);
const myTurn = () => Boolean(state) && !state.over && !state.scoring && !state.busy && !waiting && humanToMove();

const point = (index) => [MARGIN + (index % N) * STEP, MARGIN + Math.floor(index / N) * STEP];
const toIndex = (vertex) => (N - Number(vertex.slice(1))) * N + COLUMNS.indexOf(vertex[0]);
const toVertex = (index) => COLUMNS[index % N] + String(N - Math.floor(index / N));
const colorName = (color) => (color === "B" ? "Black" : "White");
const other = (color) => (color === "B" ? "W" : "B");

// Scores and win rates come from Black's point of view.
function scoreText(score) {
  if (score === null || score === undefined) return "—";
  if (Math.abs(score) < 0.05) return "even";
  return score > 0 ? `B+${score.toFixed(1)}` : `W+${(-score).toFixed(1)}`;
}
const percent = (value, digits = 0) => (value === null || value === undefined ? "—" : `${(100 * value).toFixed(digits)}%`);

function element(name, attributes, parent) {
  const node = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (parent) parent.appendChild(node);
  return node;
}

// The search before the last move, shown only at the end of the game when the position on the board has none.
function lastMoveAnalysis() {
  if (!state || (state.future && state.future.length) || !state.moves.length) return null;
  const previous = state.previous_analysis;
  return previous && previous.ply === state.moves.length - 1 ? previous : null;
}

// The analysis of the position on the board, if it was searched.
const currentAnalysis = () => (state && state.analysis && state.analysis.ply === state.moves.length ? state.analysis : null);
// The position's mean ownership, or, while a candidate is pointed at, the mean over that candidate's subtree.
function ownershipShown() {
  if (previewPosition()) return null;
  const analysis = currentAnalysis();
  // A candidate pointed at in the list, or on the board: the mean over its subtree.
  const pointed = pvMove || boardCandidate;
  const row = pointed && analysis && analysis.moves.find((m) => m.move === pointed);
  if (row && row.ownership) return row.ownership;
  return (analysis && analysis.ownership) || null;  // Only the position on the board's own search.
}

function drawBoard() {
  const svg = element("svg", { viewBox: "0 0 100 100", role: "img", "aria-label": "Go board" });
  if (state && display === "ownership") drawOwnership(svg);
  if (state && display === "critical") drawCritical(svg);
  for (let i = 0; i < N; i++) {
    const c = MARGIN + i * STEP;
    element("line", { class: "grid", x1: MARGIN, y1: c, x2: 100 - MARGIN, y2: c }, svg);
    element("line", { class: "grid", x1: c, y1: MARGIN, x2: c, y2: 100 - MARGIN }, svg);
    element("text", { class: "coord", x: c, y: labelOffset() }, svg).textContent = COLUMNS[i];
    element("text", { class: "coord", x: labelOffset(), y: c }, svg).textContent = String(N - i);
  }
  for (const star of STARS[N] || []) {
    const [x, y] = point(toIndex(star));
    element("circle", { class: "star", cx: x, cy: y, r: 0.9 }, svg);
  }
  if (!state) return svg;

  const pendingStone = Boolean(pendingMove && pendingMove !== "pass" && pendingBoard);
  const preview = pendingMove ? null : previewPosition();
  const line = pendingMove || preview ? null : pvLine();
  const board = preview ? preview.board : line ? line.board : pendingStone ? pendingBoard.slice() : state.board.split("");
  const dead = new Set(line || preview ? [] : (state.dead || []).map(toIndex));
  board.forEach((color, index) => {
    if (color === ".") return;
    const [x, y] = point(index);
    const classes = ["stone", `stone-${color}`];
    if (dead.has(index)) classes.push("dead");
    if (line && line.numbers.has(index)) classes.push("pv-stone");  // A move of the line, not yet played.
    element("circle", { class: classes.join(" "), cx: x, cy: y, r: STEP * STONE_RADIUS }, svg);
    if (dead.has(index)) {
      const d = STEP * 0.2;
      element("line", { class: "cross", x1: x - d, y1: y - d, x2: x + d, y2: y + d }, svg);
      element("line", { class: "cross", x1: x - d, y1: y + d, x2: x + d, y2: y - d }, svg);
    }
  });
  // The likely-dead squares stay off a line's numbered stones, whose numbers they would hide.
  if (state && display === "ownership") drawStoneOwnership(svg, board, line ? line.numbers : null);
  if (line) {
    for (const [index, number] of line.numbers) {
      const [x, y] = point(index);
      element("text", { class: `pv-text-${board[index]}`, x, y }, svg).textContent = String(number);
    }
  }

  const last = preview ? preview.last : line ? null : pendingStone ? pendingMove : pendingMove ? null : state.last;
  if (last && last !== "pass") {
    const index = toIndex(last);
    const [x, y] = point(index);
    element("circle", { class: `last-${board[index]}`, cx: x, cy: y, r: STEP * 0.22 }, svg);
  }
  // The circle also shows dimwit's choice while it searches (once the server has your move).
  const caughtUp = !pendingMove || (state.moves.length && state.moves[state.moves.length - 1][1] === pendingMove);
  if (caughtUp && !line && !preview) drawCandidates(svg, board);

  const ghost = element("g", { class: "ghost-layer" }, svg);
  drawGhost(ghost);
  return svg;
}

// Each point's cell shaded by its expected owner: black for Black, white for White, stronger when surer.
function drawOwnership(svg) {
  const owner = ownershipShown();
  if (!owner) return;
  owner.forEach((value, index) => {
    if (Math.abs(value) < 0.05) return;
    const [x, y] = point(index);
    element("rect", {
      class: value > 0 ? "own-B" : "own-W", x: x - STEP / 2, y: y - STEP / 2, width: STEP, height: STEP,
      "fill-opacity": (value > 0 ? 0.55 : 0.75) * Math.min(1, Math.abs(value)),
    }, svg);
  });
}

// Critical points: each point's cell shaded by how much its fate goes with the result across the lines the search
// read (the covariance of its ownership with the value, on a fixed scale capped at 1, so a quiet position shows
// little). Orange where owning it goes
// with doing well, as for a group the game turns on; blue in the rare opposite case.
function drawCritical(svg) {
  if (previewPosition()) return;
  const analysis = currentAnalysis();
  const critical = analysis && analysis.critical;
  if (!critical) return;
  critical.forEach((value, index) => {
    if (Math.abs(value) < 0.08) return;
    const [x, y] = point(index);
    element("rect", {
      class: value > 0 ? "crit-pos" : "crit-neg", x: x - STEP / 2, y: y - STEP / 2, width: STEP, height: STEP,
      "fill-opacity": 0.75 * Math.min(1, Math.abs(value)),
    }, svg);
  });
}

// On a stone the other side is expected to own, a square in the owner's color: the stone is likely dead.
function drawStoneOwnership(svg, board, skip) {
  const owner = ownershipShown();
  if (!owner) return;
  board.forEach((color, index) => {
    if (color === "." || !owner[index] || (skip && skip.has(index))) return;
    const value = owner[index], mine = color === "B" ? value : -value;
    if (mine > -0.3) return;
    const [x, y] = point(index), size = STEP * 0.36 * Math.min(1, -mine);
    element("rect", { class: color === "B" ? "own-W" : "own-B", x: x - size / 2, y: y - size / 2, width: size, height: size }, svg);
  });
}

// The candidate's line as a sequence: its moves numbered on top of the position it was searched in, nothing
// captured. It stops before a move onto a point already taken (after a capture within the line).
function pvLine() {
  if (!pvMove || !state) return null;
  const analysis = currentAnalysis() || lastMoveAnalysis();
  const row = analysis && analysis.moves.find((m) => m.move === pvMove);
  if (!row) return null;
  const board = Array(N * N).fill(".");
  for (const [color, move] of state.moves.slice(0, analysis.ply)) {
    if (move === "pass") continue;
    const played = place(board, toIndex(move), color).board;
    if (played) board.splice(0, board.length, ...played);
  }
  const numbers = new Map();
  let color = analysis.to_move;
  const line = [row.move, ...row.pv].slice(0, PV_MOVES);
  for (let i = 0; i < line.length; i++, color = other(color)) {
    if (line[i].toLowerCase() === "pass") continue;
    const index = toIndex(line[i]);
    if (board[index] !== ".") break;
    board[index] = color;
    numbers.set(index, i + 1);
  }
  return { board, numbers, move: row.move };
}

// The search's most visited move, circled.
function drawCandidates(svg, board) {
  const analysis = currentAnalysis();
  if (!analysis) return;
  if (state.over || state.scoring) return;
  const top = analysis.moves[0];
  if (!top || top.move === "pass" || !top.visits) return;
  const [x, y] = point(toIndex(top.move));
  element("circle", { class: "top-move", cx: x, cy: y, r: STEP * STONE_RADIUS }, svg);
}

function drawGhost(ghost) {
  ghost.replaceChildren();
  if (hoverIndex === null || !myTurn() || !tryMove(hoverIndex)) return;
  const [x, y] = point(hoverIndex);
  element("circle", { class: `stone stone-${state.to_move} ghost`, cx: x, cy: y, r: STEP * STONE_RADIUS }, ghost);
}

function setHover(index, ghost) {
  if (index === hoverIndex) return;
  hoverIndex = index;
  drawGhost(ghost);
}

function boardIndex(event, svg) {
  const matrix = svg.getScreenCTM();
  if (!matrix) return null;
  const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
  const x = Math.round((p.x - MARGIN) / STEP), y = Math.round((p.y - MARGIN) / STEP);
  if (x < 0 || x >= N || y < 0 || y >= N) return null;
  return y * N + x;
}

function onPointerMove(event, svg, ghost) {
  if (event.pointerType !== "mouse" && event.pointerType !== "pen") return;
  const index = myTurn() ? boardIndex(event, svg) : null;
  setHover(index !== null && tryMove(index) ? index : null, ghost);
  // The candidate under the pointer, highlighted in the list.
  const at = boardIndex(event, svg);
  const vertex = at === null ? null : toVertex(at);
  const analysis = currentAnalysis();
  const candidate = analysis && vertex && analysis.moves.some((m) => m.move === vertex) ? vertex : null;
  if (candidate !== boardCandidate) {
    boardCandidate = candidate;
    for (const row of document.querySelectorAll("#candidates tbody tr")) {
      row.classList.toggle("on", row.dataset.move === boardCandidate || row.dataset.move === pvMove);
    }
    // In the ownership view the shading follows the candidate under the pointer.
    if (display === "ownership") $("board").replaceChildren(drawBoard());
  }
}

function resultText(result) {
  if (result === "Draw") return "a draw";
  const how = result.slice(2) === "R" ? "by resignation" : `by ${result.slice(2)} points`;
  return `${colorName(result[0])} wins ${how}`;
}

function cell(text, className) {
  const td = document.createElement("td");
  td.textContent = text;
  if (className) td.className = className;
  return td;
}

const ROW_SLIDE_MS = 360;
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const rowAnimations = new Map();

// The search's candidates. Rows are kept per move, so when the order changes each one slides from where it
// was to where it goes (as on Tumbleweed's analysis page).
function renderCandidates() {
  const body = $("candidates").tBodies[0];
  // The search of the position on the board. At the end of the game, an unsearched position shows the search
  // before the last move instead (what dimwit was thinking when it played); elsewhere the list stays empty.
  const current = currentAnalysis();
  const previous = current ? null : lastMoveAnalysis();
  const analysis = current || previous;
  const played = previous ? state.moves[state.moves.length - 1][1] : null;
  if (!analysis) {
    for (const [, animation] of rowAnimations) animation.cancel();
    rowAnimations.clear();
    body.replaceChildren();
    $("cand-note").textContent = "";
    $("pv").textContent = "";
    return;
  }
  const searching = current && state.analyzing;
  $("cand-note").textContent = `${analysis.visits.toLocaleString()} visits${current && (searching || state.busy) ? ", searching…" : ""}`;

  const oldRows = Array.from(body.rows);
  const byMove = new Map(oldRows.map((row) => [row.dataset.move, row]));
  // While the pointer is on the list, rows keep their places (new ones join at the end).
  const ranked = analysis.moves.map((m, rank) => ({ ...m, rank }));
  const order = listHovered && oldRows.length && oldRows.every((row) => ranked.some((m) => m.move === row.dataset.move))
    ? [...oldRows.map((row) => ranked.find((m) => m.move === row.dataset.move)),
       ...ranked.filter((m) => !byMove.has(m.move))]
    : ranked;
  const reordered = oldRows.length !== order.length || order.some((m, i) => oldRows[i].dataset.move !== m.move);
  const animate = reordered && !reducedMotion.matches;
  // Where each row is now (mid-slide included), before the reorder.
  const oldTops = animate ? new Map(oldRows.map((row) => [row.dataset.move, row.getBoundingClientRect().top])) : null;
  for (const [, animation] of rowAnimations) animation.cancel();
  rowAnimations.clear();
  const wanted = new Set(order.map((m) => m.move));
  for (const row of oldRows) if (!wanted.has(row.dataset.move)) row.remove();
  const rows = order.map((m, index) => {
    const rank = m.rank;
    let tr = byMove.get(m.move);
    if (!tr) {
      tr = document.createElement("tr");
      tr.dataset.move = m.move;
    }
    tr.classList.toggle("on", m.move === pvMove || m.move === boardCandidate);
    // The cells are updated in place, so a press on one is not lost to a redraw.
    const texts = [`${rank + 1}. ${m.move}`, m.visits.toLocaleString(), scoreText(m.score), percent(m.winrate), percent(m.prior, 1)];
    while (tr.cells.length < texts.length) tr.append(document.createElement("td"));
    texts.forEach((text, i) => { if (tr.cells[i].textContent !== text) tr.cells[i].textContent = text; });
    tr.cells[0].className = m.move === played ? "played" : rank === 0 ? "best" : "";
    tr.title = `Line: ${[m.move, ...m.pv].join(" ")}`;
    if (body.rows[index] !== tr) body.insertBefore(tr, body.rows[index] || null);
    return tr;
  });
  if (animate) {
    // Measure all new positions first, then start the slides.
    const slides = rows.map((row) => ({ row, delta: oldTops.get(row.dataset.move) - row.getBoundingClientRect().top }));
    for (const { row, delta } of slides) {
      if (!Number.isFinite(delta) || Math.abs(delta) < 0.5 || typeof row.animate !== "function") continue;
      row.style.zIndex = delta > 0 ? "2" : "1";  // Rising rows pass over falling ones.
      const animation = row.animate([{ transform: `translateY(${delta}px)` }, { transform: "translateY(0)" }],
        { duration: ROW_SLIDE_MS, easing: "cubic-bezier(.2,.7,.2,1)" });
      rowAnimations.set(row, animation);
      animation.onfinish = () => { row.style.zIndex = ""; rowAnimations.delete(row); };
    }
  }
  const row = pvMove && analysis.moves.find((m) => m.move === pvMove);
  $("pv").textContent = row ? `Line: ${[row.move, ...row.pv].slice(0, PV_MOVES).join(" ")}` :
    "Point at a candidate to see its line on the board.";
}

// The search's score at every searched position, from Black's side, by the number of moves played.
let chartHover = null;  // The move number under the pointer.
let previewPly = null;  // While the pointer is on the chart: the position the board shows instead.

// The position after previewPly moves of the game, the moves to redo included; null when not previewing.
function previewPosition() {
  if (previewPly === null || !state || previewPly === state.moves.length) return null;
  const game = [...state.moves, ...(state.future || [])].slice(0, previewPly);
  let board = Array(N * N).fill(".");
  for (const [color, move] of game) if (move !== "pass") board = place(board, toIndex(move), color).board || board;
  return { board, last: game.length ? game[game.length - 1][1] : null };
}

// Redraws the board and its caption alone (the chart under the pointer stays).
function showPreview(ply) {
  if (ply === previewPly) return;
  previewPly = ply;
  $("board").replaceChildren(drawBoard());
  renderEstimate();
}
function renderChart() {
  const box = $("score-chart");
  // Older servers send no score_history: then each played move's average score in the search before it.
  const series = !state ? [] : state.score_history ? state.score_history :
    state.move_stats.filter((m) => m.analyzed && m.score !== null).map((m) => ({
      ply: m.ply, score: m.score, winrate: m.winrate, to_move: other(m.color), visits: m.visits }));
  const points = series.filter((p) => p.score !== null);
  const W = Math.max(200, box.clientWidth), H = box.clientHeight || 180;
  const left = 34, right = 8, top = 8, bottom = 20;
  const svg = element("svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": points.length ? `Search score by move, ${points.length} searched positions, latest ${scoreText(points[points.length - 1].score)}` : "Search score by move: nothing searched yet" });
  const moves = state ? state.moves.length : 0;
  const total = state && state.total_moves !== undefined ? state.total_moves : moves;
  const xMax = Math.max(10, total, ...points.map((p) => p.ply));
  const limit = Math.max(5, ...points.map((p) => Math.abs(p.score)));
  const yMax = Math.ceil(limit / 5) * 5;
  const x = (ply) => left + (W - left - right) * ply / xMax;
  const y = (score) => top + (H - top - bottom) * (yMax - score) / (2 * yMax);
  for (const value of [yMax, yMax / 2, 0, -yMax / 2, -yMax]) {
    element("line", { class: value === 0 ? "zero" : "axis", x1: left, x2: W - right, y1: y(value), y2: y(value) }, svg);
    element("text", { class: "tick", x: left - 5, y: y(value) + 4, "text-anchor": "end" }, svg).textContent =
      value === 0 ? "0" : value > 0 ? `B+${value}` : `W+${-value}`;
  }
  const step = xMax <= 20 ? 5 : xMax <= 60 ? 10 : 20;
  for (let ply = 0; ply <= xMax; ply += step) {
    element("text", { class: "tick", x: x(ply), y: H - 5, "text-anchor": "middle" }, svg).textContent = String(ply);
  }
  element("line", { class: "now", x1: x(moves), x2: x(moves), y1: top, y2: H - bottom }, svg);
  if (points.length) {
    const line = points.map((p, i) => `${i ? "L" : "M"}${x(p.ply).toFixed(1)},${y(p.score).toFixed(1)}`).join("");
    const base = `L${x(points[points.length - 1].ply).toFixed(1)},${y(0).toFixed(1)}L${x(points[0].ply).toFixed(1)},${y(0).toFixed(1)}Z`;
    element("path", { class: "area-B", d: line + base, "clip-path": "url(#above)" }, svg);
    element("path", { class: "area-W", d: line + base, "clip-path": "url(#below)" }, svg);
    const defs = element("defs", {}, svg);
    element("rect", { x: 0, y: 0, width: W, height: y(0) }, element("clipPath", { id: "above" }, defs));
    element("rect", { x: 0, y: y(0), width: W, height: H - y(0) }, element("clipPath", { id: "below" }, defs));
    const past = points.filter((p) => p.ply <= moves), ahead = points.filter((p) => p.ply >= moves);
    const path = (list) => list.map((p, i) => `${i ? "L" : "M"}${x(p.ply).toFixed(1)},${y(p.score).toFixed(1)}`).join("");
    if (past.length) element("path", { class: "line", d: path(past) }, svg);
    if (ahead.length > 1) element("path", { class: "line future", d: path(ahead) }, svg);
    for (const p of points) {
      element("circle", { class: p.ply > moves ? "dot future" : "dot", cx: x(p.ply), cy: y(p.score), r: points.length > 60 ? 1.8 : 2.6 }, svg);
    }
  }
  const hoverLayer = element("g", {}, svg);
  const showHover = () => {
    hoverLayer.replaceChildren();
    const hovered = chartHover === null ? null : points.reduce((best, p) =>
      (best === null || Math.abs(p.ply - chartHover) < Math.abs(best.ply - chartHover) ? p : best), null);
    if (hovered) {
      element("line", { class: "cursor", x1: x(hovered.ply), x2: x(hovered.ply), y1: top, y2: H - bottom }, hoverLayer);
      element("circle", { class: "dot", cx: x(hovered.ply), cy: y(hovered.score), r: 4.5 }, hoverLayer);
    }
  };
  showHover();
  svg.addEventListener("pointermove", (event) => {
    const r = svg.getBoundingClientRect();
    const px = (event.clientX - r.left) * W / r.width;
    const ply = Math.round((px - left) / (W - left - right) * xMax);
    if (ply !== chartHover) { chartHover = ply; showHover(); showPreview(Math.max(0, Math.min(total, ply))); }
  });
  svg.addEventListener("pointerleave", () => { chartHover = null; showHover(); showPreview(null); });
  svg.addEventListener("click", (event) => {
    if (!state || state.busy || waiting) return;
    const r = svg.getBoundingClientRect();
    const px = (event.clientX - r.left) * W / r.width;
    const ply = Math.max(0, Math.min(total, Math.round((px - left) / (W - left - right) * xMax)));
    if (ply !== moves) request("/api/goto", { ply });
  });
  box.replaceChildren(svg);
}

// The candidate row under a still pointer can change (a move played, rows updated): find it again.
function refreshListHover() {
  if (!listHovered || !listPointer) return false;
  const at = document.elementFromPoint(listPointer[0], listPointer[1]);
  const row = at && at.closest("#candidates tbody tr");
  const move = row ? row.dataset.move : null;
  if (move === pvMove) return false;
  pvMove = move;
  return true;
}

function render() {
  renderOnce();
  if (refreshListHover()) renderOnce();
}

function renderOnce() {
  $("board").replaceChildren(drawBoard());
  const status = $("status");
  status.className = "status";
  if (!state) {
    status.textContent = message || "Connecting…";
    return;
  }
  const thinking = state.busy || (waiting && pendingMove !== null);
  if (message) {
    status.textContent = message;
    status.classList.add("error");
  } else if (state.over) {
    status.textContent = `Game over: ${resultText(state.result)}`;
  } else if (state.scoring) {
    status.textContent = `Both passed. With the × stones dead: ${resultText(state.proposed)}`;
  } else if (waiting && !pendingMove && !state.busy) {
    status.textContent = "Working…";
    status.classList.add("thinking");
  } else if (thinking) {
    status.textContent = "dimwit is thinking…";
    status.classList.add("thinking");
  } else if (humanToMove()) {
    const passed = state.last === "pass" && state.moves.length > 0 ? `${colorName(other(state.to_move))} passed. ` : "";
    status.textContent = `${passed}${colorName(state.to_move)} to move`;
  } else {
    status.textContent = `dimwit (${colorName(state.to_move)}) to move`;
  }

  renderEstimate();
  const captures = { ...state.captures };
  if (pendingBoard) captures[state.to_move] += pendingCaptures;
  $("captures").textContent = `Captures: Black ${captures.B}, White ${captures.W}`;
  renderSides();
}

// The caption under the board: the search's estimate, or which position the chart is previewing.
function renderEstimate() {
  const estimate = $("estimate");
  if (!state) return;
  if (previewPosition()) {
    const ahead = previewPly > state.moves.length ? ", ahead (to redo)" : "";
    estimate.replaceChildren(Object.assign(document.createElement("strong"), { textContent: `Previewing move ${previewPly}` }),
      `${ahead}: move off the chart to return, or click to go there`);
    return;
  }
  const analysis = currentAnalysis();
  if (analysis && analysis.score !== null) {
    const strong = (text) => Object.assign(document.createElement("strong"), { textContent: text });
    estimate.replaceChildren("Search: ", strong(scoreText(analysis.score)),
      analysis.winrate !== null ? `, Black wins ${percent(analysis.winrate)}` : "",
      currentAnalysis() ? "" : ` (before move ${analysis.ply + 1})`);
  } else {
    estimate.textContent = "";
  }
}

// The side panel: who plays, the buttons, the candidates and the chart.
function renderSides() {

  $("scoring").hidden = !state.scoring;
  $("accept").disabled = $("dispute").disabled = !state.scoring || state.busy || waiting;
  $("pass").disabled = !myTurn();
  $("resign").disabled = !myTurn();
  $("undo").disabled = state.busy || waiting || !state.moves.length;
  $("redo").disabled = state.busy || waiting || !(state.future && state.future.length);
  $("auto").checked = Boolean(state.auto_analyze) || state.human === "both";
  $("auto").disabled = state.busy || waiting || state.human === "both";
  $("new-game").disabled = state.busy || waiting;
  $("load-sgf").disabled = state.busy || waiting;
  const sizes = state.sizes || [state.size];
  $("sizes").hidden = sizes.length < 2;
  for (const size of [9, 13, 19]) {
    $(`size-${size}`).hidden = !sizes.includes(size);
    $(`size-${size}`).disabled = state.busy || waiting;
    $(`size-${size}`).setAttribute("aria-pressed", String(state.size === size));
  }
  // The buttons name dimwit's side: "dimwit Black" means the person plays White.
  for (const [id, human] of [["mode-dimwit-black", "W"], ["mode-dimwit-white", "B"], ["mode-both", "both"]]) {
    $(id).disabled = state.busy || waiting;
    $(id).setAttribute("aria-pressed", String(state.human === human));
  }
  $("show-plain").setAttribute("aria-pressed", String(display === "plain"));
  $("show-owner").setAttribute("aria-pressed", String(display === "ownership"));
  $("show-critical").setAttribute("aria-pressed", String(display === "critical"));
  // Only engines that compute critical points offer the view.
  if (state.analysis && state.analysis.critical) $("show-critical").hidden = false;
  renderCandidates();
  renderChart();
  $("note").textContent = `${N}×${N}, komi ${state.komi}, area scoring` +
    (state.strict ? " (Tromp-Taylor: stones on the board at the end count)" :
     "; after two passes you accept or dispute the dead stones") +
    `. dimwit searches about ${state.seconds} seconds per move. Scores and win rates are from Black's side.`;
}

async function request(path, body) {
  waiting = true;
  message = null;
  render();
  try {
    const response = await fetch(path, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}),
    });
    const data = await response.json();
    if (data && data.board !== undefined) setState(data);
    message = data && data.error ? data.error : null;
  } catch (error) {
    message = "Lost the connection to the computer.";
  } finally {
    waiting = false;
    pendingMove = null;
    pendingBoard = null;
    pendingCaptures = 0;
    render();
  }
}

function onBoardClick(event, svg) {
  if (!myTurn()) return;
  const index = boardIndex(event, svg);
  if (index === null || state.board[index] !== ".") return;
  const played = tryMove(index);
  if (!played) {
    message = "That move is not allowed.";
    render();
    return;
  }
  playVertex(toVertex(index));
}

// Plays a move for the side to move, from a board click or a candidate in the list.
function playVertex(vertex) {
  if (!myTurn()) return;
  if (vertex === "pass") {
    pendingMove = "pass";
    request("/api/move", { move: "pass" });
    return;
  }
  const played = tryMove(toIndex(vertex));
  if (!played) {
    message = "That move is not allowed.";
    render();
    return;
  }
  hoverIndex = null;
  pvMove = null;
  boardCandidate = null;
  pendingMove = vertex;
  pendingBoard = played.board;
  pendingCaptures = played.captured;
  request("/api/move", { move: vertex });
}

// Polls often, also while a request is pending, so the search's progress shows as it goes. The next poll
// waits twice the last round trip (250 ms to 2 s), so a slow connection is asked less often.
let polling = false;
let pollDelay = 400;
async function poll() {
  if (polling) return;
  polling = true;
  const began = performance.now();
  try {
    const response = await fetch("/api/state", { cache: "no-store" });
    const data = await response.json();
    const changed = !state || data.version !== state.version || data.boot !== state.boot;
    if (setState(data) && changed) {
      if (message === "Lost the connection to the computer.") message = null;
      render();
    }
    pollDelay = Math.min(2000, Math.max(250, 2 * (performance.now() - began)));
  } catch (error) {
    pollDelay = 2000;
    if (!waiting) {
      message = "Lost the connection to the computer.";
      render();
    }
  } finally {
    polling = false;
  }
}

function pollLoop() {
  poll().finally(() => setTimeout(pollLoop, pollDelay));
}

// The board's SVG is redrawn with every update (several times a second), so its events are handled on the
// container, which stays, and a move is played when the button goes down: a click whose press and release
// land on two different drawings would be dropped by the browser.
const boardSvg = () => $("board").querySelector("svg");
const ghostLayer = () => $("board").querySelector(".ghost-layer");
$("board").addEventListener("pointerdown", (event) => {
  if (event.button !== 0 || !boardSvg()) return;
  onBoardClick(event, boardSvg());
});
$("board").addEventListener("pointermove", (event) => {
  if (boardSvg()) onPointerMove(event, boardSvg(), ghostLayer());
});
$("board").addEventListener("pointerleave", () => {
  if (ghostLayer()) setHover(null, ghostLayer());
  if (boardCandidate) {
    boardCandidate = null;
    for (const row of document.querySelectorAll("#candidates tbody tr")) row.classList.toggle("on", row.dataset.move === pvMove);
    if (display === "ownership") $("board").replaceChildren(drawBoard());
  }
});

$("accept").addEventListener("click", () => request("/api/accept"));
$("dispute").addEventListener("click", () => request("/api/dispute"));
$("pass").addEventListener("click", () => { pendingMove = "pass"; request("/api/move", { move: "pass" }); });
// The row under the pointer, found from where the pointer is (rows may have moved under it).
$("candidates").tBodies[0].addEventListener("pointermove", (event) => {
  listHovered = true;
  listPointer = [event.clientX, event.clientY];
  const row = event.target.closest("tr");
  const move = row ? row.dataset.move : null;
  if (move && move !== pvMove) { pvMove = move; render(); }
});
// A candidate is played when the button goes down on its row (handled here, on the list, which stays).
$("candidates").tBodies[0].addEventListener("pointerdown", (event) => {
  if (event.button !== 0 || !currentAnalysis()) return;
  const row = event.target.closest("tr");
  if (row && row.dataset.move) playVertex(row.dataset.move);
});
$("candidates").tBodies[0].addEventListener("pointerleave", () => {
  listHovered = false;
  pvMove = null;
  render();
});
$("undo").addEventListener("click", () => request("/api/undo"));
$("redo").addEventListener("click", () => request("/api/redo"));
// Keys (not while typing or with a modifier): left/right undo and redo, Home/End go to the start and the end,
// P passes, and space makes dimwit play now.
document.addEventListener("keydown", (event) => {
  if (event.altKey || event.ctrlKey || event.metaKey || (event.shiftKey && event.key !== "P")) return;
  if (event.target.closest("input, textarea, select, dialog")) return;
  if (event.key === " ") {
    // Space: dimwit plays now. During its search, its top move so far; on a person's turn it takes the side to
    // move (with two players, the search's top move is played).
    event.preventDefault();
    if (!state || state.over || state.scoring) return;
    if (state.busy) {
      fetch("/api/space", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" }).catch(() => {});
    } else if (!waiting) {
      request("/api/space");
    }
    return;
  }
  if ((event.key === "Home" || event.key === "End") && state && !state.busy && !waiting) {
    // Home: the start of the game; End: the last move that can be redone.
    event.preventDefault();
    const ply = event.key === "Home" ? 0 : state.total_moves;
    if (ply !== state.moves.length) request("/api/goto", { ply });
    return;
  }
  if (event.key === "p" || event.key === "P") {
    event.preventDefault();
    if (!$("pass").disabled) $("pass").click();
    return;
  }
  const button = event.key === "ArrowLeft" ? $("undo") : event.key === "ArrowRight" ? $("redo") : null;
  if (!button) return;
  event.preventDefault();
  if (!button.disabled) button.click();
});
$("auto").addEventListener("change", () => request("/api/auto_analyze", { on: $("auto").checked }));
$("resign").addEventListener("click", () => {
  if (confirm(`Resign for ${colorName(state.to_move)}?`)) request("/api/resign");
});
$("show-plain").addEventListener("click", () => setDisplay("plain"));
$("show-owner").addEventListener("click", () => setDisplay("ownership"));
$("show-critical").addEventListener("click", () => setDisplay("critical"));
// Load: a small window to choose a file or type or paste SGF text. The server opens the game with two players,
// at its last move, in the game of its board size.
function loadSgf(text) {
  if (!text.trim()) return;
  $("load-dialog").close();
  $("sgf-text").value = "";
  request("/api/load", { sgf: text });
}
$("load-sgf").addEventListener("click", () => { $("load-dialog").showModal(); $("sgf-text").focus(); });
$("load-cancel").addEventListener("click", () => $("load-dialog").close());
$("load-go").addEventListener("click", () => loadSgf($("sgf-text").value));
$("load-file").addEventListener("click", () => $("sgf-file").click());
$("sgf-file").addEventListener("change", async () => {
  const file = $("sgf-file").files[0];
  $("sgf-file").value = "";
  if (!file) return;
  if (file.size > 400000) { message = "That file is too large for a game record."; $("load-dialog").close(); render(); return; }
  loadSgf(await file.text());
});

// Save: a Save dialog where the browser has one (Chrome), else a download.
$("save-sgf").addEventListener("click", async () => {
  let text;
  try {
    const response = await fetch("/api/sgf", { cache: "no-store" });
    if (!response.ok) throw new Error(String(response.status));
    text = await response.text();
  } catch (error) {
    message = "Could not get the game from the computer.";
    render();
    return;
  }
  const stamp = new Date().toISOString().slice(0, 16).replace(/[-:T]/g, "");
  const name = `dimwit_${N}x${N}_${stamp}.sgf`;
  if (window.showSaveFilePicker) {
    try {
      const handle = await window.showSaveFilePicker({
        suggestedName: name, types: [{ description: "Go game (SGF)", accept: { "application/x-go-sgf": [".sgf"] } }],
      });
      const writable = await handle.createWritable();
      await writable.write(text);
      await writable.close();
      return;
    } catch (error) {
      if (error && error.name === "AbortError") return;  // The dialog was cancelled.
    }
  }
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], { type: "application/x-go-sgf" }));
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
});

for (const size of [9, 13, 19]) {
  $(`size-${size}`).addEventListener("click", () => {
    if (state && state.size !== size) request("/api/size", { size });
  });
}

$("new-game").addEventListener("click", () => {
  if (state && state.moves.length > 0 && !state.over && !confirm("Start a new game?")) return;
  // Two players stay two players; otherwise you play Black.
  request("/api/new", { color: state && state.human === "both" ? "both" : "B" });
});
for (const [id, human] of [["mode-dimwit-black", "W"], ["mode-dimwit-white", "B"], ["mode-both", "both"]]) {
  // The highlighted side again lets dimwit move when it is waiting at its turn.
  $(id).addEventListener("click", () => request("/api/mode", { human }));
}

window.addEventListener("resize", () => { if (state) renderChart(); });
render();
pollLoop();
