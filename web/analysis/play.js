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
const CANDIDATES_ON_BOARD = 8;

let N = 9, MARGIN = 7, STEP = (100 - 2 * MARGIN) / (N - 1);
let state = null;
let waiting = false;       // A request from this page is in flight.
let pendingMove = null;    // The stone shown while the server answers.
let pendingBoard = null;
let pendingCaptures = 0;
let hoverIndex = null;
let history = new Set();   // Every position so far (positional superko).
let historyKey = "";
let display = "plain";     // "plain" or "ownership".
let pvMove = null;         // The candidate whose line is drawn on the board.
let boardCandidate = null; // The candidate under the pointer on the board, highlighted in the list.
let message = null;

const $ = (id) => document.getElementById(id);

function layout() {
  MARGIN = Math.max(7, (50 + LABEL_BAND * (N - 1)) / N);
  STEP = (100 - 2 * MARGIN) / (N - 1);
}
const labelOffset = () => (MARGIN - STONE_RADIUS * STEP) / 2;

function setState(data) {
  state = data;
  N = data.size;
  layout();
  const key = JSON.stringify(data.moves);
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

// The analysis of the position on the board, if it was searched.
const currentAnalysis = () => (state && state.analysis && state.analysis.ply === state.moves.length ? state.analysis : null);
function ownershipShown() {
  const analysis = currentAnalysis() || (state && state.previous_analysis);
  return (analysis && analysis.ownership) || (state && state.ownership) || null;
}

function drawBoard() {
  const svg = element("svg", { viewBox: "0 0 100 100", role: "img", "aria-label": "Go board" });
  if (state && display === "ownership") drawOwnership(svg);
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
  const board = pendingStone ? pendingBoard.slice() : state.board.split("");
  const dead = new Set((state.dead || []).map(toIndex));
  board.forEach((color, index) => {
    if (color === ".") return;
    const [x, y] = point(index);
    const classes = ["stone", `stone-${color}`];
    if (dead.has(index)) classes.push("dead");
    element("circle", { class: classes.join(" "), cx: x, cy: y, r: STEP * STONE_RADIUS }, svg);
    if (dead.has(index)) {
      const d = STEP * 0.2;
      element("line", { class: "cross", x1: x - d, y1: y - d, x2: x + d, y2: y + d }, svg);
      element("line", { class: "cross", x1: x - d, y1: y + d, x2: x + d, y2: y - d }, svg);
    }
  });
  if (state && display === "ownership") drawStoneOwnership(svg, board);

  const last = pendingStone ? pendingMove : pendingMove ? null : state.last;
  if (last && last !== "pass") {
    const index = toIndex(last);
    const [x, y] = point(index);
    element("circle", { class: `last-${board[index]}`, cx: x, cy: y, r: STEP * 0.22 }, svg);
  }
  if (!pendingMove) drawCandidates(svg, board);

  const ghost = element("g", { class: "ghost-layer" }, svg);
  drawGhost(ghost);
  svg.addEventListener("click", (event) => onBoardClick(event, svg));
  svg.addEventListener("pointermove", (event) => onPointerMove(event, svg, ghost));
  svg.addEventListener("pointerleave", () => {
    setHover(null, ghost);
    if (boardCandidate) {
      boardCandidate = null;
      for (const row of document.querySelectorAll("#candidates tbody tr")) row.classList.toggle("on", row.dataset.move === pvMove);
    }
  });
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

// On a stone the other side is expected to own, a square in the owner's color: the stone is likely dead.
function drawStoneOwnership(svg, board) {
  const owner = ownershipShown();
  if (!owner) return;
  board.forEach((color, index) => {
    if (color === "." || !owner[index]) return;
    const value = owner[index], mine = color === "B" ? value : -value;
    if (mine > -0.3) return;
    const [x, y] = point(index), size = STEP * 0.36 * Math.min(1, -mine);
    element("rect", { class: color === "B" ? "own-W" : "own-B", x: x - size / 2, y: y - size / 2, width: size, height: size }, svg);
  });
}

// The search's top candidates as numbered marks (1 is the most visited), or one candidate's line.
function drawCandidates(svg, board) {
  const analysis = currentAnalysis();
  if (!analysis) return;
  if (pvMove) {
    const row = analysis.moves.find((m) => m.move === pvMove);
    if (!row) return;
    if (row.move !== "pass") {
      const [cx, cy] = point(toIndex(row.move));
      element("circle", { class: "cand-ring", cx, cy, r: STEP * 0.55 }, svg);
    }
    let color = analysis.to_move;
    const seen = new Set();
    row.pv.forEach((vertex, i) => {
      if (vertex !== "PASS" && vertex !== "pass" && !seen.has(vertex) && board[toIndex(vertex)] === ".") {
        seen.add(vertex);
        const [x, y] = point(toIndex(vertex));
        element("circle", { class: `pv-${color}`, cx: x, cy: y, r: STEP * STONE_RADIUS }, svg);
        element("text", { class: `pv-text-${color}`, x, y }, svg).textContent = String(i + 1);
      }
      color = other(color);
    });
    return;
  }
  if (!humanToMove() || state.over) return;
  analysis.moves.slice(0, CANDIDATES_ON_BOARD).forEach((m, rank) => {
    if (m.move === "pass" || !m.visits) return;
    const [x, y] = point(toIndex(m.move));
    element("circle", { class: rank === 0 ? "cand best" : "cand", cx: x, cy: y, r: STEP * 0.3 }, svg);
    element("text", { class: "cand-text", x, y }, svg).textContent = String(rank + 1);
  });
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
    if (boardCandidate) {
      const row = document.querySelector(`#candidates tbody tr[data-move="${boardCandidate}"]`);
      if (row) row.scrollIntoView({ block: "nearest" });
    }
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

function renderCandidates() {
  const body = $("candidates").tBodies[0];
  const current = currentAnalysis();
  const previous = !current && state ? state.previous_analysis : null;
  const analysis = current || previous;
  const played = previous ? state.moves[state.moves.length - 1][1] : null;
  if (!analysis) {
    body.replaceChildren();
    $("cand-note").textContent = state && !state.over ? "not searched yet: press Analyze" : "";
    $("pv").textContent = "";
    return;
  }
  $("cand-note").textContent = current
    ? `${colorName(analysis.to_move)} to move, ${analysis.visits} visits`
    : `before move ${analysis.ply + 1}, ${colorName(analysis.to_move)} played ${played}`;
  body.replaceChildren(...analysis.moves.map((m, rank) => {
    const tr = document.createElement("tr");
    tr.dataset.move = m.move;
    if (m.move === pvMove || m.move === boardCandidate) tr.classList.add("on");
    tr.append(cell(`${rank + 1}. ${m.move}`, m.move === played ? "played" : rank === 0 ? "best" : ""),
      cell(String(m.visits)), cell(scoreText(m.score)), cell(percent(m.winrate)), cell(percent(m.prior, 1)));
    if (current) {
      tr.addEventListener("mouseenter", () => { if (pvMove !== m.move) { pvMove = m.move; render(); } });
      tr.addEventListener("click", () => playVertex(m.move));
    }
    tr.title = m.pv.length ? `Line: ${m.pv.join(" ")}` : "";
    return tr;
  }));
  const row = pvMove && analysis.moves.find((m) => m.move === pvMove);
  $("pv").textContent = row ? `Line after ${row.move}: ${row.pv.join(" ")}` :
    current ? "Point at a candidate to see its line on the board." : "";
}

// The search's score at every searched position, from Black's side, by the number of moves played.
let chartHover = null;  // The move number under the pointer.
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
    const shown = hovered || points[points.length - 1];
    $("score-tip").textContent = shown
      ? `${hovered ? "" : "Latest: "}after move ${shown.ply}${shown.ply > moves ? " (ahead, to redo)" : ""} (${colorName(shown.to_move)} to move): ${scoreText(shown.score)}` +
        (shown.winrate !== null ? `, Black wins ${percent(shown.winrate)}` : "") + `, ${shown.visits} visits`
      : "No position searched yet.";
  };
  showHover();
  svg.addEventListener("pointermove", (event) => {
    const r = svg.getBoundingClientRect();
    const px = (event.clientX - r.left) * W / r.width;
    const ply = Math.round((px - left) / (W - left - right) * xMax);
    if (ply !== chartHover) { chartHover = ply; showHover(); }
  });
  svg.addEventListener("pointerleave", () => { chartHover = null; showHover(); });
  svg.addEventListener("click", (event) => {
    if (!state || state.busy || waiting) return;
    const r = svg.getBoundingClientRect();
    const px = (event.clientX - r.left) * W / r.width;
    const ply = Math.max(0, Math.min(total, Math.round((px - left) / (W - left - right) * xMax)));
    if (ply !== moves) request("/api/goto", { ply });
  });
  box.replaceChildren(svg);
}

function render() {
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
  } else if (state.analyzing || (waiting && !pendingMove)) {
    status.textContent = "dimwit is analyzing…";
    status.classList.add("thinking");
  } else if (thinking) {
    status.textContent = "dimwit is thinking…";
    status.classList.add("thinking");
  } else if (humanToMove()) {
    const passed = state.last === "pass" && state.moves.length > 0 ? `${colorName(other(state.to_move))} passed. ` : "";
    status.textContent = `${passed}${colorName(state.to_move)} to move`;
  } else if (state.future && state.future.length) {
    status.textContent = `dimwit (${colorName(state.to_move)}) to move: Redo replays its move`;
  } else {
    status.textContent = "Waiting for dimwit…";
  }

  const analysis = currentAnalysis() || state.previous_analysis;
  const estimate = $("estimate");
  if (analysis && analysis.score !== null) {
    const strong = (text) => Object.assign(document.createElement("strong"), { textContent: text });
    estimate.replaceChildren("Search: ", strong(scoreText(analysis.score)),
      analysis.winrate !== null ? `, Black wins ${percent(analysis.winrate)}` : "",
      currentAnalysis() ? "" : ` (before move ${analysis.ply + 1})`);
  } else {
    estimate.textContent = "";
  }
  const captures = { ...state.captures };
  if (pendingBoard) captures[state.to_move] += pendingCaptures;
  $("captures").textContent = `Captures: Black ${captures.B}, White ${captures.W}`;
  $("mode").textContent = state.human === "both" ? "Two players: dimwit only analyzes." :
    `You play ${colorName(state.human)}; dimwit plays ${colorName(other(state.human))}.`;

  $("scoring").hidden = !state.scoring;
  $("accept").disabled = $("dispute").disabled = !state.scoring || state.busy || waiting;
  $("pass").disabled = !myTurn();
  $("resign").disabled = !myTurn();
  $("undo").disabled = state.busy || waiting || !state.moves.length ||
    (state.human !== "both" && !state.moves.some(([color]) => color === state.human));
  $("redo").disabled = state.busy || waiting || !(state.future && state.future.length);
  $("analyze").disabled = !myTurn() || Boolean(currentAnalysis());
  $("auto").checked = Boolean(state.auto_analyze);
  $("auto").disabled = state.busy || waiting;
  for (const id of ["new-black", "new-white", "new-both"]) $(id).disabled = state.busy || waiting;
  $("show-plain").setAttribute("aria-pressed", String(display === "plain"));
  $("show-owner").setAttribute("aria-pressed", String(display === "ownership"));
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

async function poll() {
  if (waiting) return;
  try {
    const response = await fetch("/api/state", { cache: "no-store" });
    const data = await response.json();
    if (waiting) return;
    const changed = !state || JSON.stringify(data) !== JSON.stringify(state);
    setState(data);
    if (message === "Lost the connection to the computer.") message = null;
    if (changed) render();
  } catch (error) {
    if (!waiting) {
      message = "Lost the connection to the computer.";
      render();
    }
  }
}

$("accept").addEventListener("click", () => request("/api/accept"));
$("dispute").addEventListener("click", () => request("/api/dispute"));
$("pass").addEventListener("click", () => { pendingMove = "pass"; request("/api/move", { move: "pass" }); });
$("candidates").addEventListener("mouseleave", () => { if (pvMove) { pvMove = null; render(); } });
$("undo").addEventListener("click", () => request("/api/undo"));
$("redo").addEventListener("click", () => request("/api/redo"));
$("analyze").addEventListener("click", () => request("/api/analyze"));
$("auto").addEventListener("change", () => request("/api/auto_analyze", { on: $("auto").checked }));
$("resign").addEventListener("click", () => {
  if (confirm(`Resign for ${colorName(state.to_move)}?`)) request("/api/resign");
});
$("show-plain").addEventListener("click", () => { display = "plain"; render(); });
$("show-owner").addEventListener("click", () => { display = "ownership"; render(); });
for (const [id, color] of [["new-black", "B"], ["new-white", "W"], ["new-both", "both"]]) {
  $(id).addEventListener("click", () => {
    if (state && state.moves.length > 0 && !state.over && !confirm("Start a new game?")) return;
    request("/api/new", { color });
  });
}

window.addEventListener("resize", () => { if (state) renderChart(); });
render();
poll();
setInterval(poll, 1500);
