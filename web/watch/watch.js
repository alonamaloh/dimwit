"use strict";

const SVG_NS = "http://www.w3.org/2000/svg";
const COLUMNS = "ABCDEFGHJKLMNOPQRST";
const POLL_MS = 1000;
const GAMES_POLL_MS = 5000;
const SWING_POINTS = 3;  // A move losing at least this many points is marked.
const BOARD_CELL = 100;
const SHOWN_CANDIDATES = 9;

const $ = id => document.getElementById(id);

const state = {
  games: [],
  id: null,
  follow: true,    // Move on to newer games and positions as they appear.
  header: null,
  moves: [],       // Indexed by the number of moves played.
  analysis: new Map(),
  result: null,
  offset: 0,
  position: 0,
  preview: null,   // The candidate whose line is drawn on the board.
  showOwnership: true,
  showCandidates: true,
  offline: false,
  loading: 0,      // Increases on every game change, to ignore late answers.
};

function svg(name, attributes, parent, text) {
  const node = document.createElementNS(SVG_NS, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  if (parent) parent.appendChild(node);
  return node;
}

function cell(row, text, className) {
  const node = document.createElement("td");
  node.textContent = text;
  if (className) node.className = className;
  row.appendChild(node);
  return node;
}

// ---- Formatting ----

function formatResult(score) {
  if (score === null || score === undefined) return "–";
  const rounded = Math.abs(score).toFixed(1);
  if (rounded === "0.0") return "Even";
  return `${score > 0 ? "B" : "W"}+${rounded}`;
}

function formatPercent(win) {
  return win === null || win === undefined ? "–" : `${(win * 100).toFixed(1)}%`;
}

function formatCount(count) {
  if (count === null || count === undefined) return "–";
  if (count >= 1e6) return `${(count / 1e6).toFixed(count >= 1e7 ? 0 : 1)}M`;
  if (count >= 1e4) return `${Math.round(count / 1e3)}K`;
  return count.toLocaleString("en-US");
}

function formatLoss(loss) {
  return (Math.abs(loss) < 0.05 ? 0 : loss).toFixed(1);  // Never "-0.0".
}

function formatStarted(text) {
  const date = new Date(text);
  if (Number.isNaN(date.getTime())) return text || "Unknown time";
  return date.toLocaleString("en-US", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false });
}

// ---- Game data ----

function resetGame(id) {
  state.id = id;
  state.header = null;
  state.moves = [];
  state.analysis = new Map();
  state.result = null;
  state.offset = 0;
  state.position = 0;
  state.preview = null;
  state.loading += 1;
}

function applyRecord(record) {
  switch (record.type) {
    case "game":
      state.header = record;
      break;
    case "move":
      state.moves[record.ply] = record;
      state.moves.length = record.ply + 1;
      break;
    case "analysis": {
      const previous = state.analysis.get(record.ply);
      if (!previous || previous.stale || record.visits >= previous.visits) state.analysis.set(record.ply, record);
      break;
    }
    case "result":
      state.result = record.result;
      break;
    case "undo":
      state.moves.length = Math.min(state.moves.length, record.ply + 1);
      for (const ply of [...state.analysis.keys()]) if (ply > record.ply) state.analysis.delete(ply);
      // The engine searches this position again from nothing, with fewer visits at first.
      if (state.analysis.has(record.ply)) state.analysis.get(record.ply).stale = true;
      state.result = null;
      break;
    default:
      break;  // Newer files may hold records this page does not know.
  }
}

const boardSize = () => (state.header && state.header.size) || 9;
const lastPosition = () => Math.max(state.moves.length - 1, 0);

function boardAt(position) {
  for (let p = position; p > 0; p -= 1) if (state.moves[p]) return state.moves[p].board;
  return ".".repeat(boardSize() * boardSize());
}

function pointIndex(vertex, n) {
  if (!vertex || vertex.toLowerCase() === "pass") return -1;
  const x = COLUMNS.indexOf(vertex[0].toUpperCase());
  const row = Number(vertex.slice(1));
  return x < 0 || !(row >= 1 && row <= n) ? -1 : (n - row) * n + x;
}

// Points the player of this move gave up, by the search's estimates before and after it.
function moveLoss(position) {
  const move = state.moves[position];
  const before = state.analysis.get(position - 1);
  const after = state.analysis.get(position);
  if (!move || !before || !after) return null;
  return (move.color === "B" ? 1 : -1) * (before.score - after.score);
}

// The search of this position, or the closest earlier one while this one has none yet.
function shownAnalysis(position) {
  for (let p = position; p >= 0; p -= 1) {
    const analysis = state.analysis.get(p);
    if (analysis) return analysis;
  }
  return null;
}

function points(key, scale) {
  const out = [];
  for (let p = 0; p <= lastPosition(); p += 1) {
    const analysis = state.analysis.get(p);
    if (analysis && analysis[key] !== null && analysis[key] !== undefined) out.push({ x: p, y: analysis[key] * scale });
  }
  return out;
}

// ---- Board ----

function drawBoard() {
  const n = boardSize();
  const root = $("board");
  root.replaceChildren();
  const extent = (n + 1) * BOARD_CELL;
  root.setAttribute("viewBox", `0 0 ${extent} ${extent}`);
  const at = i => (i + 1) * BOARD_CELL;

  for (let i = 0; i < n; i += 1) {
    svg("line", { class: "grid-line", x1: at(0), y1: at(i), x2: at(n - 1), y2: at(i) }, root);
    svg("line", { class: "grid-line", x1: at(i), y1: at(0), x2: at(i), y2: at(n - 1) }, root);
    svg("text", { class: "coord", x: at(i), y: BOARD_CELL * 0.27 }, root, COLUMNS[i]);
    svg("text", { class: "coord", x: at(i), y: extent - BOARD_CELL * 0.27 }, root, COLUMNS[i]);
    svg("text", { class: "coord", x: BOARD_CELL * 0.27, y: at(i) }, root, String(n - i));
    svg("text", { class: "coord", x: extent - BOARD_CELL * 0.27, y: at(i) }, root, String(n - i));
  }
  const edge = n >= 13 ? 3 : 2;
  const stars = n >= 13 ? [edge, (n - 1) / 2, n - 1 - edge] : [edge, n - 1 - edge];
  for (const y of stars) for (const x of stars) svg("circle", { class: "star", cx: at(x), cy: at(y), r: 9 }, root);
  if (n === 9) svg("circle", { class: "star", cx: at(4), cy: at(4), r: 9 }, root);

  const board = boardAt(state.position);
  const analysis = state.analysis.get(state.position);
  const shown = shownAnalysis(state.position);
  const ownership = state.showOwnership && shown ? shown.ownership : null;

  // Empty points show who is expected to own them.
  if (ownership) {
    for (let i = 0; i < n * n; i += 1) {
      if (board[i] !== ".") continue;
      const share = ownership[i] / 100;
      const side = 88 * Math.sqrt(Math.abs(share));
      if (side < 6) continue;
      svg("rect", {
        class: share > 0 ? "own-black" : "own-white",
        x: at(i % n) - side / 2, y: at(Math.floor(i / n)) - side / 2, width: side, height: side, rx: 3,
        "fill-opacity": 0.28 + 0.5 * Math.abs(share),
      }, root);
    }
  }

  for (let i = 0; i < n * n; i += 1) {
    if (board[i] === ".") continue;
    const black = board[i] === "X";
    const x = at(i % n), y = at(Math.floor(i / n));
    svg("circle", { class: black ? "stone-black" : "stone-white", cx: x, cy: y, r: 46 }, root);
    // A stone expected to die carries a square of the other color.
    if (ownership) {
      const share = ownership[i] / 100;
      if (black ? share < -0.1 : share > 0.1) {
        const side = 46 * Math.sqrt(Math.abs(share));
        svg("rect", {
          class: black ? "own-white" : "own-black",
          x: x - side / 2, y: y - side / 2, width: side, height: side, rx: 2,
        }, root);
      }
    }
  }

  const last = state.moves[state.position];
  const lastIndex = last ? pointIndex(last.move, n) : -1;
  if (lastIndex >= 0 && board[lastIndex] !== ".") {
    svg("circle", {
      class: board[lastIndex] === "X" ? "last-on-black" : "last-on-white",
      cx: at(lastIndex % n), cy: at(Math.floor(lastIndex / n)), r: 24,
    }, root);
  }

  const candidates = state.showCandidates && analysis ? analysis.moves.slice(0, SHOWN_CANDIDATES) : [];
  const preview = state.preview !== null ? candidates[state.preview] : null;
  if (preview) {
    // The expected line, numbered. Captures along it are not shown.
    const line = [preview.move, ...preview.pv];
    let black = analysis.to_move === "B";
    const used = new Set();
    line.forEach((vertex, step) => {
      const index = pointIndex(vertex, n);
      const color = black;
      black = !black;
      if (index < 0 || used.has(index)) return;
      used.add(index);
      const x = at(index % n), y = at(Math.floor(index / n));
      svg("circle", { class: color ? "ghost-black" : "ghost-white", cx: x, cy: y, r: 44 }, root);
      svg("text", { class: color ? "ghost-label-black" : "ghost-label-white", x, y }, root, String(step + 1));
    });
  } else {
    candidates.forEach((move, rank) => {
      const index = pointIndex(move.move, n);
      if (index < 0 || board[index] !== ".") return;
      const x = at(index % n), y = at(Math.floor(index / n));
      const share = analysis.visits > 0 ? move.visits / analysis.visits : 0;
      const radius = 17 + 19 * Math.sqrt(share);
      svg("circle", { class: rank === 0 ? "candidate best" : "candidate", cx: x, cy: y, r: radius }, root);
      if (radius >= 22 || rank < 3) svg("text", { class: "candidate-label", x, y }, root, String(rank + 1));
    });
  }

  const turn = analysis ? (analysis.to_move === "B" ? "Black" : "White") : "";
  root.setAttribute("aria-label", `Go board at move ${state.position}${turn ? `, ${turn} to play` : ""}`);
}

// ---- Charts ----

function niceStep(span, count) {
  const raw = span / Math.max(count, 1);
  const power = 10 ** Math.floor(Math.log10(Math.max(raw, 1e-9)));
  for (const m of [1, 2, 5, 10]) if (m * power >= raw) return m * power;
  return 10 * power;
}

const charts = {};

function drawChart(id, options) {
  const root = $(id);
  const width = root.clientWidth, height = root.clientHeight;
  if (width <= 0 || height <= 0) return;
  root.replaceChildren();
  root.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const box = { left: 44, right: width - 10, top: 8, bottom: height - 22 };
  const data = options.data;
  const maxX = Math.max(lastPosition(), 20);
  const [minY, maxY] = options.domain(data);
  const sx = x => box.left + (x / maxX) * (box.right - box.left);
  const sy = y => box.bottom - ((y - minY) / (maxY - minY)) * (box.bottom - box.top);

  for (const tick of options.ticks(minY, maxY)) {
    const y = Math.round(sy(tick)) + 0.5;
    svg("line", { class: tick === options.base ? "baseline" : "grid", x1: box.left, x2: box.right, y1: y, y2: y }, root);
    svg("text", { x: box.left - 6, y: y + 4, "text-anchor": "end" }, root, options.tickLabel(tick));
  }
  const step = niceStep(maxX, (box.right - box.left) / 58);
  for (let x = 0; x <= maxX; x += step) {
    svg("text", { x: sx(x), y: height - 6, "text-anchor": "middle" }, root, String(x));
  }

  // A longer stretch without a search leaves a gap in the line. One missing ply does not,
  // because without pondering only the engine's own turns are searched.
  const runs = [];
  for (const point of data) {
    const run = runs[runs.length - 1];
    if (run && point.x <= run[run.length - 1].x + 2) run.push(point);
    else runs.push([point]);
  }
  for (const run of runs) {
    const path = run.map((p, i) => `${i ? "L" : "M"}${sx(p.x).toFixed(1)} ${sy(p.y).toFixed(1)}`).join("");
    if (run.length > 1) {
      const base = sy(options.base).toFixed(1);
      svg("path", { class: "wash", d: `${path}L${sx(run[run.length - 1].x).toFixed(1)} ${base}L${sx(run[0].x).toFixed(1)} ${base}Z` }, root);
      svg("path", { class: "series", d: path }, root);
    } else {
      svg("circle", { class: "selected-dot", cx: sx(run[0].x), cy: sy(run[0].y), r: 3 }, root);
    }
  }

  if (options.markSwings) {
    for (const point of data) {
      const loss = moveLoss(point.x);
      if (loss !== null && loss >= SWING_POINTS) {
        svg("circle", { class: "swing", cx: sx(point.x), cy: sy(point.y), r: 5 }, root);
      }
    }
  }

  const selectedX = Math.round(sx(state.position)) + 0.5;
  svg("line", { class: "selected-line", x1: selectedX, x2: selectedX, y1: box.top, y2: box.bottom }, root);
  const selected = data.find(p => p.x === state.position);
  if (selected) svg("circle", { class: "selected-dot", cx: sx(selected.x), cy: sy(selected.y), r: 5 }, root);

  const hover = svg("line", { class: "hover-line", y1: box.top, y2: box.bottom, visibility: "hidden" }, root);
  const hit = svg("rect", { class: "hit", x: box.left - 6, y: 0, width: box.right - box.left + 12, height }, root);
  const nearest = event => {
    const bounds = root.getBoundingClientRect();
    const ratio = (event.clientX - bounds.left - box.left) / (box.right - box.left);
    return Math.max(0, Math.min(lastPosition(), Math.round(ratio * maxX)));
  };
  hit.addEventListener("pointermove", event => {
    const position = nearest(event);
    const x = Math.round(sx(position)) + 0.5;
    hover.setAttribute("x1", x);
    hover.setAttribute("x2", x);
    hover.setAttribute("visibility", "visible");
    showTooltip(event.clientX, event.clientY, position);
  });
  hit.addEventListener("pointerleave", () => {
    hover.setAttribute("visibility", "hidden");
    hideTooltip();
  });
  hit.addEventListener("click", event => goTo(nearest(event)));
}

function drawCharts() {
  const scores = points("score", 1);
  drawChart("score-chart", {
    data: scores,
    base: 0,
    markSwings: true,
    domain: data => {
      const largest = Math.max(4, ...data.map(p => Math.abs(p.y)));
      const step = niceStep(largest * 1.05, 2);
      const bound = Math.ceil((largest * 1.05) / step) * step;
      return [-bound, bound];
    },
    ticks: (low, high) => {
      const step = niceStep(high, 2);
      const out = [];
      for (let t = Math.ceil(low / step) * step; t <= high + 1e-9; t += step) out.push(Math.abs(t) < 1e-9 ? 0 : t);
      return out;
    },
    tickLabel: tick => (tick === 0 ? "Even" : `${tick > 0 ? "B" : "W"}+${Math.abs(tick)}`),
  });
  const wins = points("win", 100);
  $("win-chart").closest(".card").hidden = wins.length === 0 && state.analysis.size > 0;
  drawChart("win-chart", {
    data: wins,
    base: 50,
    markSwings: false,
    domain: () => [0, 100],
    ticks: () => [0, 50, 100],
    tickLabel: tick => `${tick}%`,
  });
}

// ---- Tooltip ----

function showTooltip(clientX, clientY, position) {
  const tip = $("tooltip");
  tip.replaceChildren();
  const move = state.moves[position];
  const title = document.createElement("div");
  title.className = "title";
  title.textContent = position === 0 ? "Start of game" : `Move ${position}${move ? ` · ${move.color} ${move.move}` : ""}`;
  tip.appendChild(title);
  const analysis = state.analysis.get(position);
  const addRow = (value, label) => {
    const row = document.createElement("div");
    row.className = "row";
    const strong = document.createElement("strong");
    strong.textContent = value;
    const name = document.createElement("span");
    name.textContent = label;
    row.append(strong, name);
    tip.appendChild(row);
  };
  if (analysis) {
    addRow(formatResult(analysis.score), "expected");
    if (analysis.win !== null) addRow(formatPercent(analysis.win), "Black win rate");
    const loss = moveLoss(position);
    if (loss !== null) addRow(formatLoss(loss), `points lost by ${move.color === "B" ? "Black" : "White"}`);
  } else {
    addRow("–", "no search here");
  }
  tip.hidden = false;
  const bounds = tip.getBoundingClientRect();
  const left = clientX + 14 + bounds.width > window.innerWidth ? clientX - bounds.width - 14 : clientX + 14;
  const top = Math.max(6, Math.min(clientY - bounds.height - 10, window.innerHeight - bounds.height - 6));
  tip.style.left = `${Math.max(6, left)}px`;
  tip.style.top = `${top}px`;
}

function hideTooltip() {
  $("tooltip").hidden = true;
}

// ---- Panels ----

function drawTiles() {
  const analysis = shownAnalysis(state.position);
  const from = analysis && analysis.ply !== state.position ? `, move ${analysis.ply}` : "";
  $("label-score").textContent = `Expected result${from}`;
  $("label-win").textContent = `Black win rate${from}`;
  $("label-visits").textContent = `Visits${from}`;
  $("tile-score").textContent = analysis ? formatResult(analysis.score) : "–";
  $("tile-win").textContent = analysis ? formatPercent(analysis.win) : "–";
  $("tile-visits").textContent = analysis ? formatCount(analysis.visits) : "–";
  const loss = moveLoss(state.position);
  const move = state.moves[state.position];
  $("tile-loss").textContent = loss === null ? "–" : `${move.color} ${formatLoss(loss)}`;
}

function drawCandidates() {
  const body = $("candidates").tBodies[0];
  body.replaceChildren();
  const analysis = state.analysis.get(state.position);
  const moves = analysis ? analysis.moves : [];
  $("candidates").hidden = moves.length === 0;
  $("no-candidates").hidden = moves.length > 0;
  moves.forEach((move, index) => {
    const row = document.createElement("tr");
    row.tabIndex = 0;
    if (state.preview === index) row.className = "current";
    cell(row, `${index + 1}. ${move.move}`);
    cell(row, formatCount(move.visits), "num");
    cell(row, `${((100 * move.visits) / analysis.visits).toFixed(1)}%`, "num");
    cell(row, formatResult(move.score), "num");
    cell(row, formatPercent(move.win), "num");
    cell(row, `${(100 * move.prior).toFixed(1)}%`, "num");
    cell(row, move.pv.join(" "), "line");
    const show = () => setPreview(index < SHOWN_CANDIDATES ? index : null);
    row.addEventListener("pointerenter", show);
    row.addEventListener("focus", show);
    row.addEventListener("pointerleave", () => setPreview(null));
    row.addEventListener("blur", () => setPreview(null));
    body.appendChild(row);
  });
}

function setPreview(index) {
  if (state.preview === index) return;
  state.preview = index;
  drawBoard();
  [...$("candidates").tBodies[0].rows].forEach((row, i) => row.classList.toggle("current", i === index));
}

function drawMoves() {
  const body = $("moves").tBodies[0];
  body.replaceChildren();
  for (let p = 0; p <= lastPosition(); p += 1) {
    const move = state.moves[p];
    const analysis = state.analysis.get(p);
    if (p > 0 && !move && !analysis) continue;
    const row = document.createElement("tr");
    row.tabIndex = 0;
    if (p === state.position) row.className = "current";
    cell(row, String(p), "num");
    cell(row, p === 0 ? "Start" : move ? (move.color === "B" ? "Black" : "White") : "–");
    cell(row, p === 0 ? "–" : move ? move.move : "–");
    cell(row, analysis ? formatResult(analysis.score) : "–", "num");
    cell(row, analysis ? formatPercent(analysis.win) : "–", "num");
    const loss = moveLoss(p);
    cell(row, loss === null ? "–" : formatLoss(loss), loss !== null && loss >= SWING_POINTS ? "num lost" : "num");
    cell(row, analysis ? formatCount(analysis.visits) : "–", "num");
    row.addEventListener("click", () => goTo(p));
    row.addEventListener("keydown", event => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        goTo(p);
      }
    });
    body.appendChild(row);
  }
  const wrap = $("moves-wrap");
  const current = body.querySelector("tr.current");
  if (current) {
    const header = $("moves").tHead.offsetHeight;
    const top = current.offsetTop - header;
    const bottom = current.offsetTop + current.offsetHeight;
    if (top < wrap.scrollTop) wrap.scrollTop = top;
    else if (bottom > wrap.scrollTop + wrap.clientHeight) wrap.scrollTop = bottom - wrap.clientHeight;
  }
}

function drawHeader() {
  const players = $("players");
  players.replaceChildren();
  const summary = state.games.find(game => game.id === state.id);
  const opponent = (state.header && state.header.opponent) || "Opponent";
  const rating = state.header && state.header.opponent_rating ? ` (${state.header.opponent_rating})` : "";
  const engineColor = summary ? summary.engine_color : null;
  const name = color => {
    if (!engineColor) return color === "B" ? "Black" : "White";
    return color === engineColor ? "Dimwit" : `${opponent}${rating}`;
  };
  for (const color of ["B", "W"]) {
    const span = document.createElement("span");
    const key = document.createElement("i");
    key.className = color === "B" ? "black" : "white";
    span.append(key, name(color));
    players.appendChild(span);
  }

  const last = lastPosition();
  $("position").textContent = state.id ? `Move ${state.position} of ${last}` : "No game";
  $("first").disabled = $("previous").disabled = state.position === 0;
  $("next").disabled = $("last").disabled = state.position >= last;
  $("live").setAttribute("aria-pressed", String(state.follow));

  let status;
  if (state.offline) status = "Server not responding. Showing the last data received.";
  else if (!state.id) status = "No recorded games yet.";
  else if (state.result) status = `Game over: ${state.result}`;
  else if (isRecent()) status = "Game in progress";
  else status = "Game not finished";
  $("status").textContent = status;
}

function isRecent() {
  const summary = state.games.find(game => game.id === state.id);
  return Boolean(summary) && Date.now() / 1000 - summary.updated < 30;
}

function drawAll() {
  drawHeader();
  drawBoard();
  drawTiles();
  drawCharts();
  drawCandidates();
  drawMoves();
}

// ---- Navigation ----

function goTo(position) {
  const target = Math.max(0, Math.min(lastPosition(), position));
  state.position = target;
  state.preview = null;
  // Reaching the end of the newest game resumes following it.
  const newest = state.games.length ? state.games[0].id : null;
  state.follow = target === lastPosition() && state.id === newest && !state.result ? true : false;
  drawAll();
}

function followLive() {
  state.follow = true;
  const newest = state.games.length ? state.games[0].id : null;
  if (newest && newest !== state.id) {
    selectGame(newest, true);
  } else {
    state.position = lastPosition();
    state.preview = null;
    drawAll();
  }
}

function selectGame(id, follow) {
  state.follow = follow;
  resetGame(id);
  $("game").value = id;
  drawAll();
  pollGame();
}

// ---- Loading ----

async function getJson(url) {
  const response = await fetch(url, { cache: "no-store" });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

function drawGameList() {
  const picker = $("game");
  const options = state.games.map(game => {
    const option = document.createElement("option");
    option.value = game.id;
    const opponent = game.opponent || "local game";
    const rating = game.opponent_rating ? ` (${game.opponent_rating})` : "";
    const outcome = game.result || (game.moves ? `move ${game.moves}` : "starting");
    option.textContent = `${formatStarted(game.started)} · ${opponent}${rating} · ${outcome}`;
    return option;
  });
  picker.replaceChildren(...options);
  if (state.id) picker.value = state.id;
}

async function pollGames() {
  try {
    const { games } = await getJson("/api/games");
    state.games = games;
    state.offline = false;
    drawGameList();
    if (games.length && (!state.id || (state.follow && games[0].id !== state.id))) {
      selectGame(games[0].id, true);
      return;
    }
    drawHeader();
  } catch {
    state.offline = true;
    drawHeader();
  }
}

async function pollGame() {
  const id = state.id;
  const loading = state.loading;
  if (!id) return;
  try {
    let changed = false;
    for (let pages = 0; pages < 64; pages += 1) {
      const answer = await getJson(`/api/game?id=${encodeURIComponent(id)}&offset=${state.offset}`);
      if (loading !== state.loading) return;
      if (answer.reset) {
        resetGame(id);
        return;
      }
      if (answer.records.length) {
        answer.records.forEach(applyRecord);
        changed = true;
      }
      state.offset = answer.offset;
      if (!answer.more) break;
    }
    state.offline = false;
    if (changed) {
      if (state.follow) state.position = lastPosition();
      state.position = Math.min(state.position, lastPosition());
      drawAll();
    } else {
      drawHeader();
    }
  } catch {
    if (loading === state.loading) {
      state.offline = true;
      drawHeader();
    }
  }
}

// ---- Controls ----

function storedTheme() {
  try {
    return localStorage.getItem("watch-theme");
  } catch {
    return null;
  }
}

function applyTheme(theme) {
  if (theme) document.documentElement.setAttribute("data-theme", theme);
  const dark = theme ? theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  $("theme").textContent = dark ? "Light theme" : "Dark theme";
}

function connectControls() {
  $("game").addEventListener("change", event => {
    const newest = state.games.length ? state.games[0].id : null;
    selectGame(event.target.value, event.target.value === newest);
  });
  $("first").addEventListener("click", () => goTo(0));
  $("previous").addEventListener("click", () => goTo(state.position - 1));
  $("next").addEventListener("click", () => goTo(state.position + 1));
  $("last").addEventListener("click", () => goTo(lastPosition()));
  $("live").addEventListener("click", followLive);
  $("show-ownership").addEventListener("change", event => {
    state.showOwnership = event.target.checked;
    drawBoard();
  });
  $("show-candidates").addEventListener("change", event => {
    state.showCandidates = event.target.checked;
    state.preview = null;
    drawBoard();
  });
  $("theme").addEventListener("click", () => {
    const dark = $("theme").textContent === "Dark theme";
    const theme = dark ? "dark" : "light";
    try {
      localStorage.setItem("watch-theme", theme);
    } catch {
      // The choice simply lasts until the page is closed.
    }
    applyTheme(theme);
  });
  document.addEventListener("keydown", event => {
    const tag = event.target.tagName;
    if (tag === "SELECT" || tag === "INPUT" || event.altKey || event.ctrlKey || event.metaKey) return;
    const moves = { ArrowLeft: state.position - 1, ArrowRight: state.position + 1, Home: 0, End: lastPosition() };
    if (event.key in moves) {
      event.preventDefault();
      goTo(moves[event.key]);
    }
  });
  new ResizeObserver(() => drawCharts()).observe($("score-chart"));
}

connectControls();
applyTheme(new URLSearchParams(location.search).get("theme") || storedTheme());
drawAll();
pollGames().then(() => pollGame());
setInterval(pollGame, POLL_MS);
setInterval(pollGames, GAMES_POLL_MS);
