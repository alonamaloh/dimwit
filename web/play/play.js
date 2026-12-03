"use strict";

const COLUMNS = "ABCDEFGHJKLMNOPQRST";
const SVG = "http://www.w3.org/2000/svg";
let MARGIN = 7;           // Set per board size by layout(): room for the labels outside the edge stones.
const STARS = {
  9: ["C3", "G3", "E5", "C7", "G7"],
  13: ["D4", "K4", "G7", "D10", "K10"],
  19: ["D4", "K4", "Q4", "D10", "K10", "Q10", "D16", "K16", "Q16"],
};

let N = 13;               // The board size, from the server.
let STEP = (100 - 2 * MARGIN) / (N - 1);
const STONE_RADIUS = 0.47;  // In steps.
const LABEL_BAND = 3.2;     // Room for a label between the edge stones and the side of the board.

// The margin holds half an edge stone plus the label band, so edge stones never cover the labels (on
// 9x9 the stones are big); never narrower than 7, the margin 13x13 and 19x19 always had.
function layout() {
  MARGIN = Math.max(7, (50 + LABEL_BAND * (N - 1)) / N);
  STEP = (100 - 2 * MARGIN) / (N - 1);
}

// The labels sit in the middle of the free band between the edge stones and the side.
function labelOffset() {
  return (MARGIN - STONE_RADIUS * STEP) / 2;
}

let state = null;
let waiting = false;      // A request from this page is in flight.
let pendingMove = null;   // The stone shown while dimwit answers.
let pendingBoard = null;  // The board after that move, with its captures.
let pendingCaptures = 0;
let hoverIndex = null;    // The point under the mouse, when it is a legal move.
let history = new Set();  // Every position so far (positional superko).
let historyKey = "";
let showTerritory = false;
let message = null;

const $ = (id) => document.getElementById(id);

function setState(data) {
  state = data;
  N = data.size;
  layout();
  const key = JSON.stringify(data.moves);
  if (key !== historyKey) {
    historyKey = key;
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

// The chain through a stone, and whether it has a liberty.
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

// Plays a stone: the new board and how many stones it captured. The board is null when the point
// is taken or the move is suicide (repeated positions are checked separately).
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

// The board after the human plays there, or null if the move is illegal.
function tryMove(index) {
  const played = place(state.board.split(""), index, state.human);
  if (played.board === null || history.has(played.board.join(""))) return null;
  return played;
}

function myTurn() {
  return Boolean(state) && !state.over && !state.scoring && !state.busy && !waiting &&
    state.to_move === state.human;
}

function point(index) {
  return [MARGIN + (index % N) * STEP, MARGIN + Math.floor(index / N) * STEP];
}

function toIndex(vertex) {
  return (N - Number(vertex.slice(1))) * N + COLUMNS.indexOf(vertex[0]);
}

function element(name, attributes, parent) {
  const node = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (parent) parent.appendChild(node);
  return node;
}

function drawBoard() {
  const svg = element("svg", { viewBox: "0 0 100 100", role: "img", "aria-label": "Go board" });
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

  if (showTerritory && state.ownership) {
    state.ownership.forEach((owner, index) => {
      if (Math.abs(owner) < 0.2 || (board[index] !== "." && !dead.has(index))) return;
      const [x, y] = point(index);
      const size = STEP * 0.42 * Math.min(1, Math.abs(owner));
      element("rect", {
        class: owner > 0 ? "own-B" : "own-W", x: x - size / 2, y: y - size / 2, width: size, height: size,
        "fill-opacity": 0.75,
      }, svg);
    });
  }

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

  // The newest stone gets a circle: the human's while dimwit answers, otherwise the last move.
  const last = pendingStone ? pendingMove : pendingMove ? null : state.last;
  if (last && last !== "pass") {
    const index = toIndex(last);
    const [x, y] = point(index);
    element("circle", { class: `last-${board[index]}`, cx: x, cy: y, r: STEP * 0.22 }, svg);
  }

  const ghost = element("g", { class: "ghost-layer" }, svg);
  drawGhost(ghost);
  svg.addEventListener("click", (event) => onBoardClick(event, svg));
  svg.addEventListener("pointermove", (event) => onPointerMove(event, svg, ghost));
  svg.addEventListener("pointerleave", () => setHover(null, ghost));
  return svg;
}

// The see-through stone under the mouse, on a legal point when it's the human's turn.
function drawGhost(ghost) {
  ghost.replaceChildren();
  if (hoverIndex === null || !myTurn() || !tryMove(hoverIndex)) return;  // The position may have changed.
  const [x, y] = point(hoverIndex);
  element("circle", { class: `stone stone-${state.human} ghost`, cx: x, cy: y, r: STEP * STONE_RADIUS }, ghost);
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

// Only mice and pens hover; a touch would leave a stray ghost behind.
function onPointerMove(event, svg, ghost) {
  if (event.pointerType !== "mouse" && event.pointerType !== "pen") return;
  const index = myTurn() ? boardIndex(event, svg) : null;
  setHover(index !== null && tryMove(index) ? index : null, ghost);
}

function colorName(color) {
  return color === "B" ? "Black" : "White";
}

function resultText(result) {
  if (result === "Draw") return "a draw";
  const winner = colorName(result[0]);
  const how = result.slice(2) === "R" ? "by resignation" : `by ${result.slice(2)} points`;
  return `${winner} wins ${how}`;
}

function render() {
  $("board").replaceChildren(drawBoard());
  const status = $("status");
  status.className = "status";
  if (!state) {
    status.textContent = message || "Connecting…";
    return;
  }
  const engine = state.human === "B" ? "W" : "B";
  const thinking = state.busy || (waiting && pendingMove !== null);
  if (message) {
    status.textContent = message;
    status.classList.add("error");
  } else if (state.over) {
    status.textContent = `Game over: ${resultText(state.result)}`;
  } else if (state.scoring) {
    status.textContent = `Both passed. With the × stones dead: ${resultText(state.proposed)}`;
  } else if (thinking) {
    status.textContent = "dimwit is thinking…";
    status.classList.add("thinking");
  } else if (state.to_move === state.human) {
    const passed = state.last === "pass" && state.moves.length > 0 ? "dimwit passed. " : "";
    status.textContent = `${passed}Your move (${colorName(state.human)})`;
  } else {
    status.textContent = "Waiting for dimwit…";
  }

  const estimate = $("estimate");
  const win = state.estimate ? state.estimate.engine_win : null;
  const score = state.estimate ? state.estimate.engine_score : null;
  const strong = (text) => Object.assign(document.createElement("strong"), { textContent: text });
  if (win !== null && win !== undefined) {
    const lead = score === null || score === undefined ? "" :
      score >= 0 ? `, ahead by about ${score.toFixed(1)}` : `, behind by about ${(-score).toFixed(1)}`;
    estimate.replaceChildren("dimwit gives itself ", strong(`${Math.round(100 * win)}%`), ` to win${lead}.`);
  } else if (score !== null && score !== undefined) {  // A score-only engine (no win-rate head in use).
    estimate.replaceChildren("dimwit thinks it is ", strong(score >= 0 ? `ahead by about ${score.toFixed(1)}` :
      `behind by about ${(-score).toFixed(1)}`), " points.");
  } else {
    estimate.textContent = "";
  }
  const captures = { ...state.captures };
  if (pendingBoard) captures[state.human] += pendingCaptures;
  $("captures").textContent =
    `Captures: Black ${captures.B}, White ${captures.W}. You are ${colorName(state.human)}; ` +
    `dimwit is ${colorName(engine)}.`;
  if (state.scoring) {
    $("captures").textContent += " dimwit counts the stones marked × as dead. Accept to end the game, or " +
      "dispute to play on: then everything left on the board counts (Tromp-Taylor scoring), so capture " +
      "what is dead.";
  } else if (state.over && state.result && !state.result.endsWith("R") && state.dead && state.dead.length) {
    $("captures").textContent += " Stones marked × were counted as dead.";
  }
  $("scoring").hidden = !state.scoring;
  $("accept").disabled = $("dispute").disabled = !state.scoring || state.busy || waiting;

  $("pass").disabled = !myTurn();
  $("undo").disabled = state.busy || waiting || !state.moves.some(([color]) => color === state.human);
  $("resign").disabled = !myTurn();
  $("territory").disabled = !state.ownership;
  $("new-black").disabled = $("new-white").disabled = state.busy || waiting;
  $("note").textContent =
    `${N}×${N}, komi ${state.komi}, area scoring` +
    (state.strict ? " (Tromp-Taylor scoring: stones on the board at the end count)" :
     "; after two passes you accept or dispute the dead stones") +
    `. dimwit thinks about ${state.seconds} seconds per move.`;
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
    if (data && data.board) setState(data);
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
  hoverIndex = null;
  pendingMove = COLUMNS[index % N] + String(N - Math.floor(index / N));
  pendingBoard = played.board;
  pendingCaptures = played.captured;
  request("/api/move", { move: pendingMove });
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
$("undo").addEventListener("click", () => request("/api/undo"));
$("resign").addEventListener("click", () => {
  if (confirm("Resign this game?")) request("/api/resign");
});
$("territory").addEventListener("click", () => {
  showTerritory = !showTerritory;
  $("territory").setAttribute("aria-pressed", String(showTerritory));
  render();
});
for (const [id, color] of [["new-black", "B"], ["new-white", "W"]]) {
  $(id).addEventListener("click", () => {
    if (state && state.moves.length > 0 && !state.over && !confirm("Start a new game?")) return;
    request("/api/new", { color });
  });
}

render();
poll();
setInterval(poll, 1500);
