"use strict";

const COLUMNS = "ABCDEFGHJKLMNOPQRST";
const SVG = "http://www.w3.org/2000/svg";
const MARGIN = 7;
const STARS = {
  9: ["C3", "G3", "E5", "C7", "G7"],
  13: ["D4", "K4", "G7", "D10", "K10"],
  19: ["D4", "K4", "Q4", "D10", "K10", "Q10", "D16", "K16", "Q16"],
};

let N = 13;               // The board size, from the server.
let STEP = (100 - 2 * MARGIN) / (N - 1);

let state = null;
let waiting = false;      // A request from this page is in flight.
let pendingMove = null;   // The stone shown while dimwit answers.
let showTerritory = false;
let message = null;

const $ = (id) => document.getElementById(id);

function setState(data) {
  state = data;
  N = data.size;
  STEP = (100 - 2 * MARGIN) / (N - 1);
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
    element("text", { class: "coord", x: c, y: MARGIN / 2 - 0.4 }, svg).textContent = COLUMNS[i];
    element("text", { class: "coord", x: MARGIN / 2 - 0.8, y: c }, svg).textContent = String(N - i);
  }
  for (const star of STARS[N] || []) {
    const [x, y] = point(toIndex(star));
    element("circle", { class: "star", cx: x, cy: y, r: 0.9 }, svg);
  }
  if (!state) return svg;

  const board = state.board.split("");
  if (pendingMove && pendingMove !== "pass") board[toIndex(pendingMove)] = state.human;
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
    if (pendingMove && pendingMove !== "pass" && index === toIndex(pendingMove)) classes.push("pending");
    if (dead.has(index)) classes.push("dead");
    element("circle", { class: classes.join(" "), cx: x, cy: y, r: STEP * 0.47 }, svg);
    if (dead.has(index)) {
      const d = STEP * 0.2;
      element("line", { class: "cross", x1: x - d, y1: y - d, x2: x + d, y2: y + d }, svg);
      element("line", { class: "cross", x1: x - d, y1: y + d, x2: x + d, y2: y - d }, svg);
    }
  });

  if (state.last && state.last !== "pass" && !pendingMove) {
    const index = toIndex(state.last);
    const [x, y] = point(index);
    element("circle", { class: `last-${board[index]}`, cx: x, cy: y, r: STEP * 0.22 }, svg);
  }

  svg.addEventListener("click", (event) => onBoardClick(event, svg));
  return svg;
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
  if (state.estimate && state.estimate.engine_win !== undefined) {
    const win = Math.round(100 * state.estimate.engine_win);
    const score = state.estimate.engine_score;
    const lead = score === null || score === undefined ? "" :
      score >= 0 ? `, ahead by about ${score.toFixed(1)}` : `, behind by about ${(-score).toFixed(1)}`;
    estimate.replaceChildren("dimwit gives itself ", Object.assign(document.createElement("strong"),
      { textContent: `${win}%` }), ` to win${lead}.`);
  } else {
    estimate.textContent = "";
  }
  $("captures").textContent =
    `Captures: Black ${state.captures.B}, White ${state.captures.W}. You are ${colorName(state.human)}; ` +
    `dimwit is ${colorName(engine)}.`;
  if (state.over && state.result && !state.result.endsWith("R")) {
    $("captures").textContent += " Stones marked × were counted as dead.";
  }

  const myTurn = !state.over && !state.busy && !waiting && state.to_move === state.human;
  $("pass").disabled = !myTurn;
  $("undo").disabled = state.busy || waiting || !state.moves.some(([color]) => color === state.human);
  $("resign").disabled = !myTurn;
  $("territory").disabled = !state.ownership;
  $("new-black").disabled = $("new-white").disabled = state.busy || waiting;
  $("note").textContent =
    `${N}×${N}, komi ${state.komi}, area scoring. dimwit thinks about ${state.seconds} seconds per move.`;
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
    render();
  }
}

function onBoardClick(event, svg) {
  if (!state || state.over || state.busy || waiting || state.to_move !== state.human) return;
  const matrix = svg.getScreenCTM();
  if (!matrix) return;
  const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
  const x = Math.round((p.x - MARGIN) / STEP), y = Math.round((p.y - MARGIN) / STEP);
  if (x < 0 || x >= N || y < 0 || y >= N) return;
  const index = y * N + x;
  if (state.board[index] !== ".") return;
  pendingMove = COLUMNS[x] + String(N - y);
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
