"use strict";

// ── Constants ──────────────────────────────────────────────────────────────
const GRID = 20;
const CELL = 24;
const SIZE = GRID * CELL;  // 480

// ── Canvas setup ───────────────────────────────────────────────────────────
const canvas = document.getElementById("game");
const ctx    = canvas.getContext("2d");

const chartCanvas = document.getElementById("score-chart");
chartCanvas.width  = chartCanvas.parentElement.clientWidth - 24;
chartCanvas.height = 48;
const cCtx = chartCanvas.getContext("2d");

// ── State ──────────────────────────────────────────────────────────────────
let ws        = null;
let gameData  = null;
let running   = false;
let mode      = "ai";

// ── WebSocket ──────────────────────────────────────────────────────────────
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);

  ws.onopen = () => setStatus(true);

  ws.onmessage = (e) => {
    gameData = JSON.parse(e.data);
    render();
    updateStats();
  };

  ws.onclose = () => {
    setStatus(false);
    setTimeout(connect, 1500);
  };

  ws.onerror = () => ws.close();
}

function send(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}

function setStatus(ok) {
  const el = document.getElementById("ws-status");
  el.textContent = ok ? "connected" : "disconnected";
  el.className = "ws-status " + (ok ? "connected" : "disconnected");
}

// ── Controls ───────────────────────────────────────────────────────────────
document.getElementById("btn-start").addEventListener("click", () => {
  running = !running;
  document.getElementById("btn-start").textContent = running ? "Pause" : "Start";
  send({ type: running ? "start" : "pause" });
});

document.getElementById("btn-reset").addEventListener("click", () => {
  running = false;
  document.getElementById("btn-start").textContent = "Start";
  send({ type: "reset" });
});

document.getElementById("btn-mode").addEventListener("click", () => {
  mode = mode === "ai" ? "manual" : "ai";
  document.getElementById("btn-mode").textContent = `Mode: ${mode === "ai" ? "AI" : "Manual"}`;
  document.getElementById("manual-hint").style.display = mode === "manual" ? "block" : "none";
  send({ type: "mode", value: mode });
});

document.addEventListener("keydown", (e) => {
  const map = {
    ArrowUp: "UP", ArrowDown: "DOWN", ArrowLeft: "LEFT", ArrowRight: "RIGHT",
    w: "UP", s: "DOWN", a: "LEFT", d: "RIGHT",
  };
  if (map[e.key]) {
    e.preventDefault();
    send({ type: "direction", value: map[e.key] });
  }
  if (e.key === " ") {
    e.preventDefault();
    running = !running;
    document.getElementById("btn-start").textContent = running ? "Pause" : "Start";
    send({ type: running ? "start" : "pause" });
  }
});

// ── Rendering ──────────────────────────────────────────────────────────────
function render() {
  if (!gameData) return;

  // Background
  ctx.fillStyle = "#0d1a0d";
  ctx.fillRect(0, 0, SIZE, SIZE);

  drawGrid();
  drawPath(gameData.astar_path_with_tail, "#60a5fa", 0.15);
  drawPath(gameData.astar_path,           "#facc15", 0.55);
  drawSnake();
  drawFruit();

  if (!gameData.alive) drawGameOver();
}

function drawGrid() {
  ctx.strokeStyle = "#1a2a1a";
  ctx.lineWidth   = 0.3;
  for (let i = 0; i <= GRID; i++) {
    ctx.beginPath(); ctx.moveTo(i * CELL, 0);    ctx.lineTo(i * CELL, SIZE); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, i * CELL);    ctx.lineTo(SIZE, i * CELL); ctx.stroke();
  }
}

function drawPath(path, color, alpha) {
  if (!path || path.length < 2) return;
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = color;
  ctx.lineWidth   = 3;
  ctx.lineCap     = "round";
  ctx.lineJoin    = "round";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  path.forEach(([x, y], i) => {
    const cx = x * CELL + CELL / 2;
    const cy = y * CELL + CELL / 2;
    i === 0 ? ctx.moveTo(cx, cy) : ctx.lineTo(cx, cy);
  });
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.restore();
}

function drawSnake() {
  if (!gameData?.snake) return;
  const { snake, agent_stats } = gameData;
  const following = agent_stats?.following_astar;

  for (let i = snake.length - 1; i >= 0; i--) {
    const [x, y] = snake[i];
    const pad = i === 0 ? 1 : 2;
    const color = i === 0
      ? (following ? "#22c55e" : "#f97316")
      : i === snake.length - 1 ? "#14532d" : "#16a34a";

    ctx.fillStyle = color;
    rrect(ctx, x * CELL + pad, y * CELL + pad, CELL - pad * 2, CELL - pad * 2, i === 0 ? 4 : 3);
    ctx.fill();
  }
}

function rrect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);   ctx.quadraticCurveTo(x + w, y,     x + w, y + r);
  ctx.lineTo(x + w, y + h-r); ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);   ctx.quadraticCurveTo(x,     y + h, x,     y + h - r);
  ctx.lineTo(x, y + r);       ctx.quadraticCurveTo(x,     y,     x + r, y);
  ctx.closePath();
}

function drawFruit() {
  if (!gameData?.fruit) return;
  const [fx, fy] = gameData.fruit;
  ctx.fillStyle = "#ef4444";
  ctx.beginPath();
  ctx.arc(fx * CELL + CELL / 2, fy * CELL + CELL / 2, CELL / 2 - 3, 0, Math.PI * 2);
  ctx.fill();
  // Stem
  ctx.fillStyle = "#4ade80";
  ctx.fillRect(fx * CELL + CELL / 2 - 1, fy * CELL + 1, 3, 5);
}

function drawGameOver() {
  ctx.fillStyle = "rgba(0,0,0,0.6)";
  ctx.fillRect(0, 0, SIZE, SIZE);
  ctx.fillStyle   = "#ef4444";
  ctx.font        = "bold 28px monospace";
  ctx.textAlign   = "center";
  ctx.fillText("GAME OVER", SIZE / 2, SIZE / 2 - 16);
  ctx.fillStyle   = "#94a3b8";
  ctx.font        = "14px monospace";
  ctx.fillText(`Score: ${gameData.score}`, SIZE / 2, SIZE / 2 + 14);
}

// ── Stats ──────────────────────────────────────────────────────────────────
function set(id, val) {
  const el = document.getElementById(id);
  if (el) el.textContent = val;
}
function cls(id, ...classes) {
  const el = document.getElementById(id);
  if (el) { el.className = "stat-val"; classes.forEach(c => el.classList.add(c)); }
}

function updateStats() {
  if (!gameData) return;
  const d = gameData;
  const a = d.agent_stats || {};

  set("s-score",   d.score ?? 0);
  set("s-speed",   `${d.speed ?? 150}ms`);
  set("s-length",  d.snake?.length ?? 3);
  set("s-episode", d.episode ?? 0);

  const epsPct = ((a.epsilon ?? 1) * 100).toFixed(1) + "%";
  set("s-epsilon", epsPct);
  cls("s-epsilon", (a.epsilon ?? 1) > 0.3 ? "yellow" : "green");

  set("s-uncertainty", (a.uncertainty ?? 0).toFixed(3));
  cls("s-uncertainty", (a.uncertainty ?? 0) > 0.5 ? "orange" : "green");

  set("s-mode", a.action_mode ?? "—");
  cls("s-mode",
    a.action_mode === "random"  ? "yellow" :
    a.action_mode === "explore" ? "orange" : "green"
  );

  const follows = a.following_astar;
  set("s-astar", follows ? "Following" : "Overriding");
  cls("s-astar", follows ? "blue" : "orange");

  set("s-buffer", a.buffer_size ?? 0);
  set("s-loss",   (a.last_loss ?? 0).toFixed(5));

  set("s-max",      d.max_score ?? 0);
  set("s-avg",      d.avg_score ?? 0);
  set("s-episodes", d.episode ?? 0);

  // KB from agent_stats (updated each tick)
  const kb = a.kb_by_type || {};
  set("kb-total",  a.kb_total ?? 0);
  set("kb-deaths", kb.death ?? 0);
  set("kb-fruit",  kb.fruit_eaten ?? 0);
  set("kb-uncert", kb.high_uncertainty ?? 0);
  set("kb-best",   a.best_score_ever ?? 0);

  drawChart(d.score_history || []);
}

function drawChart(scores) {
  const w = chartCanvas.width;
  const h = chartCanvas.height;
  cCtx.fillStyle = "#0a160a";
  cCtx.fillRect(0, 0, w, h);
  if (scores.length < 2) return;

  const max  = Math.max(...scores, 1);
  const step = w / (scores.length - 1);

  cCtx.strokeStyle = "#22c55e";
  cCtx.lineWidth   = 1.5;
  cCtx.lineJoin    = "round";
  cCtx.beginPath();
  scores.forEach((s, i) => {
    const x = i * step;
    const y = h - (s / max) * (h - 4) - 2;
    i === 0 ? cCtx.moveTo(x, y) : cCtx.lineTo(x, y);
  });
  cCtx.stroke();
}

// ── KB stats poll (every 10s) ──────────────────────────────────────────────
async function pollKb() {
  try {
    const r = await fetch("/api/kb/stats");
    const d = await r.json();
    set("kb-total",  d.total ?? 0);
    const bt = d.by_type || {};
    set("kb-deaths", bt.death ?? 0);
    set("kb-fruit",  bt.fruit_eaten ?? 0);
    set("kb-uncert", bt.high_uncertainty ?? 0);
    set("kb-best",   d.best_score_ever ?? 0);
  } catch (_) {}
}

connect();
pollKb();
setInterval(pollKb, 10_000);
