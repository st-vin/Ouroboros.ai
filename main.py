"""FastAPI entry point — WebSocket game loop + REST KB stats."""
from __future__ import annotations
import asyncio
import json
import sys
import os

# Add project root to path so imports work from anywhere
sys.path.insert(0, os.path.dirname(__file__))

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

from engine.snake import create_initial_state, step_game, GameState
from ai.agent import DQNAgent
from bridge.protocol import serialize

app = FastAPI(title="Snake ARL")

# Serve web/ as static files
app.mount("/static", StaticFiles(directory="web"), name="static")

# ── Singleton agent (persists for the server lifetime) ────────────────────────
_agent: DQNAgent | None = None


def get_agent() -> DQNAgent:
    global _agent
    if _agent is None:
        _agent = DQNAgent()
    return _agent


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
async def index():
    return FileResponse("web/index.html")


@app.get("/api/kb/stats")
async def kb_stats():
    from ai.knowledge_base import get_stats
    return JSONResponse(get_stats())


# ── WebSocket game session ────────────────────────────────────────────────────

class GameSession:
    def __init__(self, agent: DQNAgent):
        self.agent = agent
        self.state: GameState = create_initial_state()
        self.running: bool = False
        self.mode: str = "ai"          # "ai" | "manual"
        self.pending_dir: str | None = None
        self.episode: int = agent.episode
        self.score_history: list[int] = list(agent.score_history)

    def handle_command(self, msg: dict) -> None:
        t = msg.get("type", "")
        if t == "start":
            self.running = True
        elif t == "pause":
            self.running = False
        elif t == "reset":
            self.state = create_initial_state()
            self.running = False
        elif t == "mode":
            self.mode = msg.get("value", "ai")
        elif t == "direction":
            self.pending_dir = msg.get("value")

    def tick(self) -> None:
        if not self.state.alive:
            # Auto-reset after death
            self.score_history = (self.score_history + [self.state.score])[-50:]
            self.agent.on_episode_end(self.state.score)
            self.episode = self.agent.episode
            self.state = create_initial_state()
            return

        prev = self.state

        if self.mode == "manual" and self.pending_dir:
            action = self.pending_dir
            self.pending_dir = None
        else:
            action = self.agent.select_action(self.state)

        self.state = step_game(self.state, action)

        if self.mode == "ai":
            self.agent.train_step(prev, action, self.state)

    def to_json(self) -> str:
        payload = serialize(
            self.state,
            self.agent,
            self.episode,
            self.score_history,
        )
        return json.dumps(payload)


@app.websocket("/ws")
async def game_ws(websocket: WebSocket):
    await websocket.accept()
    agent = get_agent()
    session = GameSession(agent)

    async def game_loop():
        while True:
            if session.running:
                session.tick()
                try:
                    await websocket.send_text(session.to_json())
                except Exception:
                    return
            speed_ms = session.state.speed if session.state.alive else 500
            await asyncio.sleep(speed_ms / 1000)

    async def receive_loop():
        async for raw in websocket.iter_text():
            try:
                msg = json.loads(raw)
                session.handle_command(msg)
                # Send immediate state update on non-game-loop commands
                await websocket.send_text(session.to_json())
            except Exception:
                pass

    loop_task = asyncio.create_task(game_loop())
    recv_task = asyncio.create_task(receive_loop())

    try:
        done, pending = await asyncio.wait(
            [loop_task, recv_task],
            return_when=asyncio.FIRST_COMPLETED,
        )
    except WebSocketDisconnect:
        pass
    finally:
        for task in [loop_task, recv_task]:
            if not task.done():
                task.cancel()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Snake ARL — Hybrid AI")
    print("Open http://localhost:8000 in your browser")
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
        log_level="warning",
    )
