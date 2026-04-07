"""Persistent Knowledge Base — SQLite, built-in sqlite3, zero external deps.

Strategy: Critical Moments Only
  Save only the experiences that carry the most learning signal:
    • 'death'             — snake collided (large negative reward)
    • 'fruit_eaten'       — snake ate fruit (positive reward)
    • 'high_uncertainty'  — both ensemble networks strongly disagreed

  This keeps the file lean across sessions while preserving the most
  informative transitions for warm-starting future runs.

  On startup: top-N percepts (by |reward| DESC, uncertainty DESC) are
  loaded into the replay buffer so the agent skips the cold-start phase.
"""
from __future__ import annotations
import sqlite3
import json
import time
from pathlib import Path

DB_PATH = Path("snake_kb.db")

# ── Schema ──────────────────────────────────────────────────────────────────

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS percepts (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id       TEXT    NOT NULL,
    state_vector     TEXT    NOT NULL,
    action_taken     INTEGER NOT NULL,
    reward_received  REAL    NOT NULL,
    next_state       TEXT    NOT NULL,
    uncertainty      REAL    NOT NULL,
    event_type       TEXT    NOT NULL,   -- 'death' | 'fruit_eaten' | 'high_uncertainty'
    score_at_time    INTEGER NOT NULL,
    snake_length     INTEGER NOT NULL,
    timestamp        REAL    NOT NULL
)
"""
_IDX_EVENT = "CREATE INDEX IF NOT EXISTS idx_event ON percepts(event_type)"
_IDX_IMPACT = "CREATE INDEX IF NOT EXISTS idx_impact ON percepts(reward_received)"


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.execute(_CREATE_TABLE)
        conn.execute(_IDX_EVENT)
        conn.execute(_IDX_IMPACT)
        conn.commit()


# ── Write ────────────────────────────────────────────────────────────────────

def save_percept(
    session_id: str,
    state: list[float],
    action: int,
    reward: float,
    next_state: list[float],
    uncertainty: float,
    event_type: str,
    score: int,
    snake_length: int,
) -> None:
    with _connect() as conn:
        conn.execute(
            """INSERT INTO percepts
               (session_id, state_vector, action_taken, reward_received, next_state,
                uncertainty, event_type, score_at_time, snake_length, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                session_id,
                json.dumps(state),
                action,
                reward,
                json.dumps(next_state),
                uncertainty,
                event_type,
                score,
                snake_length,
                time.time(),
            ),
        )
        conn.commit()


# ── Read ─────────────────────────────────────────────────────────────────────

def load_top_percepts(n: int = 1000) -> list[dict]:
    """Return the most impactful percepts for warm-starting the replay buffer."""
    with _connect() as conn:
        rows = conn.execute(
            """SELECT state_vector, action_taken, reward_received, next_state
               FROM percepts
               ORDER BY ABS(reward_received) DESC, uncertainty DESC
               LIMIT ?""",
            (n,),
        ).fetchall()

    return [
        {
            "state": json.loads(r["state_vector"]),
            "action": r["action_taken"],
            "reward": r["reward_received"],
            "next_state": json.loads(r["next_state"]),
            "done": r["reward_received"] <= -5.0,  # death percepts
        }
        for r in rows
    ]


def get_stats() -> dict:
    with _connect() as conn:
        total = conn.execute("SELECT COUNT(*) AS c FROM percepts").fetchone()["c"]
        by_type = conn.execute(
            "SELECT event_type, COUNT(*) AS c FROM percepts GROUP BY event_type"
        ).fetchall()
        best = conn.execute(
            "SELECT MAX(score_at_time) AS s FROM percepts"
        ).fetchone()["s"] or 0

    return {
        "total": total,
        "by_type": {row["event_type"]: row["c"] for row in by_type},
        "best_score_ever": best,
    }
