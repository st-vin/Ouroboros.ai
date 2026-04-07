"""JSON serialization for the WebSocket bridge."""
from __future__ import annotations
from engine.snake import GameState
from engine.pathfinder import compute_astar_ignoring_tail, compute_astar_with_tail
from ai.agent import DQNAgent


def serialize(
    state: GameState,
    agent: DQNAgent,
    episode: int,
    score_history: list[int],
) -> dict:
    head = state.snake[0]
    astar_path = compute_astar_ignoring_tail(head, state.fruit, state.snake)
    astar_with_tail = compute_astar_with_tail(head, state.fruit, state.snake)

    max_score = max(score_history) if score_history else 0
    avg_score = round(sum(score_history) / len(score_history), 1) if score_history else 0

    return {
        "snake": list(state.snake),
        "fruit": list(state.fruit),
        "direction": state.direction,
        "score": state.score,
        "alive": state.alive,
        "speed": state.speed,
        "astar_path": astar_path,
        "astar_path_with_tail": astar_with_tail,
        "episode": episode,
        "max_score": max_score,
        "avg_score": avg_score,
        "score_history": score_history,
        "agent_stats": agent.get_stats(),
    }
