"""A* pathfinder. Two variants:
   - ignoring_tail: treats the snake body (excluding head) minus the tail tip as walls.
     This is the "blind" planner — it doesn't know the tail will move, so it can
     suggest paths that walk into the tail when the snake is long.
   - with_tail: treats the entire snake body as walls (full awareness).
"""
from __future__ import annotations
import heapq
from engine.snake import GRID_SIZE

NEIGHBORS = [(0, -1), (0, 1), (-1, 0), (1, 0)]


def _heuristic(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _astar(
    start: tuple[int, int],
    goal: tuple[int, int],
    walls: set[tuple[int, int]],
) -> list[tuple[int, int]]:
    if start == goal:
        return []

    open_set: list[tuple[int, int, tuple[int, int]]] = []
    heapq.heappush(open_set, (0 + _heuristic(start, goal), 0, start))

    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    g_score: dict[tuple[int, int], int] = {start: 0}
    max_iter = GRID_SIZE * GRID_SIZE * 2
    iterations = 0

    while open_set and iterations < max_iter:
        iterations += 1
        _, g, current = heapq.heappop(open_set)

        if current == goal:
            path: list[tuple[int, int]] = []
            node = current
            while node != start:
                path.append(node)
                node = came_from[node]
            path.reverse()
            return path

        for dx, dy in NEIGHBORS:
            nx, ny = current[0] + dx, current[1] + dy
            neighbor = (nx, ny)
            if not (0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE):
                continue
            if neighbor in walls:
                continue
            tentative_g = g + 1
            if tentative_g < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f = tentative_g + _heuristic(neighbor, goal)
                heapq.heappush(open_set, (f, tentative_g, neighbor))

    return []  # No path found


def compute_astar_ignoring_tail(
    head: tuple[int, int],
    fruit: tuple[int, int],
    snake: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """A* that ignores the tail tip — the 'blind planner' used to stress-test the RL agent."""
    walls = set(snake[:-1])  # exclude tail tip (it will vacate)
    walls.discard(head)
    return _astar(head, fruit, walls)


def compute_astar_with_tail(
    head: tuple[int, int],
    fruit: tuple[int, int],
    snake: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """A* with full body awareness — the 'true' safe path reference."""
    walls = set(snake)
    walls.discard(head)
    return _astar(head, fruit, walls)
