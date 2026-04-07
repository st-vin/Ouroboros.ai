"""Core Snake game logic — deterministic state machine."""
from __future__ import annotations
import random
from dataclasses import dataclass, field
from typing import Optional

GRID_SIZE = 20
CELL_SIZE = 24

DIRECTIONS = ("UP", "DOWN", "LEFT", "RIGHT")
OPPOSITES = {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"}
DIR_VEC = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}


@dataclass
class GameState:
    snake: list[tuple[int, int]]
    fruit: tuple[int, int]
    direction: str
    score: int
    alive: bool
    speed: int           # ms per tick
    collision_flag: bool
    steps: int
    steps_without_food: int

    def head(self) -> tuple[int, int]:
        return self.snake[0]


def _random_fruit(snake: list[tuple[int, int]]) -> tuple[int, int]:
    snake_set = set(snake)
    while True:
        pos = (random.randint(0, GRID_SIZE - 1), random.randint(0, GRID_SIZE - 1))
        if pos not in snake_set:
            return pos


def create_initial_state() -> GameState:
    snake = [(10, 10), (9, 10), (8, 10)]
    return GameState(
        snake=snake,
        fruit=_random_fruit(snake),
        direction="RIGHT",
        score=0,
        alive=True,
        speed=150,
        collision_flag=False,
        steps=0,
        steps_without_food=0,
    )


def is_opposite(a: str, b: str) -> bool:
    return OPPOSITES.get(a) == b


def get_valid_directions(current: str) -> list[str]:
    return [d for d in DIRECTIONS if not is_opposite(d, current)]


def step_game(state: GameState, next_dir: str) -> GameState:
    if not state.alive:
        return state

    direction = state.direction if is_opposite(next_dir, state.direction) else next_dir
    dx, dy = DIR_VEC[direction]
    hx, hy = state.snake[0]
    new_head = (hx + dx, hy + dy)

    hit_wall = not (0 <= new_head[0] < GRID_SIZE and 0 <= new_head[1] < GRID_SIZE)
    # Tail tip is vacated this step, so check all but last segment
    hit_self = new_head in set(state.snake[:-1])

    if hit_wall or hit_self:
        return GameState(
            snake=state.snake,
            fruit=state.fruit,
            direction=direction,
            score=state.score,
            alive=False,
            speed=state.speed,
            collision_flag=True,
            steps=state.steps + 1,
            steps_without_food=state.steps_without_food + 1,
        )

    ate_fruit = new_head == state.fruit
    new_snake = [new_head] + state.snake
    if not ate_fruit:
        new_snake.pop()

    new_score = state.score + 1 if ate_fruit else state.score
    new_speed = max(60, 150 - new_score * 5)
    new_fruit = _random_fruit(new_snake) if ate_fruit else state.fruit
    steps_without_food = 0 if ate_fruit else state.steps_without_food + 1
    # Die if looping forever
    still_alive = steps_without_food < GRID_SIZE * GRID_SIZE

    return GameState(
        snake=new_snake,
        fruit=new_fruit,
        direction=direction,
        score=new_score,
        alive=still_alive,
        speed=new_speed,
        collision_flag=False,
        steps=state.steps + 1,
        steps_without_food=steps_without_food,
    )
