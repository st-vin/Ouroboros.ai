"""In-memory experience replay buffer."""
from __future__ import annotations
import random
from typing import TypedDict


class Experience(TypedDict):
    state: list[float]
    action: int
    reward: float
    next_state: list[float]
    done: bool


class ReplayBuffer:
    def __init__(self, max_size: int = 10_000):
        self._buf: list[Experience] = []
        self._max = max_size

    def push(self, exp: Experience) -> None:
        if len(self._buf) >= self._max:
            self._buf.pop(0)
        self._buf.append(exp)

    def sample(self, n: int) -> list[Experience]:
        return random.sample(self._buf, min(n, len(self._buf)))

    @property
    def size(self) -> int:
        return len(self._buf)
