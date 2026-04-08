"""Double DQN Ensemble Agent with Active RL uncertainty + Persistent KB integration."""
from __future__ import annotations
import numpy as np
import uuid
import json
import time
from pathlib import Path
from typing import Optional

from ai.network import NeuralNet
from ai.memory import ReplayBuffer, Experience
from ai.knowledge_base import save_percept, load_top_percepts, get_stats, init_db
from engine.snake import (
    GameState, GRID_SIZE, DIRECTIONS,
    get_valid_directions, is_opposite, DIR_VEC,
)
from engine.pathfinder import compute_astar_ignoring_tail

# ── Hyperparameters ───────────────────────────────────────────────────────────
INPUT_SIZE = 24
HIDDEN_SIZE = 128
OUTPUT_SIZE = 4  # UP DOWN LEFT RIGHT

GAMMA = 0.95
LR = 0.001
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 0.9995
BATCH_SIZE = 64
TARGET_UPDATE_STEPS = 200
UNCERTAINTY_THRESHOLD = 0.5
INTRINSIC_REWARD = 0.3

# Save to KB only at critical moments:
KB_EVENTS = {"death", "fruit_eaten", "high_uncertainty"}
CHECKPOINT_PATH = Path("agent_checkpoint.npz")
CHECKPOINT_SAVE_STEPS = 500


class DQNAgent:
    def __init__(self):
        init_db()

        self.online = NeuralNet(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE)
        self.online2 = NeuralNet(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE)
        self.online2.copy_from(self.online)
        self.online2.perturb(0.05)

        self.target = NeuralNet(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE)
        self.target2 = NeuralNet(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE)
        self.target.copy_from(self.online)
        self.target2.copy_from(self.online2)

        self.buffer = ReplayBuffer(10_000)
        self._warm_start()

        self.epsilon: float = EPSILON_START
        self.episode: int = 0
        self.steps: int = 0
        self.last_loss: float = 0.0
        self.last_uncertainty: float = 0.0
        self.last_action_mode: str = "random"
        self.last_following_astar: bool = False
        self.score_history: list[int] = []
        self.checkpoint_loaded: bool = False
        self.last_checkpoint_save_time: float = 0.0

        self.session_id: str = str(uuid.uuid4())
        self._checkpoint_path = CHECKPOINT_PATH
        self._load_checkpoint()

    # ── Warm-start from KB ────────────────────────────────────────────────────

    def _warm_start(self) -> None:
        percepts = load_top_percepts(1000)
        for p in percepts:
            self.buffer.push(Experience(
                state=p["state"],
                action=p["action"],
                reward=p["reward"],
                next_state=p["next_state"],
                done=p["done"],
            ))

    def _save_checkpoint(self) -> None:
        metadata = {
            "epsilon": float(self.epsilon),
            "episode": int(self.episode),
            "steps": int(self.steps),
            "score_history": [int(s) for s in self.score_history[-50:]],
            "saved_at": float(time.time()),
        }

        online_w = self.online.get_weights()
        online2_w = self.online2.get_weights()
        target_w = self.target.get_weights()
        target2_w = self.target2.get_weights()

        tmp_path = self._checkpoint_path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp_path,
            meta=np.array([json.dumps(metadata)]),
            online_W1=online_w["W1"], online_b1=online_w["b1"],
            online_W2=online_w["W2"], online_b2=online_w["b2"],
            online_W3=online_w["W3"], online_b3=online_w["b3"],
            online2_W1=online2_w["W1"], online2_b1=online2_w["b1"],
            online2_W2=online2_w["W2"], online2_b2=online2_w["b2"],
            online2_W3=online2_w["W3"], online2_b3=online2_w["b3"],
            target_W1=target_w["W1"], target_b1=target_w["b1"],
            target_W2=target_w["W2"], target_b2=target_w["b2"],
            target_W3=target_w["W3"], target_b3=target_w["b3"],
            target2_W1=target2_w["W1"], target2_b1=target2_w["b1"],
            target2_W2=target2_w["W2"], target2_b2=target2_w["b2"],
            target2_W3=target2_w["W3"], target2_b3=target2_w["b3"],
        )
        tmp_path.replace(self._checkpoint_path)
        self.last_checkpoint_save_time = metadata["saved_at"]

    def _load_checkpoint(self) -> None:
        if not self._checkpoint_path.exists():
            return
        try:
            ckpt = np.load(self._checkpoint_path, allow_pickle=False)
            meta_raw = ckpt["meta"][0]
            meta = json.loads(str(meta_raw))

            self.online.set_weights({
                "W1": ckpt["online_W1"], "b1": ckpt["online_b1"],
                "W2": ckpt["online_W2"], "b2": ckpt["online_b2"],
                "W3": ckpt["online_W3"], "b3": ckpt["online_b3"],
            })
            self.online2.set_weights({
                "W1": ckpt["online2_W1"], "b1": ckpt["online2_b1"],
                "W2": ckpt["online2_W2"], "b2": ckpt["online2_b2"],
                "W3": ckpt["online2_W3"], "b3": ckpt["online2_b3"],
            })
            self.target.set_weights({
                "W1": ckpt["target_W1"], "b1": ckpt["target_b1"],
                "W2": ckpt["target_W2"], "b2": ckpt["target_b2"],
                "W3": ckpt["target_W3"], "b3": ckpt["target_b3"],
            })
            self.target2.set_weights({
                "W1": ckpt["target2_W1"], "b1": ckpt["target2_b1"],
                "W2": ckpt["target2_W2"], "b2": ckpt["target2_b2"],
                "W3": ckpt["target2_W3"], "b3": ckpt["target2_b3"],
            })

            self.epsilon = float(meta.get("epsilon", EPSILON_START))
            self.episode = int(meta.get("episode", 0))
            self.steps = int(meta.get("steps", 0))
            self.score_history = [int(s) for s in meta.get("score_history", [])][-50:]
            self.last_checkpoint_save_time = float(meta.get("saved_at", 0.0))
            self.checkpoint_loaded = True
        except Exception:
            self.checkpoint_loaded = False

    def save_checkpoint(self) -> None:
        self._save_checkpoint()

    # ── State encoding (24 features) ─────────────────────────────────────────

    def encode_state(self, state: GameState) -> np.ndarray:
        head = state.snake[0]
        fruit = state.fruit
        snake_set = set(state.snake)

        look_dirs = [(0, -1), (0, 1), (-1, 0), (1, 0)]

        # Danger + wall distances (4 + 4)
        dangers, distances = [], []
        for dx, dy in look_dirs:
            nx, ny = head[0] + dx, head[1] + dy
            in_wall = not (0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE)
            in_snake = (nx, ny) in snake_set
            dangers.append(1.0 if (in_wall or in_snake) else 0.0)

            dist, cx, cy = 0, head[0] + dx, head[1] + dy
            while 0 <= cx < GRID_SIZE and 0 <= cy < GRID_SIZE:
                dist += 1
                if (cx, cy) in snake_set:
                    break
                cx += dx; cy += dy
            distances.append(dist / GRID_SIZE)

        # Current direction one-hot (4)
        dir_oh = [1.0 if state.direction == d else 0.0 for d in DIRECTIONS]

        # A* suggestion one-hot (4) — using the "blind" planner
        astar_path = compute_astar_ignoring_tail(head, fruit, state.snake)
        astar_dir_oh = [0.0] * 4
        if astar_path:
            nxt = astar_path[0]
            dx, dy = nxt[0] - head[0], nxt[1] - head[1]
            astar_map = {(0, -1): 0, (0, 1): 1, (-1, 0): 2, (1, 0): 3}
            idx = astar_map.get((dx, dy), -1)
            if idx >= 0:
                astar_dir_oh[idx] = 1.0

        # Scalar features (8)
        dx_f = (fruit[0] - head[0]) / GRID_SIZE
        dy_f = (fruit[1] - head[1]) / GRID_SIZE
        snake_len = len(state.snake) / (GRID_SIZE * GRID_SIZE)
        speed_norm = (150 - state.speed) / 90.0
        hx, hy = head[0] / GRID_SIZE, head[1] / GRID_SIZE
        fx, fy = fruit[0] / GRID_SIZE, fruit[1] / GRID_SIZE

        return np.array(
            dangers + distances + dir_oh + astar_dir_oh +
            [dx_f, dy_f, snake_len, speed_norm, hx, hy, fx, fy],
            dtype=np.float32,
        )

    # ── Uncertainty ───────────────────────────────────────────────────────────

    def _uncertainty(self, q1: np.ndarray, q2: np.ndarray) -> float:
        return float(np.mean(np.abs(q1 - q2)))

    # ── Action selection ──────────────────────────────────────────────────────

    def select_action(self, state: GameState) -> str:
        enc = self.encode_state(state)
        valid = get_valid_directions(state.direction)
        q1 = self.online.forward(enc)[0]
        q2 = self.online2.forward(enc)[0]
        uncertainty = self._uncertainty(q1, q2)
        self.last_uncertainty = uncertainty
        avg_q = (q1 + q2) / 2

        if np.random.random() < self.epsilon:
            self.last_action_mode = "random"
            self.last_following_astar = False
            return np.random.choice(valid)  # type: ignore

        if uncertainty > UNCERTAINTY_THRESHOLD:
            # High disagreement → intrinsic exploration:
            # still try the A* suggestion first (to see if following it is fatal)
            self.last_action_mode = "explore"
            astar_path = compute_astar_ignoring_tail(
                state.snake[0], state.fruit, state.snake
            )
            if astar_path:
                nxt = astar_path[0]
                dx, dy = nxt[0] - state.snake[0][0], nxt[1] - state.snake[0][1]
                astar_dir = {(0,-1):"UP",(0,1):"DOWN",(-1,0):"LEFT",(1,0):"RIGHT"}.get((dx,dy))
                if astar_dir and astar_dir in valid:
                    self.last_following_astar = True
                    return astar_dir
            # Fall through to exploit if A* has no path
            self.last_following_astar = False

        self.last_action_mode = "exploit"
        # Pick best valid action
        best_dir = max(valid, key=lambda d: avg_q[DIRECTIONS.index(d)])

        # Check if we're following A*
        astar_path = compute_astar_ignoring_tail(
            state.snake[0], state.fruit, state.snake
        )
        astar_dir = None
        if astar_path:
            nxt = astar_path[0]
            dx, dy = nxt[0] - state.snake[0][0], nxt[1] - state.snake[0][1]
            astar_dir = {(0,-1):"UP",(0,1):"DOWN",(-1,0):"LEFT",(1,0):"RIGHT"}.get((dx,dy))
        self.last_following_astar = (best_dir == astar_dir)

        return best_dir

    # ── Reward ────────────────────────────────────────────────────────────────

    def compute_reward(self, prev: GameState, nxt: GameState) -> float:
        if not nxt.alive and nxt.collision_flag:
            return -10.0
        if nxt.score > prev.score:
            return 10.0
        if not nxt.alive:  # starvation
            return -10.0

        intrinsic = INTRINSIC_REWARD if self.last_uncertainty > UNCERTAINTY_THRESHOLD else 0.0

        prev_dist = abs(prev.snake[0][0] - prev.fruit[0]) + abs(prev.snake[0][1] - prev.fruit[1])
        nxt_dist = abs(nxt.snake[0][0] - nxt.fruit[0]) + abs(nxt.snake[0][1] - nxt.fruit[1])
        dist_reward = 0.1 if nxt_dist < prev_dist else -0.05

        return dist_reward + intrinsic

    # ── Train ─────────────────────────────────────────────────────────────────

    def train_step(self, prev: GameState, action: str, nxt: GameState) -> None:
        reward = self.compute_reward(prev, nxt)
        enc_prev = self.encode_state(prev).tolist()
        enc_nxt = self.encode_state(nxt).tolist()
        action_idx = DIRECTIONS.index(action)
        done = not nxt.alive

        exp = Experience(
            state=enc_prev,
            action=action_idx,
            reward=reward,
            next_state=enc_nxt,
            done=done,
        )
        self.buffer.push(exp)

        # ── KB: save Critical Moments only ───────────────────────────────────
        event_type: Optional[str] = None
        if done:
            event_type = "death"
        elif nxt.score > prev.score:
            event_type = "fruit_eaten"
        elif (
            self.last_action_mode != "random"
            and self.last_uncertainty > UNCERTAINTY_THRESHOLD
        ):
            event_type = "high_uncertainty"

        if event_type:
            save_percept(
                session_id=self.session_id,
                state=enc_prev,
                action=action_idx,
                reward=reward,
                next_state=enc_nxt,
                uncertainty=self.last_uncertainty,
                event_type=event_type,
                score=prev.score,
                snake_length=len(prev.snake),
            )

        self.steps += 1
        self.epsilon = max(EPSILON_END, self.epsilon * EPSILON_DECAY)

        if self.buffer.size >= BATCH_SIZE and self.steps % 4 == 0:
            self.last_loss = self._learn()

        if self.steps % TARGET_UPDATE_STEPS == 0:
            self.target.copy_from(self.online)
            self.target2.copy_from(self.online2)

        if self.steps % CHECKPOINT_SAVE_STEPS == 0:
            self._save_checkpoint()

    def _learn(self) -> float:
        batch = self.buffer.sample(BATCH_SIZE)
        states = np.array([e["state"] for e in batch], dtype=np.float32)
        actions = np.array([e["action"] for e in batch], dtype=np.int32)
        rewards = np.array([e["reward"] for e in batch], dtype=np.float32)
        next_states = np.array([e["next_state"] for e in batch], dtype=np.float32)
        dones = np.array([e["done"] for e in batch], dtype=np.float32)

        # Double DQN target
        nq1 = self.target.forward(next_states)
        nq2 = self.target2.forward(next_states)
        next_q = (nq1 + nq2) / 2
        max_nq = next_q.max(axis=1)
        targets = rewards + GAMMA * max_nq * (1 - dones)

        def train_one(net: NeuralNet) -> float:
            h1 = np.maximum(0, states @ net.W1.T + net.b1)
            h2 = np.maximum(0, h1 @ net.W2.T + net.b2)
            q = h2 @ net.W3.T + net.b3

            batch_idx = np.arange(BATCH_SIZE)
            errors = np.zeros_like(q)
            errors[batch_idx, actions] = q[batch_idx, actions] - targets
            local_loss = float(np.mean(errors[batch_idx, actions] ** 2))

            d_out = errors / BATCH_SIZE
            dW3 = d_out.T @ h2; db3 = d_out.sum(axis=0)
            dh2 = d_out @ net.W3; dh2 *= (h2 > 0)
            dW2 = dh2.T @ h1; db2 = dh2.sum(axis=0)
            dh1 = dh2 @ net.W2; dh1 *= (h1 > 0)
            dW1 = dh1.T @ states; db1 = dh1.sum(axis=0)

            net.update_sgd(
                {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3},
                lr=LR,
            )
            return local_loss

        loss1 = train_one(self.online)
        loss2 = train_one(self.online2)
        return (loss1 + loss2) / 2

    def on_episode_end(self, final_score: int) -> None:
        self.score_history = (self.score_history + [final_score])[-50:]
        self.episode += 1
        self._save_checkpoint()

    def get_stats(self) -> dict:
        kb = get_stats()
        return {
            "epsilon": round(self.epsilon, 4),
            "episode": self.episode,
            "uncertainty": round(self.last_uncertainty, 4),
            "action_mode": self.last_action_mode,
            "following_astar": self.last_following_astar,
            "buffer_size": self.buffer.size,
            "last_loss": round(self.last_loss, 6),
            "kb_total": kb["total"],
            "kb_by_type": kb["by_type"],
            "best_score_ever": kb["best_score_ever"],
            "checkpoint_loaded": self.checkpoint_loaded,
            "checkpoint_path": str(self._checkpoint_path),
            "checkpoint_saved_at": self.last_checkpoint_save_time,
        }
