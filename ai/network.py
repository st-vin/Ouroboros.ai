"""Pure numpy neural network — no torch, no wheel compilation."""
from __future__ import annotations
import numpy as np


class NeuralNet:
    """3-layer fully-connected network with ReLU activations."""

    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # He initialization
        self.W1 = np.random.randn(hidden_size, input_size) * np.sqrt(2 / input_size)
        self.b1 = np.zeros(hidden_size)
        self.W2 = np.random.randn(hidden_size, hidden_size) * np.sqrt(2 / hidden_size)
        self.b2 = np.zeros(hidden_size)
        self.W3 = np.random.randn(output_size, hidden_size) * np.sqrt(2 / hidden_size)
        self.b3 = np.zeros(output_size)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: (input_size,) or (batch, input_size) → (1 or batch, output_size)"""
        if x.ndim == 1:
            x = x.reshape(1, -1)
        h1 = np.maximum(0, x @ self.W1.T + self.b1)
        h2 = np.maximum(0, h1 @ self.W2.T + self.b2)
        return h2 @ self.W3.T + self.b3

    def copy_from(self, other: "NeuralNet") -> None:
        self.W1 = other.W1.copy()
        self.b1 = other.b1.copy()
        self.W2 = other.W2.copy()
        self.b2 = other.b2.copy()
        self.W3 = other.W3.copy()
        self.b3 = other.b3.copy()

    def perturb(self, scale: float = 0.05) -> None:
        """Slightly randomize weights — used to create the second ensemble member."""
        self.W1 += np.random.randn(*self.W1.shape) * scale
        self.W2 += np.random.randn(*self.W2.shape) * scale
        self.W3 += np.random.randn(*self.W3.shape) * scale

    def update_sgd(self, grads: dict, lr: float = 0.001) -> None:
        """SGD update with gradient clipping."""
        clip = lambda g: np.clip(g, -1.0, 1.0)
        self.W1 -= lr * clip(grads["W1"])
        self.b1 -= lr * clip(grads["b1"])
        self.W2 -= lr * clip(grads["W2"])
        self.b2 -= lr * clip(grads["b2"])
        self.W3 -= lr * clip(grads["W3"])
        self.b3 -= lr * clip(grads["b3"])

    def get_weights(self) -> dict:
        return {
            "W1": self.W1.copy(), "b1": self.b1.copy(),
            "W2": self.W2.copy(), "b2": self.b2.copy(),
            "W3": self.W3.copy(), "b3": self.b3.copy(),
        }

    def set_weights(self, w: dict) -> None:
        self.W1 = w["W1"].copy()
        self.b1 = w["b1"].copy()
        self.W2 = w["W2"].copy()
        self.b2 = w["b2"].copy()
        self.W3 = w["W3"].copy()
        self.b3 = w["b3"].copy()
