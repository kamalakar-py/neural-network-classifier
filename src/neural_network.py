"""
Feedforward neural network from scratch (NumPy only).

- Hidden layers: ReLU
- Output layer: Softmax
- Loss: Cross-entropy
- Optimization: batch gradient descent with backpropagation
"""

from __future__ import annotations

import numpy as np


def softmax(z: np.ndarray) -> np.ndarray:
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0, z)


class NeuralNetwork:
    def __init__(
        self,
        layer_sizes: list[int],
        learning_rate: float = 0.1,
        seed: int = 42,
    ) -> None:
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes must have at least input and output sizes")
        self.layer_sizes = layer_sizes
        self.learning_rate = learning_rate
        rng = np.random.default_rng(seed)
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for i in range(len(layer_sizes) - 1):
            fan_in = layer_sizes[i]
            # He initialization for ReLU hidden layers; Xavier-style for last if needed
            scale = np.sqrt(2.0 / fan_in)
            w = rng.normal(0, scale, size=(fan_in, layer_sizes[i + 1]))
            b = np.zeros((1, layer_sizes[i + 1]), dtype=np.float64)
            self.weights.append(w)
            self.biases.append(b)

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        """Returns probabilities, pre-activations (z), and post-activations (a)."""
        activations: list[np.ndarray] = [X]
        zs: list[np.ndarray] = []
        current = X
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = current @ w + b
            zs.append(z)
            if i < len(self.weights) - 1:
                current = relu(z)
            else:
                current = softmax(z)
            activations.append(current)
        return current, zs, activations

    @staticmethod
    def cross_entropy_loss(probs: np.ndarray, y_one_hot: np.ndarray) -> float:
        m = y_one_hot.shape[0]
        clipped = np.clip(probs, 1e-12, 1.0)
        return float(-np.sum(y_one_hot * np.log(clipped)) / m)

    def backward(
        self,
        X: np.ndarray,
        y_one_hot: np.ndarray,
        zs: list[np.ndarray],
        activations: list[np.ndarray],
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        m = X.shape[0]
        grad_w: list[np.ndarray] = [np.zeros_like(w) for w in self.weights]
        grad_b: list[np.ndarray] = [np.zeros_like(b) for b in self.biases]

        # Softmax + cross-entropy gradient at output
        delta = (activations[-1] - y_one_hot) / m

        for layer in reversed(range(len(self.weights))):
            a_prev = activations[layer]
            grad_w[layer] = a_prev.T @ delta
            grad_b[layer] = np.sum(delta, axis=0, keepdims=True)

            if layer > 0:
                delta = (delta @ self.weights[layer].T) * (zs[layer - 1] > 0)

        return grad_w, grad_b

    def update(self, grad_w: list[np.ndarray], grad_b: list[np.ndarray]) -> None:
        for i in range(len(self.weights)):
            self.weights[i] -= self.learning_rate * grad_w[i]
            self.biases[i] -= self.learning_rate * grad_b[i]

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 2000,
        verbose_every: int = 0,
    ) -> list[float]:
        num_classes = self.layer_sizes[-1]
        y_oh = np.zeros((y.shape[0], num_classes), dtype=np.float64)
        y_oh[np.arange(y.shape[0]), y] = 1.0

        history: list[float] = []
        for epoch in range(1, epochs + 1):
            probs, zs, activations = self.forward(X)
            loss = self.cross_entropy_loss(probs, y_oh)
            history.append(loss)
            grad_w, grad_b = self.backward(X, y_oh, zs, activations)
            self.update(grad_w, grad_b)
            if verbose_every and epoch % verbose_every == 0:
                acc = self.accuracy(X, y)
                print(f"  epoch {epoch:5d} | loss {loss:.4f} | train acc {acc:.2%}")
        return history

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs, _, _ = self.forward(X)
        return np.argmax(probs, axis=1)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        preds = self.predict(X)
        return float(np.mean(preds == y))
