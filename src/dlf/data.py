"""Toy datasets and batching helpers, NumPy only."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from .init import RNG, _rng


def make_sine(n_samples: int = 20, noise: float = 0.2, rng: RNG = None):
    """``y = sin(2πx) + noise`` for ``x`` uniform on [0, 1]: a classic over/underfitting demo."""
    gen = _rng(rng)
    x = np.sort(gen.uniform(0.0, 1.0, n_samples))
    y = np.sin(2 * np.pi * x) + gen.normal(0.0, noise, n_samples)
    return x, y


def make_moons(n_samples: int = 1000, noise: float = 0.1, rng: RNG = None):
    """Two interleaving half circles, labels 0 and 1. Not linearly separable."""
    gen = _rng(rng)
    n_outer = n_samples // 2
    n_inner = n_samples - n_outer
    t_outer = np.linspace(0, np.pi, n_outer)
    t_inner = np.linspace(0, np.pi, n_inner)
    outer = np.column_stack([np.cos(t_outer), np.sin(t_outer)])
    inner = np.column_stack([1 - np.cos(t_inner), 0.5 - np.sin(t_inner)])
    X = np.vstack([outer, inner]) + gen.normal(0.0, noise, (n_samples, 2))
    y = np.concatenate([np.zeros(n_outer, dtype=int), np.ones(n_inner, dtype=int)])
    order = gen.permutation(n_samples)
    return X[order], y[order]


def polynomial_features(x: np.ndarray, degree: int) -> np.ndarray:
    """Columns ``[1, x, x², ..., x^degree]`` for a 1-D input."""
    return np.vander(np.asarray(x, dtype=np.float64), degree + 1, increasing=True)


def one_hot(labels: np.ndarray, num_classes: int | None = None) -> np.ndarray:
    labels = np.asarray(labels, dtype=int)
    num_classes = int(labels.max()) + 1 if num_classes is None else num_classes
    return np.eye(num_classes)[labels]


def train_val_split(X: np.ndarray, y: np.ndarray, val_fraction: float = 0.2, rng: RNG = None):
    """Shuffle once, then hold out ``val_fraction`` of the rows for validation."""
    order = _rng(rng).permutation(len(X))
    n_val = int(round(len(X) * val_fraction))
    val, train = order[:n_val], order[n_val:]
    return X[train], X[val], y[train], y[val]


def minibatches(
    X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool = True, rng: RNG = None
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(X_batch, y_batch)`` pairs covering the data once (one epoch)."""
    order = _rng(rng).permutation(len(X)) if shuffle else np.arange(len(X))
    for start in range(0, len(X), batch_size):
        idx = order[start : start + batch_size]
        yield X[idx], y[idx]
