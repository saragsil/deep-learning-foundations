"""Optimizer base class (chapter 8)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from ..autodiff.tensor import Tensor


class Optimizer:
    """Holds a list of parameters and per-parameter state; subclasses implement ``_update``.

    Updates write to ``param.data`` in place, so they are never recorded in the graph.
    """

    def __init__(self, params: Iterable[Tensor], lr: float) -> None:
        self.params = list(params)
        if not self.params:
            raise ValueError("optimizer got an empty parameter list")
        if lr <= 0:
            raise ValueError(f"learning rate must be positive, got {lr}")
        self.lr = lr
        self.state: list[dict[str, Any]] = [{} for _ in self.params]
        self.steps = 0

    def zero_grad(self) -> None:
        for param in self.params:
            param.grad = None

    def step(self) -> None:
        self.steps += 1
        for param, state in zip(self.params, self.state, strict=True):
            if param.grad is not None:
                self._update(param, param.grad, state)

    def _update(self, param: Tensor, grad: np.ndarray, state: dict[str, Any]) -> None:
        raise NotImplementedError
