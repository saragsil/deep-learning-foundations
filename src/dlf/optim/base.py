"""Optimizer base class (chapter 8)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from ..autodiff.tensor import Tensor

Closure = Callable[[], Tensor]


class Optimizer:
    """Holds a list of parameters and per-parameter state; subclasses implement ``_update``.

    ``weight_decay`` adds ``weight_decay * param`` to each gradient before the update, which is
    the gradient of an L2 penalty ``weight_decay / 2 * ||param||²`` (chapter 2's regularizer).

    Updates write to ``param.data`` in place, so they are never recorded in the graph.
    """

    def __init__(self, params: Iterable[Tensor], lr: float, weight_decay: float = 0.0) -> None:
        self.params = list(params)
        if not self.params:
            raise ValueError("optimizer got an empty parameter list")
        if lr <= 0:
            raise ValueError(f"learning rate must be positive, got {lr}")
        if weight_decay < 0:
            raise ValueError(f"weight_decay must be non-negative, got {weight_decay}")
        self.lr = lr
        self.weight_decay = weight_decay
        self.state: list[dict[str, Any]] = [{} for _ in self.params]
        self.steps = 0

    def zero_grad(self) -> None:
        for param in self.params:
            param.grad = None

    def step(self, closure: Closure | None = None) -> Tensor | None:
        """Update every parameter that has a gradient.

        ``closure``, if given, is called first; it should zero the gradients, recompute the
        loss, call ``backward()`` and return the loss, which ``step`` then returns.
        """
        loss = closure() if closure is not None else None
        self.steps += 1
        for param, state in zip(self.params, self.state, strict=True):
            if param.grad is None:
                continue
            grad = param.grad
            if self.weight_decay:
                grad = grad + self.weight_decay * param.data
            self._update(param, grad, state)
        return loss

    def _update(self, param: Tensor, grad: np.ndarray, state: dict[str, Any]) -> None:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}(lr={self.lr:g}, {len(self.params)} parameter tensors)"
