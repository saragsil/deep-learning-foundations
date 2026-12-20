"""Adagrad (Duchi, Hazan & Singer, 2011)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from ..autodiff.tensor import Tensor
from .base import Optimizer


class Adagrad(Optimizer):
    """Per-coordinate step sizes from the running *sum* of squared gradients.

    ``G ← G + g²`` and ``θ ← θ - lr · g / (√G + eps)``. Coordinates with large or frequent
    gradients slow down; rare ones keep large steps. Because ``G`` only grows, the effective
    learning rate shrinks towards zero, which RMSprop and Adadelta were designed to fix.

    Matches ``torch.optim.Adagrad``, including ``lr_decay`` (``lr / (1 + (t-1)·lr_decay)``)
    and ``initial_accumulator_value``.
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-2,
        lr_decay: float = 0.0,
        weight_decay: float = 0.0,
        initial_accumulator_value: float = 0.0,
        eps: float = 1e-10,
    ) -> None:
        super().__init__(params, lr, weight_decay)
        if lr_decay < 0 or initial_accumulator_value < 0 or eps < 0:
            raise ValueError("lr_decay, initial_accumulator_value and eps must be non-negative")
        self.lr_decay = lr_decay
        self.initial_accumulator_value = initial_accumulator_value
        self.eps = eps

    def _update(self, param: Tensor, grad: np.ndarray, state: dict[str, Any]) -> None:
        if not state:
            state["step"] = 0
            state["sum"] = np.full_like(param.data, self.initial_accumulator_value)
        state["step"] += 1
        lr = self.lr / (1.0 + (state["step"] - 1) * self.lr_decay)
        state["sum"] += grad * grad
        param.data -= lr * grad / (np.sqrt(state["sum"]) + self.eps)
