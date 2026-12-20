"""Stochastic gradient descent with momentum and Nesterov momentum (chapter 8)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from ..autodiff.tensor import Tensor
from .base import Optimizer


class SGD(Optimizer):
    """Steepest descent on mini-batch gradients.

    With ``momentum`` μ the update keeps a velocity ``v ← μ·v + g`` and steps along it; with
    ``nesterov=True`` it steps along ``g + μ·v``, a look-ahead approximation. This matches
    PyTorch's ``torch.optim.SGD`` (dampening 0), so trajectories can be compared directly.
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 0.01,
        momentum: float = 0.0,
        nesterov: bool = False,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr, weight_decay)
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}")
        if nesterov and momentum <= 0:
            raise ValueError("Nesterov momentum needs momentum > 0")
        self.momentum = momentum
        self.nesterov = nesterov

    def _update(self, param: Tensor, grad: np.ndarray, state: dict[str, Any]) -> None:
        if self.momentum:
            velocity = state.get("velocity")
            velocity = grad.copy() if velocity is None else self.momentum * velocity + grad
            state["velocity"] = velocity
            grad = grad + self.momentum * velocity if self.nesterov else velocity
        param.data -= self.lr * grad
