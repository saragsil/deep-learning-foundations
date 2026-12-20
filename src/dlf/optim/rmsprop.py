"""RMSprop (Hinton, Coursera lecture 6e, 2012)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from ..autodiff.tensor import Tensor
from .base import Optimizer


class RMSprop(Optimizer):
    """Adagrad with a *moving average* of squared gradients instead of a sum.

    ``E[g²] ← α·E[g²] + (1-α)·g²`` and ``θ ← θ - lr · g / (√E[g²] + eps)``. The average
    forgets old gradients (roughly the last ``1/(1-α)`` steps), so the step size no longer
    decays to zero.

    ``centered=True`` divides by an estimate of the gradient's standard deviation instead of
    its RMS; ``momentum`` accumulates the normalised steps. Matches ``torch.optim.RMSprop``.
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-2,
        alpha: float = 0.99,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        momentum: float = 0.0,
        centered: bool = False,
    ) -> None:
        super().__init__(params, lr, weight_decay)
        if not 0.0 <= alpha < 1.0:
            raise ValueError(f"alpha must be in [0, 1), got {alpha}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}")
        self.alpha = alpha
        self.eps = eps
        self.momentum = momentum
        self.centered = centered

    def _update(self, param: Tensor, grad: np.ndarray, state: dict[str, Any]) -> None:
        if not state:
            state["square_avg"] = np.zeros_like(param.data)
            state["grad_avg"] = np.zeros_like(param.data)
            state["buffer"] = np.zeros_like(param.data)
        a = self.alpha
        square_avg = state["square_avg"]
        square_avg *= a
        square_avg += (1.0 - a) * grad * grad
        if self.centered:
            grad_avg = state["grad_avg"]
            grad_avg *= a
            grad_avg += (1.0 - a) * grad
            variance = np.maximum(square_avg - grad_avg * grad_avg, 0.0)
            denom = np.sqrt(variance) + self.eps
        else:
            denom = np.sqrt(square_avg) + self.eps
        if self.momentum:
            buffer = state["buffer"]
            buffer *= self.momentum
            buffer += grad / denom
            param.data -= self.lr * buffer
        else:
            param.data -= self.lr * grad / denom
