"""Adadelta (Zeiler, 2012)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from ..autodiff.tensor import Tensor
from .base import Optimizer


class Adadelta(Optimizer):
    """RMSprop with the global learning rate replaced by the RMS of recent *updates*.

    ``Δθ = -(RMS[Δθ]_{t-1} / RMS[g]_t) · g``. Zeiler's argument is about units: in plain
    gradient descent the step has the units of the gradient, not of the parameter. The ratio
    of the two RMS values restores the parameter's units, like a diagonal Newton step.
    ``RMS[Δθ]`` lags one step behind because the current update is not known yet.

    ``lr`` is an extra scale on the update, ``1.0`` being the original algorithm.
    Matches ``torch.optim.Adadelta``.
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1.0,
        rho: float = 0.9,
        eps: float = 1e-6,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr, weight_decay)
        if not 0.0 <= rho <= 1.0:
            raise ValueError(f"rho must be in [0, 1], got {rho}")
        self.rho = rho
        self.eps = eps

    def _update(self, param: Tensor, grad: np.ndarray, state: dict[str, Any]) -> None:
        if not state:
            state["square_avg"] = np.zeros_like(param.data)
            state["acc_delta"] = np.zeros_like(param.data)
        rho, eps = self.rho, self.eps
        square_avg, acc_delta = state["square_avg"], state["acc_delta"]
        square_avg *= rho
        square_avg += (1.0 - rho) * grad * grad
        delta = np.sqrt(acc_delta + eps) / np.sqrt(square_avg + eps) * grad
        acc_delta *= rho
        acc_delta += (1.0 - rho) * delta * delta
        param.data -= self.lr * delta
