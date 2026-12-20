"""Resilient backpropagation (Riedmiller & Braun, 1993)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from ..autodiff.tensor import Tensor
from .base import Optimizer


class Rprop(Optimizer):
    """Uses only the *sign* of each gradient coordinate, with a step size per coordinate.

    If a coordinate's gradient keeps its sign, its step grows by ``etas[1]``; if the sign
    flips, the last step overshot a minimum, so the step shrinks by ``etas[0]`` and that
    coordinate skips one update. Steps stay within ``step_sizes``.

    Gradient magnitudes are ignored, so mini-batch noise easily flips signs: Rprop is meant
    for full-batch training. ``lr`` is only the initial step size, so learning-rate schedules
    have no effect. Matches ``torch.optim.Rprop``.
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-2,
        etas: tuple[float, float] = (0.5, 1.2),
        step_sizes: tuple[float, float] = (1e-6, 50.0),
    ) -> None:
        super().__init__(params, lr)
        eta_minus, eta_plus = etas
        if not 0.0 < eta_minus < 1.0 < eta_plus:
            raise ValueError(f"need 0 < etas[0] < 1 < etas[1], got {etas}")
        self.etas = etas
        self.step_sizes = step_sizes

    def _update(self, param: Tensor, grad: np.ndarray, state: dict[str, Any]) -> None:
        if not state:
            state["prev"] = np.zeros_like(param.data)
            state["step_size"] = np.full_like(param.data, self.lr)
        eta_minus, eta_plus = self.etas
        agreement = grad * state["prev"]
        factor = np.where(agreement > 0, eta_plus, np.where(agreement < 0, eta_minus, 1.0))
        step_size = np.clip(state["step_size"] * factor, *self.step_sizes)
        grad = np.where(agreement < 0, 0.0, grad)  # sign flipped: skip this coordinate once
        param.data -= np.sign(grad) * step_size
        state["step_size"] = step_size
        state["prev"] = grad
