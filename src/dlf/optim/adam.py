"""Adam (Kingma & Ba, 2015)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from ..autodiff.tensor import Tensor
from .base import Optimizer


class Adam(Optimizer):
    """Momentum on the gradient plus RMSprop-style scaling, both bias-corrected.

    ``m ← β₁·m + (1-β₁)·g`` and ``v ← β₂·v + (1-β₂)·g²`` start at zero, so early on they
    underestimate the true averages. Dividing by ``1 - βᵗ`` removes that bias:
    ``θ ← θ - lr · m̂ / (√v̂ + eps)`` with ``m̂ = m / (1-β₁ᵗ)`` and ``v̂ = v / (1-β₂ᵗ)``.

    Matches ``torch.optim.Adam`` (``amsgrad=False``); ``weight_decay`` is the classic L2
    penalty added to the gradient, not AdamW's decoupled decay.
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr, weight_decay)
        if not all(0.0 <= b < 1.0 for b in betas):
            raise ValueError(f"betas must be in [0, 1), got {betas}")
        self.betas = betas
        self.eps = eps

    def _update(self, param: Tensor, grad: np.ndarray, state: dict[str, Any]) -> None:
        if not state:
            state["step"] = 0
            state["m"] = np.zeros_like(param.data)
            state["v"] = np.zeros_like(param.data)
        beta1, beta2 = self.betas
        state["step"] += 1
        t = state["step"]
        m, v = state["m"], state["v"]
        m *= beta1
        m += (1.0 - beta1) * grad
        v *= beta2
        v += (1.0 - beta2) * grad * grad
        m_hat = m / (1.0 - beta1**t)
        v_hat = v / (1.0 - beta2**t)
        param.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
