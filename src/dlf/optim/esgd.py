"""Equilibrated SGD (Dauphin, de Vries & Bengio, 2015)."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ..autodiff.tensor import Tensor
from ..init import RNG, _rng
from .base import Closure, Optimizer


class ESGD(Optimizer):
    """SGD preconditioned by the row norms of the Hessian, estimated with random probes.

    For ``v ~ N(0, I)``, ``E[(Hv)ᵢ²] = Σⱼ Hᵢⱼ²``, so averaging ``(Hv)²`` over random ``v``
    estimates the squared norm of each Hessian row. The update is
    ``θ ← θ - lr · g / (√D + damping)`` with ``D`` that average. Unlike the diagonal of the
    Hessian, row norms are never negative, so the preconditioner stays well defined near
    saddle points, where curvature has both signs.

    ``H·v`` is approximated by central differences of the gradient,
    ``(∇L(θ + r·v) - ∇L(θ - r·v)) / 2r``, so :meth:`step` needs a closure that recomputes
    the loss and gradients, and every curvature estimate costs two extra backward passes.
    The estimate is refreshed every ``hessian_every`` steps (the paper uses 20).

    Early estimates rest on very few probes, so some coordinates can get a near-zero ``D``
    and a huge step; ``damping`` bounds that. Like the learning rate, it needs tuning.

    ``decay=None`` keeps a plain running mean of ``(Hv)²`` as in the paper. A float in
    (0, 1) keeps an exponentially weighted average instead (bias-corrected), the variant
    described in the book.

    No mainstream framework ships ESGD, so it is tested against the closed form on
    quadratics rather than against PyTorch.
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-2,
        damping: float = 1e-2,
        hessian_every: int = 20,
        decay: float | None = None,
        fd_eps: float = 1e-5,
        rng: RNG = None,
    ) -> None:
        super().__init__(params, lr)
        if hessian_every < 1:
            raise ValueError(f"hessian_every must be at least 1, got {hessian_every}")
        if decay is not None and not 0.0 < decay < 1.0:
            raise ValueError(f"decay must be None or in (0, 1), got {decay}")
        self.damping = damping
        self.hessian_every = hessian_every
        self.decay = decay
        self.fd_eps = fd_eps
        self.rng = _rng(rng)
        self.estimates = 0

    def step(self, closure: Closure | None = None) -> Tensor:
        if closure is None:
            raise ValueError(
                "ESGD.step needs a closure that zeroes the gradients, recomputes the loss, "
                "calls backward() and returns the loss"
            )
        loss = closure()
        grads = [None if p.grad is None else p.grad.copy() for p in self.params]
        if self.steps % self.hessian_every == 0:
            self._estimate_curvature(closure)
        self.steps += 1

        for param, grad, precond in zip(self.params, grads, self.preconditioner(), strict=True):
            if grad is not None:
                param.data -= self.lr * grad / (precond + self.damping)
            param.grad = grad  # leave the gradient at the starting point, like other optimizers
        return loss

    def preconditioner(self) -> list[np.ndarray]:
        """The current estimate of each Hessian row norm, ``√D``, one array per parameter."""
        out = []
        for param, state in zip(self.params, self.state, strict=True):
            total = state.get("curvature")
            if total is None:
                out.append(np.zeros_like(param.data))
            elif self.decay is None:
                out.append(np.sqrt(total / self.estimates))
            else:
                out.append(np.sqrt(total / (1.0 - self.decay**self.estimates)))
        return out

    def _estimate_curvature(self, closure: Closure) -> None:
        origin = [p.data.copy() for p in self.params]
        probes = [self.rng.standard_normal(p.shape) for p in self.params]

        def grads_at(sign: float) -> list[np.ndarray]:
            for param, x0, v in zip(self.params, origin, probes, strict=True):
                param.data[...] = x0 + sign * self.fd_eps * v
            closure()
            return [np.zeros(p.shape) if p.grad is None else p.grad.copy() for p in self.params]

        g_plus, g_minus = grads_at(+1.0), grads_at(-1.0)
        for param, x0 in zip(self.params, origin, strict=True):
            param.data[...] = x0

        self.estimates += 1
        for state, gp, gm in zip(self.state, g_plus, g_minus, strict=True):
            hv_squared = ((gp - gm) / (2.0 * self.fd_eps)) ** 2
            total = state.get("curvature", 0.0)
            if self.decay is None:
                state["curvature"] = total + hv_squared
            else:
                state["curvature"] = self.decay * total + (1.0 - self.decay) * hv_squared
