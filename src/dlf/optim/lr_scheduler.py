"""Learning-rate schedules, i.e. annealing (chapter 8).

A scheduler wraps an optimizer and rewrites ``optimizer.lr`` each time :meth:`step` is
called, usually once per epoch. Every schedule is a closed-form function of the epoch
number, so the sequence is easy to plot and reason about. Names and arguments follow
``torch.optim.lr_scheduler``.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from .base import Optimizer


class LRScheduler:
    """Base class: subclasses implement ``lr_at(epoch)``; epoch 0 is the starting rate."""

    def __init__(self, optimizer: Optimizer) -> None:
        self.optimizer = optimizer
        self.base_lr = optimizer.lr
        self.epoch = 0

    def lr_at(self, epoch: int) -> float:
        raise NotImplementedError

    def step(self) -> float:
        """Advance one epoch, set the optimizer's learning rate, and return it."""
        self.epoch += 1
        self.optimizer.lr = self.lr_at(self.epoch)
        return self.optimizer.lr

    @property
    def lr(self) -> float:
        return self.optimizer.lr


class LambdaLR(LRScheduler):
    """``lr = base_lr · fn(epoch)`` for any function ``fn``."""

    def __init__(self, optimizer: Optimizer, lr_lambda: Callable[[int], float]) -> None:
        super().__init__(optimizer)
        self.lr_lambda = lr_lambda

    def lr_at(self, epoch: int) -> float:
        return self.base_lr * self.lr_lambda(epoch)


class StepLR(LRScheduler):
    """Multiply the rate by ``gamma`` every ``step_size`` epochs (a staircase)."""

    def __init__(self, optimizer: Optimizer, step_size: int, gamma: float = 0.1) -> None:
        super().__init__(optimizer)
        if step_size < 1:
            raise ValueError(f"step_size must be at least 1, got {step_size}")
        self.step_size = step_size
        self.gamma = gamma

    def lr_at(self, epoch: int) -> float:
        return self.base_lr * self.gamma ** (epoch // self.step_size)


class ExponentialLR(LRScheduler):
    """``lr = base_lr · gammaᵉᵖᵒᶜʰ``: a smooth version of :class:`StepLR`."""

    def __init__(self, optimizer: Optimizer, gamma: float) -> None:
        super().__init__(optimizer)
        self.gamma = gamma

    def lr_at(self, epoch: int) -> float:
        return self.base_lr * self.gamma**epoch


class InverseTimeLR(LRScheduler):
    """``lr = base_lr / (1 + decay · epoch)``, the classic ``1/t`` annealing.

    Its rates satisfy the Robbins–Monro conditions (``Σ lr = ∞``, ``Σ lr² < ∞``) under which
    SGD on a convex problem converges despite gradient noise. A constant rate does not: the
    iterates keep bouncing in a noise ball around the minimum.
    """

    def __init__(self, optimizer: Optimizer, decay: float) -> None:
        super().__init__(optimizer)
        if decay < 0:
            raise ValueError(f"decay must be non-negative, got {decay}")
        self.decay = decay

    def lr_at(self, epoch: int) -> float:
        return self.base_lr / (1.0 + self.decay * epoch)


class CosineAnnealingLR(LRScheduler):
    """Half a cosine from ``base_lr`` down to ``eta_min`` over ``T_max`` epochs.

    Past ``T_max`` the cosine continues, so the rate rises again (as in PyTorch).
    """

    def __init__(self, optimizer: Optimizer, T_max: int, eta_min: float = 0.0) -> None:  # noqa: N803
        super().__init__(optimizer)
        if T_max < 1:
            raise ValueError(f"T_max must be at least 1, got {T_max}")
        self.T_max = T_max
        self.eta_min = eta_min

    def lr_at(self, epoch: int) -> float:
        cosine = (1.0 + math.cos(math.pi * epoch / self.T_max)) / 2.0
        return self.eta_min + (self.base_lr - self.eta_min) * cosine
