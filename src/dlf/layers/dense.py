"""Fully connected layers, activation layers and Sequential (chapter 3)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .. import activations
from ..autodiff.tensor import Tensor, as_tensor
from ..init import INITIALIZERS, RNG
from .base import Module, Parameter


class Dense(Module):
    """``y = x @ W + b`` with ``W`` of shape ``(in_features, out_features)``.

    Note: PyTorch's ``nn.Linear`` stores the transpose, ``(out_features, in_features)``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        init: str = "xavier_uniform",
        rng: RNG = None,
    ) -> None:
        if init not in INITIALIZERS:
            raise ValueError(f"unknown init {init!r}; choose from {sorted(INITIALIZERS)}")
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(INITIALIZERS[init](in_features, out_features, rng))
        self.bias = Parameter(np.zeros(out_features)) if bias else None

    def forward(self, x) -> Tensor:
        out = as_tensor(x) @ self.weight
        return out + self.bias if self.bias is not None else out

    def __repr__(self) -> str:
        return f"Dense({self.in_features}, {self.out_features}, bias={self.bias is not None})"


class Activation(Module):
    """Wraps an activation function so it can sit inside :class:`Sequential`."""

    def __init__(self, fn: Callable[[Tensor], Tensor]) -> None:
        self.fn = fn

    def forward(self, x) -> Tensor:
        return self.fn(as_tensor(x))

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class Identity(Activation):
    def __init__(self) -> None:
        super().__init__(activations.linear)


class Sigmoid(Activation):
    def __init__(self) -> None:
        super().__init__(activations.sigmoid)


class Tanh(Activation):
    def __init__(self) -> None:
        super().__init__(activations.tanh)


class ReLU(Activation):
    def __init__(self) -> None:
        super().__init__(activations.relu)


class Sequential(Module):
    """Applies its layers in order."""

    def __init__(self, *layers: Module) -> None:
        self.layers = list(layers)

    def forward(self, x) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def __getitem__(self, i: int) -> Module:
        return self.layers[i]

    def __len__(self) -> int:
        return len(self.layers)

    def __repr__(self) -> str:
        inner = "\n".join(f"  ({i}): {layer!r}" for i, layer in enumerate(self.layers))
        return f"Sequential(\n{inner}\n)"
