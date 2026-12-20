"""Module and Parameter: the containers every layer builds on."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from ..autodiff.tensor import Tensor


class Parameter(Tensor):
    """A trainable leaf tensor. Copies its initial data so optimisers never alias user arrays."""

    def __init__(self, data) -> None:
        super().__init__(np.array(data, dtype=np.float64), requires_grad=True)


class Module:
    """Base class for layers and models.

    Subclasses assign :class:`Parameter` and :class:`Module` objects (or lists of them) as
    attributes and implement :meth:`forward`; parameters are discovered automatically.
    """

    training = True

    def forward(self, *args, **kwargs) -> Tensor:
        raise NotImplementedError

    def __call__(self, *args, **kwargs) -> Tensor:
        return self.forward(*args, **kwargs)

    def named_parameters(self, prefix: str = "") -> Iterator[tuple[str, Parameter]]:
        seen: set[int] = set()
        for name, value in vars(self).items():
            for full, param in _walk(f"{prefix}{name}", value):
                if id(param) not in seen:
                    seen.add(id(param))
                    yield full, param

    def parameters(self) -> Iterator[Parameter]:
        for _, param in self.named_parameters():
            yield param

    def zero_grad(self) -> None:
        for param in self.parameters():
            param.grad = None

    def train(self, mode: bool = True) -> Module:
        """Switch training-only behaviour (dropout, batch norm) on or off, recursively."""
        self.training = mode
        for value in vars(self).values():
            for child in value if isinstance(value, (list, tuple)) else [value]:
                if isinstance(child, Module):
                    child.train(mode)
        return self

    def eval(self) -> Module:
        return self.train(False)


def _walk(name: str, value) -> Iterator[tuple[str, Parameter]]:
    if isinstance(value, Parameter):
        yield name, value
    elif isinstance(value, Module):
        yield from value.named_parameters(prefix=f"{name}.")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            yield from _walk(f"{name}.{i}", item)
