"""Reverse-mode automatic differentiation on NumPy arrays (chapters 4 and 9).

A :class:`Tensor` wraps a NumPy array. Every operation on tensors that require gradients
records its inputs and a function mapping the output's gradient to the inputs' gradients.
Calling :meth:`Tensor.backward` on a scalar walks that graph in reverse topological order
and accumulates gradients into the leaf tensors' ``.grad``, the way PyTorch does.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager

import numpy as np

_grad_enabled = True


@contextmanager
def no_grad() -> Iterator[None]:
    """Disable graph recording inside the block, e.g. for evaluation."""
    global _grad_enabled
    previous, _grad_enabled = _grad_enabled, False
    try:
        yield
    finally:
        _grad_enabled = previous


def _unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum ``grad`` down to ``shape``, undoing NumPy broadcasting."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


def as_tensor(value: Tensor | np.ndarray | float | Sequence) -> Tensor:
    """Return ``value`` unchanged if it is a Tensor, otherwise wrap it as a constant."""
    return value if isinstance(value, Tensor) else Tensor(value)


BackwardFn = Callable[[np.ndarray], Sequence[np.ndarray | None]]


class Tensor:
    """An n-dimensional array that can record operations for reverse-mode differentiation."""

    # Make ``ndarray <op> Tensor`` defer to Tensor's reflected operators.
    __array_ufunc__ = None

    def __init__(
        self,
        data: np.ndarray | float | Sequence,
        requires_grad: bool = False,
        _parents: tuple[Tensor, ...] = (),
        _op: str = "",
    ) -> None:
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad: np.ndarray | None = None
        self._parents = _parents
        self._op = _op
        self._backward_fn: BackwardFn | None = None

    # ------------------------------------------------------------------ basics
    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size

    @property
    def is_leaf(self) -> bool:
        return not self._parents

    def __len__(self) -> int:
        return len(self.data)

    def __repr__(self) -> str:
        flag = ", requires_grad=True" if self.requires_grad else ""
        return f"Tensor({np.array2string(self.data, precision=4)}{flag})"

    def numpy(self) -> np.ndarray:
        return self.data

    def item(self) -> float:
        return float(self.data)

    def detach(self) -> Tensor:
        """A constant tensor sharing this tensor's data."""
        return Tensor(self.data)

    # ------------------------------------------------------------ graph making
    @staticmethod
    def _make(data: np.ndarray, parents: tuple[Tensor, ...], op: str, fn: BackwardFn) -> Tensor:
        requires = _grad_enabled and any(p.requires_grad for p in parents)
        if not requires:
            return Tensor(data)
        out = Tensor(data, requires_grad=True, _parents=parents, _op=op)
        out._backward_fn = fn
        return out

    def backward(self, grad: np.ndarray | None = None) -> None:
        """Accumulate d(self)/d(leaf) into ``leaf.grad`` for every leaf that requires grad."""
        if not self.requires_grad:
            raise RuntimeError("backward() called on a tensor that does not require grad")
        if grad is None:
            if self.size != 1:
                raise RuntimeError("grad must be given for non-scalar outputs")
            grad = np.ones_like(self.data)
        grad = np.asarray(grad, dtype=np.float64)

        # Iterative post-order DFS: parents come before the nodes that use them.
        order: list[Tensor] = []
        visited: set[int] = set()
        stack: list[tuple[Tensor, bool]] = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
                continue
            if id(node) in visited:
                continue
            visited.add(id(node))
            stack.append((node, True))
            stack.extend((p, False) for p in node._parents if id(p) not in visited)

        grads: dict[int, np.ndarray] = {id(self): grad}
        for node in reversed(order):
            g = grads.pop(id(node), None)
            if g is None:
                continue
            if node.is_leaf:
                node.grad = g.copy() if node.grad is None else node.grad + g
                continue
            assert node._backward_fn is not None
            for parent, pg in zip(node._parents, node._backward_fn(g), strict=True):
                if pg is None or not parent.requires_grad:
                    continue
                pg = _unbroadcast(np.asarray(pg, dtype=np.float64), parent.shape)
                key = id(parent)
                grads[key] = grads[key] + pg if key in grads else pg

    # ------------------------------------------------------------- arithmetic
    def __add__(self, other) -> Tensor:
        other = as_tensor(other)
        return Tensor._make(self.data + other.data, (self, other), "add", lambda g: (g, g))

    __radd__ = __add__

    def __neg__(self) -> Tensor:
        return Tensor._make(-self.data, (self,), "neg", lambda g: (-g,))

    def __sub__(self, other) -> Tensor:
        other = as_tensor(other)
        return Tensor._make(self.data - other.data, (self, other), "sub", lambda g: (g, -g))

    def __rsub__(self, other) -> Tensor:
        return as_tensor(other) - self

    def __mul__(self, other) -> Tensor:
        other = as_tensor(other)
        a, b = self.data, other.data
        return Tensor._make(a * b, (self, other), "mul", lambda g: (g * b, g * a))

    __rmul__ = __mul__

    def __truediv__(self, other) -> Tensor:
        other = as_tensor(other)
        a, b = self.data, other.data
        return Tensor._make(a / b, (self, other), "div", lambda g: (g / b, -g * a / (b * b)))

    def __rtruediv__(self, other) -> Tensor:
        return as_tensor(other) / self

    def __pow__(self, exponent: float) -> Tensor:
        if isinstance(exponent, Tensor):
            raise TypeError("only scalar exponents are supported; use exp(b * log(a))")
        a = self.data
        return Tensor._make(
            a**exponent, (self,), "pow", lambda g: (g * exponent * a ** (exponent - 1),)
        )

    def __matmul__(self, other) -> Tensor:
        other = as_tensor(other)
        a, b = self.data, other.data

        def backward(g: np.ndarray):
            if a.ndim == 1 and b.ndim == 1:
                return g * b, g * a
            a2 = a[None, :] if a.ndim == 1 else a
            b2 = b[:, None] if b.ndim == 1 else b
            g2 = g
            if a.ndim == 1:
                g2 = np.expand_dims(g2, -2)
            if b.ndim == 1:
                g2 = np.expand_dims(g2, -1)
            ga = g2 @ np.swapaxes(b2, -1, -2)
            gb = np.swapaxes(a2, -1, -2) @ g2
            if a.ndim == 1:
                ga = ga.squeeze(-2)
            if b.ndim == 1:
                gb = gb.squeeze(-1)
            return ga, gb

        return Tensor._make(a @ b, (self, other), "matmul", backward)

    def __rmatmul__(self, other) -> Tensor:
        return as_tensor(other) @ self

    # -------------------------------------------------------------- reductions
    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        shape = self.shape

        def backward(g: np.ndarray):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            return (np.broadcast_to(g, shape),)

        return Tensor._make(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum", backward)

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        count = self.size / max(self.data.sum(axis=axis, keepdims=keepdims).size, 1)
        return self.sum(axis=axis, keepdims=keepdims) / count

    # ------------------------------------------------------- elementwise maths
    def exp(self) -> Tensor:
        e = np.exp(self.data)
        return Tensor._make(e, (self,), "exp", lambda g: (g * e,))

    def log(self) -> Tensor:
        a = self.data
        return Tensor._make(np.log(a), (self,), "log", lambda g: (g / a,))

    def abs(self) -> Tensor:
        a = self.data
        return Tensor._make(np.abs(a), (self,), "abs", lambda g: (g * np.sign(a),))

    def tanh(self) -> Tensor:
        t = np.tanh(self.data)
        return Tensor._make(t, (self,), "tanh", lambda g: (g * (1.0 - t * t),))

    def sigmoid(self) -> Tensor:
        a = self.data
        z = np.exp(-np.abs(a))  # never overflows
        s = np.where(a >= 0, 1.0 / (1.0 + z), z / (1.0 + z))
        return Tensor._make(s, (self,), "sigmoid", lambda g: (g * s * (1.0 - s),))

    def relu(self) -> Tensor:
        a = self.data
        return Tensor._make(np.maximum(a, 0.0), (self,), "relu", lambda g: (g * (a > 0),))

    # ------------------------------------------------------------ shape ops
    def reshape(self, *shape: int) -> Tensor:
        original = self.shape
        new = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
        return Tensor._make(
            self.data.reshape(new), (self,), "reshape", lambda g: (g.reshape(original),)
        )

    def transpose(self, *axes: int) -> Tensor:
        perm = axes or tuple(reversed(range(self.ndim)))
        inverse = tuple(np.argsort(perm))
        return Tensor._make(
            self.data.transpose(perm), (self,), "transpose", lambda g: (g.transpose(inverse),)
        )

    @property
    def T(self) -> Tensor:  # noqa: N802 - mirrors NumPy
        return self.transpose()

    def __getitem__(self, index) -> Tensor:
        shape = self.shape

        def backward(g: np.ndarray):
            full = np.zeros(shape)
            np.add.at(full, index, g)
            return (full,)

        return Tensor._make(self.data[index], (self,), "index", backward)
