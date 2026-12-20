"""Forward-mode automatic differentiation with dual numbers (chapter 9).

A dual number ``a + b·ε`` with ``ε² = 0`` carries a value and its derivative along one input
direction. Evaluating a function on ``Dual(x, v)`` returns ``f(x)`` together with the
Jacobian-vector product ``J_f(x) · v`` in a single forward pass. Values and derivatives may
be floats or NumPy arrays, so elementwise code works unchanged.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

Number = float | np.ndarray


class Dual:
    """A value paired with its directional derivative (tangent)."""

    __slots__ = ("value", "deriv")
    __array_ufunc__ = None

    def __init__(self, value: Number, deriv: Number = 0.0) -> None:
        self.value = value
        self.deriv = deriv

    def __repr__(self) -> str:
        return f"Dual(value={self.value!r}, deriv={self.deriv!r})"

    @staticmethod
    def _lift(other) -> Dual:
        """Treat a plain number or array as a constant: its tangent is zero, same shape."""
        if isinstance(other, Dual):
            return other
        return Dual(other, np.zeros_like(other, dtype=float) if np.ndim(other) else 0.0)

    def __add__(self, other) -> Dual:
        o = Dual._lift(other)
        return Dual(self.value + o.value, self.deriv + o.deriv)

    __radd__ = __add__

    def __neg__(self) -> Dual:
        return Dual(-self.value, -self.deriv)

    def __sub__(self, other) -> Dual:
        o = Dual._lift(other)
        return Dual(self.value - o.value, self.deriv - o.deriv)

    def __rsub__(self, other) -> Dual:
        return Dual._lift(other) - self

    def __mul__(self, other) -> Dual:
        o = Dual._lift(other)
        return Dual(self.value * o.value, self.deriv * o.value + self.value * o.deriv)

    __rmul__ = __mul__

    def __truediv__(self, other) -> Dual:
        o = Dual._lift(other)
        return Dual(
            self.value / o.value,
            (self.deriv * o.value - self.value * o.deriv) / (o.value * o.value),
        )

    def __rtruediv__(self, other) -> Dual:
        return Dual._lift(other) / self

    def __pow__(self, exponent) -> Dual:
        if isinstance(exponent, Dual):  # a**b = exp(b·log a)
            return exp(exponent * log(self))
        return Dual(
            self.value**exponent, exponent * self.value ** (exponent - 1) * self.deriv
        )

    def __rpow__(self, base) -> Dual:
        return exp(self * np.log(base))

    def __matmul__(self, other) -> Dual:
        o = Dual._lift(other)
        return Dual(self.value @ o.value, self.deriv @ o.value + self.value @ o.deriv)

    def __rmatmul__(self, other) -> Dual:
        return Dual._lift(other) @ self

    def sum(self, axis=None) -> Dual:
        return Dual(np.sum(self.value, axis=axis), np.sum(self.deriv, axis=axis))


def _unary(f: Callable[[Number], Number], df: Callable[[Number], Number]):
    def apply(x):
        if isinstance(x, Dual):
            return Dual(f(x.value), df(x.value) * x.deriv)
        return f(x)

    apply.__name__ = f.__name__
    return apply


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


sin = _unary(np.sin, np.cos)
cos = _unary(np.cos, lambda x: -np.sin(x))
exp = _unary(np.exp, np.exp)
log = _unary(np.log, lambda x: 1.0 / x)
sqrt = _unary(np.sqrt, lambda x: 0.5 / np.sqrt(x))
tanh = _unary(np.tanh, lambda x: 1.0 - np.tanh(x) ** 2)
sigmoid = _unary(_sigmoid, lambda x: _sigmoid(x) * (1.0 - _sigmoid(x)))


def jvp(f: Callable[[Dual], Dual], x: Number, v: Number) -> tuple[Number, Number]:
    """Return ``(f(x), J_f(x) · v)`` using one forward pass."""
    out = f(Dual(x, v))
    if not isinstance(out, Dual):  # f does not depend on its input
        return out, np.zeros_like(np.asarray(out, dtype=float))
    return out.value, out.deriv


def derivative(f: Callable[[Dual], Dual], x: float) -> float:
    """df/dx at ``x`` for a scalar function of one variable."""
    return jvp(f, x, 1.0)[1]
