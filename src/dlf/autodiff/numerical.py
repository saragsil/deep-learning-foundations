"""Numerical differentiation and gradient checking (chapter 9).

Central differences approximate a derivative with O(eps²) error, which makes them the
standard yardstick for testing hand-written or automatic gradients.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from .tensor import Tensor


def numerical_grad(
    f: Callable[[np.ndarray], float], x: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    """Gradient of a scalar function ``f`` at ``x`` by central differences."""
    x = np.array(x, dtype=np.float64)  # private copy we can perturb
    grad = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        original = x[idx]
        x[idx] = original + eps
        f_plus = float(f(x))
        x[idx] = original - eps
        f_minus = float(f(x))
        x[idx] = original
        grad[idx] = (f_plus - f_minus) / (2.0 * eps)
    return grad


def gradcheck(
    f: Callable[..., Tensor],
    inputs: Sequence[np.ndarray],
    eps: float = 1e-6,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> bool:
    """Check reverse-mode gradients of ``f(*tensors)`` against central differences.

    ``f`` must return a scalar :class:`Tensor`. Raises ``AssertionError`` naming the first
    input whose gradient disagrees; returns ``True`` otherwise.
    """
    arrays = [np.asarray(a, dtype=np.float64) for a in inputs]
    tensors = [Tensor(a.copy(), requires_grad=True) for a in arrays]
    out = f(*tensors)
    if out.size != 1:
        raise ValueError("gradcheck needs f to return a scalar")
    out.backward()

    for i, tensor in enumerate(tensors):

        def f_i(xi: np.ndarray, i: int = i) -> float:
            args = [Tensor(xi) if j == i else Tensor(a) for j, a in enumerate(arrays)]
            return f(*args).item()

        expected = numerical_grad(f_i, arrays[i], eps)
        actual = tensor.grad if tensor.grad is not None else np.zeros_like(arrays[i])
        if not np.allclose(actual, expected, atol=atol, rtol=rtol):
            worst = np.max(np.abs(actual - expected))
            raise AssertionError(f"gradient of input {i} is off by up to {worst:.3e}")
    return True
