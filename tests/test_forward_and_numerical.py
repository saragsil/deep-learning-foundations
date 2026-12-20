"""Forward mode (dual numbers) and numerical differentiation."""

import numpy as np
import pytest

from dlf.autodiff import Dual, Tensor, derivative, gradcheck, jvp, numerical_grad
from dlf.autodiff import forward as fm


@pytest.mark.parametrize("x", [0.3, 1.0, 2.5])
def test_derivative_product_and_chain_rule(x):
    got = derivative(lambda d: fm.sin(d) * fm.exp(d), x)
    expected = np.cos(x) * np.exp(x) + np.sin(x) * np.exp(x)
    assert got == pytest.approx(expected)


def test_derivative_quotient_and_power():
    x = 1.7
    got = derivative(lambda d: (d**3 + 1.0) / fm.sqrt(d), x)
    expected = (3 * x**2 * np.sqrt(x) - (x**3 + 1) * 0.5 / np.sqrt(x)) / x
    assert got == pytest.approx(expected)


def test_dual_exponent():
    x = 1.3
    assert derivative(lambda d: d**d, x) == pytest.approx(x**x * (np.log(x) + 1.0))


def test_constant_function_has_zero_derivative():
    assert derivative(lambda d: 4.0, 2.0) == 0.0


def test_jvp_agrees_with_reverse_mode(rng):
    W = rng.normal(size=(4, 3))
    x0 = rng.normal(size=3)

    def f_dual(d):
        return fm.tanh(W @ d).sum()

    x = Tensor(x0, requires_grad=True)
    (W @ x).tanh().sum().backward()

    for i in range(3):
        _, directional = jvp(f_dual, x0, np.eye(3)[i])
        assert directional == pytest.approx(x.grad[i])


def test_dual_repr_and_lift():
    d = 2.0 + Dual(1.0, 1.0)
    assert d.value == 3.0 and d.deriv == 1.0
    assert "Dual" in repr(d)


def test_numerical_grad_of_quadratic(rng):
    x = rng.normal(size=(2, 3))
    np.testing.assert_allclose(numerical_grad(lambda a: (a**2).sum(), x), 2 * x, atol=1e-6)


def test_numerical_grad_does_not_modify_input(rng):
    x = rng.normal(size=4)
    before = x.copy()
    numerical_grad(lambda a: a.sum(), x)
    np.testing.assert_array_equal(x, before)


def test_gradcheck_catches_a_wrong_gradient():
    def wrong_square(t: Tensor) -> Tensor:
        a = t.data
        # Deliberately wrong derivative: 3x instead of 2x.
        return Tensor._make(a * a, (t,), "bad", lambda g: (g * 3 * a,)).sum()

    with pytest.raises(AssertionError, match="input 0"):
        gradcheck(wrong_square, [np.array([1.0, 2.0])])


def test_gradcheck_rejects_non_scalar_output():
    with pytest.raises(ValueError):
        gradcheck(lambda t: t * 2.0, [np.array([1.0, 2.0])])
