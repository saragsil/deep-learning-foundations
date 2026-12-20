"""Reverse-mode engine: every op is checked against central differences."""

import numpy as np
import pytest

from dlf.autodiff import Tensor, gradcheck, no_grad


def away_from_zero(rng, shape, low=0.2):
    """Random values with |x| >= low, so kinks (relu, abs) are not straddled."""
    x = rng.uniform(low, 2.0, size=shape)
    return x * rng.choice([-1.0, 1.0], size=shape)


UNARY = {
    "exp": lambda x: x.exp(),
    "log": lambda x: (x.abs() + 0.5).log(),
    "tanh": lambda x: x.tanh(),
    "sigmoid": lambda x: x.sigmoid(),
    "relu": lambda x: x.relu(),
    "abs": lambda x: x.abs(),
    "neg": lambda x: -x,
    "square": lambda x: x**2,
    "cube": lambda x: x**3,
    "sqrt": lambda x: (x.abs() + 0.5) ** 0.5,
    "reshape": lambda x: x.reshape(4, 3) * np.arange(12.0).reshape(4, 3),
    "transpose": lambda x: x.T @ np.ones((3, 2)),
    "sum_axis0": lambda x: x.sum(axis=0) ** 2,
    "sum_keepdims": lambda x: x * x.sum(axis=1, keepdims=True),
    "mean_axis1": lambda x: x.mean(axis=1) ** 2,
    "index_row": lambda x: x[1] * 3.0,
    "fancy_index": lambda x: x[np.array([0, 2, 0]), np.array([1, 3, 1])] ** 2,
    "rsub_rdiv": lambda x: 1.0 - 2.0 / (x.abs() + 1.0),
}


@pytest.mark.parametrize("name", UNARY)
def test_unary_ops(name, rng):
    op = UNARY[name]
    x = away_from_zero(rng, (3, 4))
    assert gradcheck(lambda t: op(t).sum(), [x])


@pytest.mark.parametrize(
    "shape_a, shape_b",
    [((3, 4), (3, 4)), ((3, 4), (4,)), ((3, 1), (1, 4)), ((3, 4), ()), ((2, 3, 4), (3, 1))],
)
@pytest.mark.parametrize("op", ["add", "sub", "mul", "div"])
def test_broadcasting_binary_ops(shape_a, shape_b, op, rng):
    a = away_from_zero(rng, shape_a)
    b = away_from_zero(rng, shape_b)
    fn = {
        "add": lambda x, y: x + y,
        "sub": lambda x, y: x - y,
        "mul": lambda x, y: x * y,
        "div": lambda x, y: x / y,
    }[op]
    assert gradcheck(lambda x, y: (fn(x, y) ** 2).sum(), [a, b])


@pytest.mark.parametrize(
    "shape_a, shape_b",
    [((3, 4), (4, 2)), ((4,), (4, 2)), ((3, 4), (4,)), ((4,), (4,)), ((5, 3, 4), (4, 2))],
)
def test_matmul(shape_a, shape_b, rng):
    a = rng.normal(size=shape_a)
    b = rng.normal(size=shape_b)
    assert gradcheck(lambda x, y: ((x @ y) ** 2).sum(), [a, b])


def test_reused_node_accumulates_gradient():
    x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = (x * x + x).sum()  # dy/dx = 2x + 1
    y.backward()
    np.testing.assert_allclose(x.grad, [3.0, 5.0, 7.0])


def test_repeated_backward_accumulates_into_leaves():
    x = Tensor([2.0], requires_grad=True)
    (x * 3.0).sum().backward()
    (x * 3.0).sum().backward()
    np.testing.assert_allclose(x.grad, [6.0])


def test_constants_get_no_gradient():
    x = Tensor([1.0, 2.0], requires_grad=True)
    c = Tensor([5.0, 5.0])
    (x * c).sum().backward()
    assert c.grad is None
    np.testing.assert_allclose(x.grad, [5.0, 5.0])


def test_no_grad_disables_recording():
    x = Tensor([1.0], requires_grad=True)
    with no_grad():
        y = x * 2.0
    assert not y.requires_grad and y.is_leaf


def test_backward_needs_scalar_or_explicit_grad():
    x = Tensor([1.0, 2.0], requires_grad=True)
    with pytest.raises(RuntimeError):
        (x * 2.0).backward()
    (x * 2.0).backward(np.array([1.0, 10.0]))
    np.testing.assert_allclose(x.grad, [2.0, 20.0])


def test_backward_on_constant_raises():
    with pytest.raises(RuntimeError):
        Tensor(1.0).backward()


def test_deep_graph_does_not_hit_recursion_limit():
    x = Tensor(1.0, requires_grad=True)
    y = x
    for _ in range(5000):
        y = y * 1.0001
    y.backward()
    np.testing.assert_allclose(x.grad, 1.0001**5000)


def test_ndarray_on_the_left_returns_tensor():
    x = Tensor([1.0, 2.0], requires_grad=True)
    y = np.array([3.0, 4.0]) * x
    assert isinstance(y, Tensor)
    y.sum().backward()
    np.testing.assert_allclose(x.grad, [3.0, 4.0])


def test_tensor_exponent_is_rejected():
    with pytest.raises(TypeError):
        Tensor(2.0) ** Tensor(3.0)


def test_composite_function_matches_torch(rng):
    torch = pytest.importorskip("torch")
    x0, w0, b0 = rng.normal(size=(5, 3)), rng.normal(size=(3, 4)), rng.normal(size=(4,))

    x, w, b = (Tensor(a, requires_grad=True) for a in (x0, w0, b0))
    h = (x @ w + b).tanh()
    out = (h.sigmoid() * h.exp() / (h.abs() + 1.0)).mean(axis=0).sum()
    out.backward()

    tx, tw, tb = (torch.tensor(a, requires_grad=True) for a in (x0, w0, b0))
    th = torch.tanh(tx @ tw + tb)
    tout = (torch.sigmoid(th) * torch.exp(th) / (th.abs() + 1.0)).mean(dim=0).sum()
    tout.backward()

    np.testing.assert_allclose(out.item(), tout.item(), rtol=1e-12)
    for ours, theirs in [(x, tx), (w, tw), (b, tb)]:
        np.testing.assert_allclose(ours.grad, theirs.grad.numpy(), rtol=1e-10, atol=1e-12)
