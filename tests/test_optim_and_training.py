"""SGD against PyTorch, plus an end-to-end training run."""

import numpy as np
import pytest

from dlf import losses
from dlf.autodiff import Tensor, no_grad
from dlf.data import make_moons, minibatches
from dlf.layers import Dense, ReLU, Sequential
from dlf.optim import SGD


def test_sgd_minimises_a_quadratic():
    x = Tensor([5.0, -3.0], requires_grad=True)
    opt = SGD([x], lr=0.1)
    for _ in range(200):
        opt.zero_grad()
        ((x - 1.0) ** 2).sum().backward()
        opt.step()
    np.testing.assert_allclose(x.data, [1.0, 1.0], atol=1e-6)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"momentum": 0.9},
        {"momentum": 0.9, "nesterov": True},
        {"momentum": 0.5, "weight_decay": 0.01},
    ],
)
def test_sgd_trajectory_matches_torch(kwargs, rng):
    torch = pytest.importorskip("torch")
    A = rng.normal(size=(4, 4))
    start = rng.normal(size=4)

    x = Tensor(start.copy(), requires_grad=True)
    opt = SGD([x], lr=0.05, **kwargs)
    tx = torch.tensor(start.copy(), requires_grad=True)
    topt = torch.optim.SGD([tx], lr=0.05, **kwargs)
    tA = torch.tensor(A)

    for _ in range(15):
        opt.zero_grad()
        ((A @ x).tanh() ** 2).sum().backward()
        opt.step()
        topt.zero_grad()
        (torch.tanh(tA @ tx) ** 2).sum().backward()
        topt.step()
    np.testing.assert_allclose(x.data, tx.detach().numpy(), rtol=1e-10)


def test_sgd_argument_validation():
    p = Tensor([1.0], requires_grad=True)
    with pytest.raises(ValueError):
        SGD([p], lr=0.1, nesterov=True)
    with pytest.raises(ValueError):
        SGD([], lr=0.1)
    with pytest.raises(ValueError):
        SGD([p], lr=0.0)


def test_step_skips_parameters_without_gradient():
    a = Tensor([1.0], requires_grad=True)
    b = Tensor([1.0], requires_grad=True)
    opt = SGD([a, b], lr=0.5)
    (a * 2.0).sum().backward()
    opt.step()
    np.testing.assert_allclose(a.data, [0.0])
    np.testing.assert_allclose(b.data, [1.0])


def test_mlp_learns_two_moons():
    rng = np.random.default_rng(1)
    X, y = make_moons(600, noise=0.1, rng=rng)
    model = Sequential(
        Dense(2, 16, rng=rng), ReLU(), Dense(16, 16, rng=rng), ReLU(), Dense(16, 2, rng=rng)
    )
    opt = SGD(model.parameters(), lr=0.1, momentum=0.9)

    for _ in range(40):
        for xb, yb in minibatches(X, y, batch_size=64, rng=rng):
            opt.zero_grad()
            losses.cross_entropy(model(xb), yb).backward()
            opt.step()

    with no_grad():
        accuracy = (model(X).data.argmax(axis=1) == y).mean()
    assert accuracy > 0.97
