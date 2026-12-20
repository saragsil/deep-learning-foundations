"""Chapter 8 optimizers: trajectories against PyTorch, plus behaviour PyTorch cannot check."""

import numpy as np
import pytest

from dlf import optim
from dlf.autodiff import Tensor

# (class name shared by dlf.optim and torch.optim, keyword arguments)
CASES = [
    ("SGD", {"lr": 0.05, "momentum": 0.9, "nesterov": True, "weight_decay": 0.01}),
    ("Adagrad", {}),
    (
        "Adagrad",
        {"lr": 0.1, "lr_decay": 0.01, "weight_decay": 0.05, "initial_accumulator_value": 0.1},
    ),
    ("RMSprop", {}),
    ("RMSprop", {"lr": 0.005, "alpha": 0.9, "momentum": 0.8}),
    ("RMSprop", {"centered": True, "weight_decay": 0.01}),
    ("RMSprop", {"lr": 0.003, "centered": True, "momentum": 0.5}),
    ("Adadelta", {}),
    ("Adadelta", {"lr": 0.5, "rho": 0.95, "weight_decay": 0.1}),
    ("Adam", {}),
    ("Adam", {"lr": 0.01, "betas": (0.8, 0.99), "weight_decay": 0.02}),
    ("Rprop", {}),
    ("Rprop", {"lr": 0.05, "etas": (0.3, 1.5), "step_sizes": (1e-3, 0.2)}),
]


def case_id(case):
    name, kwargs = case
    return name + ("-" + "-".join(f"{k}={v}" for k, v in kwargs.items()) if kwargs else "")


@pytest.mark.parametrize("case", CASES, ids=[case_id(c) for c in CASES])
def test_trajectory_matches_torch(case, rng):
    torch = pytest.importorskip("torch")
    name, kwargs = case
    X, T = rng.normal(size=(6, 3)), rng.normal(size=(6, 4)) * 0.5
    W0, b0 = rng.normal(size=(3, 4)), rng.normal(size=4)

    W, b = Tensor(W0.copy(), requires_grad=True), Tensor(b0.copy(), requires_grad=True)
    ours = getattr(optim, name)([W, b], **kwargs)
    tW, tb = (torch.tensor(a.copy(), requires_grad=True) for a in (W0, b0))
    theirs = getattr(torch.optim, name)([tW, tb], **kwargs)
    tX, tT = torch.tensor(X), torch.tensor(T)

    for _ in range(30):
        ours.zero_grad()
        (((X @ W + b).tanh() - T) ** 2).sum().backward()
        ours.step()
        theirs.zero_grad()
        ((torch.tanh(tX @ tW + tb) - tT) ** 2).sum().backward()
        theirs.step()

    np.testing.assert_allclose(W.data, tW.detach().numpy(), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(b.data, tb.detach().numpy(), rtol=1e-9, atol=1e-12)


CONVERGENCE = [
    (optim.SGD, {"lr": 0.05, "momentum": 0.9}),
    (optim.Adagrad, {"lr": 1.0}),
    (optim.RMSprop, {"lr": 0.01}),
    (optim.Adadelta, {"lr": 1.0, "rho": 0.9, "eps": 1e-4}),
    (optim.Adam, {"lr": 0.05}),
    (optim.Rprop, {"lr": 0.1}),
]


@pytest.mark.parametrize("cls, kwargs", CONVERGENCE, ids=[c.__name__ for c, _ in CONVERGENCE])
def test_each_optimizer_solves_a_convex_quadratic(cls, kwargs):
    target = np.array([1.0, -2.0, 0.5])
    scales = np.array([1.0, 4.0, 0.25])  # mildly ill-conditioned
    x = Tensor(np.zeros(3), requires_grad=True)
    opt = cls([x], **kwargs)
    for _ in range(3000):
        opt.zero_grad()
        (scales * (x - target) ** 2).sum().backward()
        opt.step()
    np.testing.assert_allclose(x.data, target, atol=1e-2)


def test_state_is_kept_per_parameter():
    a = Tensor(np.ones((2, 2)), requires_grad=True)
    b = Tensor(np.ones(3), requires_grad=True)
    opt = optim.Adam([a, b], lr=0.1)
    (a.sum() * 2.0).backward()  # b gets no gradient
    opt.step()
    assert opt.state[0]["step"] == 1 and opt.state[0]["m"].shape == (2, 2)
    assert opt.state[1] == {}
    np.testing.assert_array_equal(b.data, 1.0)


def test_adam_first_step_has_size_lr_in_every_coordinate():
    x = Tensor(np.array([1.0, -50.0, 1e-3]), requires_grad=True)
    opt = optim.Adam([x], lr=0.1)
    (x**2).sum().backward()
    opt.step()
    # Bias correction makes the first step lr * g / |g| regardless of the gradient's scale
    # (up to eps, which shortens the step on the 2e-3 gradient by about 5e-7).
    np.testing.assert_allclose(x.data, [0.9, -49.9, 1e-3 - 0.1], atol=1e-6)


def test_adagrad_effective_step_shrinks_with_constant_gradient():
    x = Tensor(np.zeros(1), requires_grad=True)
    opt = optim.Adagrad([x], lr=1.0)
    positions = []
    for _ in range(4):
        opt.zero_grad()
        (x * 3.0).sum().backward()  # constant gradient 3
        opt.step()
        positions.append(x.data[0])
    steps = -np.diff([0.0, *positions])
    np.testing.assert_allclose(steps, 1.0 / np.sqrt([1, 2, 3, 4]))


def test_rprop_ignores_gradient_magnitude():
    x = Tensor(np.array([1.0, 1.0]), requires_grad=True)
    opt = optim.Rprop([x], lr=0.1)
    (x * np.array([1e-6, 1e6])).sum().backward()
    opt.step()
    np.testing.assert_allclose(x.data, [0.9, 0.9])


def test_step_with_closure_returns_the_loss():
    x = Tensor(np.array([3.0]), requires_grad=True)
    opt = optim.SGD([x], lr=0.1)

    def closure():
        opt.zero_grad()
        loss = (x**2).sum()
        loss.backward()
        return loss

    loss = opt.step(closure)
    assert loss.item() == pytest.approx(9.0)
    np.testing.assert_allclose(x.data, [2.4])


@pytest.mark.parametrize(
    "cls, kwargs",
    [
        (optim.SGD, {"momentum": 1.0}),
        (optim.SGD, {"weight_decay": -1.0}),
        (optim.RMSprop, {"alpha": 1.0}),
        (optim.RMSprop, {"momentum": -0.1}),
        (optim.Adadelta, {"rho": 1.5}),
        (optim.Adam, {"betas": (0.9, 1.0)}),
        (optim.Adagrad, {"lr_decay": -0.1}),
        (optim.Rprop, {"etas": (1.2, 0.5)}),
    ],
)
def test_invalid_hyperparameters_are_rejected(cls, kwargs):
    with pytest.raises(ValueError):
        cls([Tensor([1.0], requires_grad=True)], **kwargs)
