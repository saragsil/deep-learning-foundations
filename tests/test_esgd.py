"""Equilibrated SGD, checked against closed forms on quadratics."""

import numpy as np
import pytest

from dlf.autodiff import Tensor
from dlf.optim import ESGD, SGD


def quadratic_closure(x: Tensor, H: np.ndarray, opt):
    """Closure for f(x) = ½ xᵀHx, whose Hessian is H everywhere."""

    def closure():
        opt.zero_grad()
        loss = 0.5 * (x @ (H @ x))
        loss.backward()
        return loss

    return closure


def random_symmetric(rng, n=4):
    A = rng.normal(size=(n, n))
    return A + A.T


def test_step_requires_a_closure():
    x = Tensor([1.0], requires_grad=True)
    with pytest.raises(ValueError, match="closure"):
        ESGD([x]).step()


def test_preconditioner_estimates_hessian_row_norms(rng):
    H = random_symmetric(rng)
    x = Tensor(rng.normal(size=4), requires_grad=True)
    opt = ESGD([x], lr=1e-6, hessian_every=1, rng=1)
    closure = quadratic_closure(x, H, opt)
    for _ in range(2000):
        opt.step(closure)
    np.testing.assert_allclose(opt.preconditioner()[0], np.linalg.norm(H, axis=1), rtol=0.08)


def test_exponential_average_variant_also_estimates_row_norms(rng):
    H = random_symmetric(rng)
    x = Tensor(rng.normal(size=4), requires_grad=True)
    opt = ESGD([x], lr=1e-6, hessian_every=1, decay=0.995, rng=2)
    closure = quadratic_closure(x, H, opt)
    for _ in range(1500):
        opt.step(closure)
    np.testing.assert_allclose(opt.preconditioner()[0], np.linalg.norm(H, axis=1), rtol=0.2)


def test_curvature_is_refreshed_every_n_steps(rng):
    H = np.diag([1.0, 2.0])
    x = Tensor(np.ones(2), requires_grad=True)
    opt = ESGD([x], lr=0.01, hessian_every=5, rng=0)
    closure = quadratic_closure(x, H, opt)
    for _ in range(12):
        opt.step(closure)
    assert opt.estimates == 3  # steps 0, 5 and 10


def test_step_leaves_gradient_at_starting_point_and_restores_probe(rng):
    H = random_symmetric(rng, 3)
    start = rng.normal(size=3)
    x = Tensor(start.copy(), requires_grad=True)
    opt = ESGD([x], lr=0.1, hessian_every=1, rng=0)
    opt.step(quadratic_closure(x, H, opt))
    np.testing.assert_allclose(x.grad, H @ start, rtol=1e-12)
    expected = start - 0.1 * (H @ start) / (opt.preconditioner()[0] + opt.damping)
    np.testing.assert_allclose(x.data, expected, rtol=1e-12)


def test_equilibration_beats_sgd_on_an_ill_conditioned_problem():
    H = np.diag([1.0, 100.0])
    start = np.array([1.0, 1.0])

    x_esgd = Tensor(start.copy(), requires_grad=True)
    esgd = ESGD([x_esgd], lr=0.5, hessian_every=1, rng=0)
    x_sgd = Tensor(start.copy(), requires_grad=True)
    sgd = SGD([x_sgd], lr=0.019)  # just under the stability limit 2 / 100

    for _ in range(100):
        esgd.step(quadratic_closure(x_esgd, H, esgd))
        sgd.step(quadratic_closure(x_sgd, H, sgd))

    assert np.abs(x_esgd.data).max() < 1e-6
    assert np.abs(x_sgd.data[0]) > 0.1  # the flat direction has barely moved


@pytest.mark.parametrize("kwargs", [{"hessian_every": 0}, {"decay": 1.0}, {"decay": 0.0}])
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        ESGD([Tensor([1.0], requires_grad=True)], **kwargs)
