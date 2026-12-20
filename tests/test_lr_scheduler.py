"""Learning-rate schedules against torch.optim.lr_scheduler."""

import numpy as np
import pytest

from dlf.autodiff import Tensor
from dlf.optim import SGD, lr_scheduler

EPOCHS = 25


def our_rates(make_scheduler, lr=0.1):
    opt = SGD([Tensor([0.0], requires_grad=True)], lr=lr)
    sched = make_scheduler(opt)
    return [opt.lr] + [sched.step() for _ in range(EPOCHS)]


def torch_rates(torch, make_scheduler, lr=0.1):
    p = torch.zeros(1, requires_grad=True)
    opt = torch.optim.SGD([p], lr=lr)
    sched = make_scheduler(opt)
    rates = [opt.param_groups[0]["lr"]]
    for _ in range(EPOCHS):
        opt.step()
        sched.step()
        rates.append(opt.param_groups[0]["lr"])
    return rates


@pytest.mark.parametrize(
    "ours, theirs",
    [
        (
            lambda o: lr_scheduler.StepLR(o, step_size=3, gamma=0.5),
            lambda t, o: t.optim.lr_scheduler.StepLR(o, step_size=3, gamma=0.5),
        ),
        (
            lambda o: lr_scheduler.ExponentialLR(o, gamma=0.9),
            lambda t, o: t.optim.lr_scheduler.ExponentialLR(o, gamma=0.9),
        ),
        (
            lambda o: lr_scheduler.CosineAnnealingLR(o, T_max=10, eta_min=0.001),
            lambda t, o: t.optim.lr_scheduler.CosineAnnealingLR(o, T_max=10, eta_min=0.001),
        ),
        (
            lambda o: lr_scheduler.InverseTimeLR(o, decay=0.1),
            lambda t, o: t.optim.lr_scheduler.LambdaLR(o, lambda e: 1.0 / (1.0 + 0.1 * e)),
        ),
        (
            lambda o: lr_scheduler.LambdaLR(o, lambda e: 0.95**e * (1 + e % 2)),
            lambda t, o: t.optim.lr_scheduler.LambdaLR(o, lambda e: 0.95**e * (1 + e % 2)),
        ),
    ],
    ids=["step", "exponential", "cosine", "inverse_time", "lambda"],
)
def test_schedule_matches_torch(ours, theirs):
    torch = pytest.importorskip("torch")
    expected = torch_rates(torch, lambda o: theirs(torch, o))
    np.testing.assert_allclose(our_rates(ours), expected, rtol=1e-9, atol=1e-15)


def test_scheduler_changes_the_step_the_optimizer_takes():
    x = Tensor([0.0], requires_grad=True)
    opt = SGD([x], lr=1.0)
    sched = lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    for _ in range(3):
        opt.zero_grad()
        (x * 1.0).sum().backward()  # gradient 1
        opt.step()
        sched.step()
    np.testing.assert_allclose(x.data, [-(1.0 + 0.5 + 0.25)])
    assert sched.lr == 0.125 and sched.epoch == 3


@pytest.mark.parametrize(
    "make",
    [
        lambda o: lr_scheduler.StepLR(o, step_size=0),
        lambda o: lr_scheduler.CosineAnnealingLR(o, T_max=0),
        lambda o: lr_scheduler.InverseTimeLR(o, decay=-1.0),
    ],
)
def test_invalid_arguments(make):
    with pytest.raises(ValueError):
        make(SGD([Tensor([0.0], requires_grad=True)], lr=0.1))
