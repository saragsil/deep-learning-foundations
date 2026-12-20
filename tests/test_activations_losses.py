"""Activations and losses: stability, gradients, and agreement with PyTorch."""

import numpy as np
import pytest

from dlf import activations as A
from dlf import losses as L
from dlf.autodiff import Tensor, gradcheck


def test_softmax_rows_sum_to_one_even_for_huge_logits():
    p = A.softmax(np.array([[1000.0, 1001.0, 999.0], [-1e4, 0.0, 1e4]]))
    assert np.all(np.isfinite(p.data))
    np.testing.assert_allclose(p.data.sum(axis=1), 1.0)


def test_sigmoid_is_stable_at_extremes():
    s = A.sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    np.testing.assert_allclose(s.data, [0.0, 0.5, 1.0])


@pytest.mark.parametrize("fn", [A.sigmoid, A.tanh, A.softmax, A.log_softmax, A.linear])
def test_activation_gradients(fn, rng):
    x = rng.normal(size=(4, 3))
    w = rng.normal(size=(4, 3))  # random weighting so softmax's gradient is not trivially 0
    assert gradcheck(lambda t: (fn(t) * w).sum(), [x])


def test_loss_gradients(rng):
    logits = rng.normal(size=(6, 4))
    labels = rng.integers(0, 4, size=6)
    onehot = np.eye(4)[labels]
    binary = rng.integers(0, 2, size=(6, 1)).astype(float)
    assert gradcheck(lambda z: L.cross_entropy(z, labels), [logits])
    assert gradcheck(lambda z: L.cross_entropy(z, onehot), [logits])
    assert gradcheck(lambda z: L.binary_cross_entropy_with_logits(z, binary), [logits[:, :1]])
    assert gradcheck(lambda p: L.mse(p, onehot), [logits])


def test_label_and_onehot_cross_entropy_agree(rng):
    logits = rng.normal(size=(5, 3))
    labels = rng.integers(0, 3, size=5)
    a = L.cross_entropy(logits, labels).item()
    b = L.cross_entropy(logits, np.eye(3)[labels]).item()
    assert a == pytest.approx(b)


def test_bce_with_logits_is_finite_for_confident_mistakes():
    loss = L.binary_cross_entropy_with_logits(np.array([1000.0, -1000.0]), np.array([0.0, 1.0]))
    assert loss.item() == pytest.approx(1000.0)


def test_losses_match_torch(rng):
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    logits0 = rng.normal(size=(8, 5))
    labels = rng.integers(0, 5, size=8)
    target01 = rng.integers(0, 2, size=(8, 5)).astype(float)
    regression_target = rng.normal(size=(8, 5))

    cases = [
        (L.cross_entropy, lambda z: F.cross_entropy(z, torch.tensor(labels)), labels),
        (
            L.binary_cross_entropy_with_logits,
            lambda z: F.binary_cross_entropy_with_logits(z, torch.tensor(target01)),
            target01,
        ),
        (L.mse, lambda z: F.mse_loss(z, torch.tensor(regression_target)), regression_target),
    ]
    for ours_fn, torch_fn, target in cases:
        z = Tensor(logits0, requires_grad=True)
        ours = ours_fn(z, target)
        ours.backward()
        tz = torch.tensor(logits0, requires_grad=True)
        theirs = torch_fn(tz)
        theirs.backward()
        assert ours.item() == pytest.approx(theirs.item(), rel=1e-10)
        np.testing.assert_allclose(z.grad, tz.grad.numpy(), rtol=1e-9, atol=1e-12)
