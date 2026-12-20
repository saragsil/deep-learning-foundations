"""Module system, Dense and Sequential."""

import numpy as np
import pytest

from dlf import losses
from dlf.layers import Dense, Module, Parameter, ReLU, Sequential, Sigmoid, Tanh


def mlp(rng) -> Sequential:
    return Sequential(
        Dense(3, 5, rng=rng), Tanh(), Dense(5, 4, rng=rng), ReLU(), Dense(4, 2, rng=rng)
    )


def test_dense_shapes(rng):
    layer = Dense(3, 7, rng=rng)
    assert layer(rng.normal(size=(10, 3))).shape == (10, 7)
    assert layer.weight.shape == (3, 7) and layer.bias.shape == (7,)


def test_dense_without_bias(rng):
    layer = Dense(3, 2, bias=False, rng=rng)
    assert [name for name, _ in layer.named_parameters()] == ["weight"]


def test_unknown_initializer_is_rejected():
    with pytest.raises(ValueError, match="unknown init"):
        Dense(2, 2, init="nope")


def test_parameter_discovery_and_names(rng):
    model = mlp(rng)
    names = [name for name, _ in model.named_parameters()]
    assert names == [
        "layers.0.weight", "layers.0.bias",
        "layers.2.weight", "layers.2.bias",
        "layers.4.weight", "layers.4.bias",
    ]  # fmt: skip
    assert sum(p.size for p in model.parameters()) == 3 * 5 + 5 + 5 * 4 + 4 + 4 * 2 + 2


def test_shared_parameter_listed_once(rng):
    class Tied(Module):
        def __init__(self):
            self.a = Dense(2, 2, rng=rng)
            self.b = self.a

        def forward(self, x):
            return self.b(self.a(x))

    assert len(list(Tied().parameters())) == 2


def test_parameter_copies_its_data():
    source = np.zeros(3)
    p = Parameter(source)
    p.data += 1.0
    np.testing.assert_array_equal(source, 0.0)


def test_train_eval_propagates(rng):
    model = mlp(rng)
    model.eval()
    assert all(not layer.training for layer in model.layers)
    model.train()
    assert all(layer.training for layer in model.layers)


def test_zero_grad(rng):
    model = mlp(rng)
    losses.mse(model(rng.normal(size=(4, 3))), np.zeros((4, 2))).backward()
    assert all(p.grad is not None for p in model.parameters())
    model.zero_grad()
    assert all(p.grad is None for p in model.parameters())


def test_mlp_matches_torch(rng):
    torch = pytest.importorskip("torch")
    model = Sequential(Dense(3, 5, rng=rng), Sigmoid(), Dense(5, 2, rng=rng))
    x = rng.normal(size=(6, 3))
    y = rng.integers(0, 2, size=6)

    loss = losses.cross_entropy(model(x), y)
    loss.backward()

    ref = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Sigmoid(), torch.nn.Linear(5, 2))
    ref = ref.double()
    with torch.no_grad():
        for ours, theirs in [(model[0], ref[0]), (model[2], ref[2])]:
            theirs.weight.copy_(torch.tensor(ours.weight.data.T))  # torch stores (out, in)
            theirs.bias.copy_(torch.tensor(ours.bias.data))
    ref_loss = torch.nn.functional.cross_entropy(ref(torch.tensor(x)), torch.tensor(y))
    ref_loss.backward()

    assert loss.item() == pytest.approx(ref_loss.item(), rel=1e-10)
    for ours, theirs in [(model[0], ref[0]), (model[2], ref[2])]:
        np.testing.assert_allclose(ours.weight.grad, theirs.weight.grad.numpy().T, rtol=1e-9)
        np.testing.assert_allclose(ours.bias.grad, theirs.bias.grad.numpy(), rtol=1e-9)
