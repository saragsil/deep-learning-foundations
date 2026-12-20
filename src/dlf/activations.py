"""Activation functions (chapter 3): linear, sigmoid, tanh, ReLU, softmax."""

from __future__ import annotations

from .autodiff.tensor import Tensor, as_tensor


def linear(x) -> Tensor:
    """Identity: a linear unit passes its pre-activation through unchanged."""
    return as_tensor(x)


def sigmoid(x) -> Tensor:
    """1 / (1 + e^-x); squashes to (0, 1). Natural output unit for a Bernoulli target."""
    return as_tensor(x).sigmoid()


def tanh(x) -> Tensor:
    """Hyperbolic tangent; zero-centred, range (-1, 1)."""
    return as_tensor(x).tanh()


def relu(x) -> Tensor:
    """max(0, x); does not saturate for positive inputs."""
    return as_tensor(x).relu()


def log_softmax(x, axis: int = -1) -> Tensor:
    """log(softmax(x)) computed stably by shifting with the row maximum.

    The shift is a constant, so it changes neither the result nor the gradient.
    """
    x = as_tensor(x)
    shifted = x - x.data.max(axis=axis, keepdims=True)
    return shifted - shifted.exp().sum(axis=axis, keepdims=True).log()


def softmax(x, axis: int = -1) -> Tensor:
    """Normalised exponentials; the output unit for a categorical (multinoulli) target."""
    return log_softmax(x, axis).exp()
