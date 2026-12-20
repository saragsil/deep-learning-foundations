"""Loss functions derived from maximum likelihood (chapter 3).

Each loss is the mean negative log-likelihood of the targets under the distribution the
network's output parameterises:

* Gaussian with fixed variance  → mean squared error
* Bernoulli                     → binary cross-entropy
* Categorical                   → cross-entropy

The classification losses take raw scores (logits) rather than probabilities, which keeps
them numerically stable, as PyTorch's ``binary_cross_entropy_with_logits`` and
``cross_entropy`` do.
"""

from __future__ import annotations

import numpy as np

from .activations import log_softmax
from .autodiff.tensor import Tensor, as_tensor


def mse(prediction, target) -> Tensor:
    """Mean squared error."""
    diff = as_tensor(prediction) - target
    return (diff * diff).mean()


def binary_cross_entropy_with_logits(logits, target) -> Tensor:
    """Mean of -[y·log σ(z) + (1-y)·log(1-σ(z))], computed from logits z.

    Uses the identity max(z, 0) - z·y + log(1 + e^-|z|), which never overflows.
    """
    z = as_tensor(logits)
    return (z.relu() - z * target + (1.0 + (-z.abs()).exp()).log()).mean()


def cross_entropy(logits, target) -> Tensor:
    """Mean categorical negative log-likelihood from logits of shape (N, C).

    ``target`` is either integer class labels of shape (N,) or a one-hot / probability
    matrix of shape (N, C).
    """
    log_probs = log_softmax(as_tensor(logits), axis=-1)
    target = np.asarray(target)
    if target.ndim == 1:
        picked = log_probs[np.arange(len(target)), target.astype(int)]
        return -picked.mean()
    return -(log_probs * target).sum(axis=-1).mean()
