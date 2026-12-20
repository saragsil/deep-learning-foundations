"""Weight initialisation schemes (chapter 8, "Initializing Parameters").

All functions return arrays of shape ``(fan_in, fan_out)``, matching ``Dense``'s
``y = x @ W + b`` convention.
"""

from __future__ import annotations

import numpy as np

RNG = np.random.Generator | int | None


def _rng(rng: RNG) -> np.random.Generator:
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


def xavier_uniform(fan_in: int, fan_out: int, rng: RNG = None) -> np.ndarray:
    """Glorot & Bengio (2010): keeps activation variance roughly constant for tanh/sigmoid."""
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return _rng(rng).uniform(-limit, limit, size=(fan_in, fan_out))


def xavier_normal(fan_in: int, fan_out: int, rng: RNG = None) -> np.ndarray:
    std = np.sqrt(2.0 / (fan_in + fan_out))
    return _rng(rng).normal(0.0, std, size=(fan_in, fan_out))


def he_normal(fan_in: int, fan_out: int, rng: RNG = None) -> np.ndarray:
    """He et al. (2015): accounts for ReLU zeroing half its inputs."""
    std = np.sqrt(2.0 / fan_in)
    return _rng(rng).normal(0.0, std, size=(fan_in, fan_out))


def he_uniform(fan_in: int, fan_out: int, rng: RNG = None) -> np.ndarray:
    limit = np.sqrt(6.0 / fan_in)
    return _rng(rng).uniform(-limit, limit, size=(fan_in, fan_out))


INITIALIZERS = {
    "xavier_uniform": xavier_uniform,
    "xavier_normal": xavier_normal,
    "he_normal": he_normal,
    "he_uniform": he_uniform,
}
