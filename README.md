# deep-learning-foundations

[![CI](https://github.com/saragsil/deep-learning-foundations/actions/workflows/ci.yml/badge.svg)](https://github.com/saragsil/deep-learning-foundations/actions/workflows/ci.yml)

Deep learning techniques implemented **from scratch in NumPy**, one chapter at a time, with every
gradient checked against finite differences and PyTorch.

The project follows the topics of *Deep Learning with Python: A Hands-on Introduction* by
Nikhil Ketkar (Apress, 2017). The book's own examples target Python 2, Theano, Keras 1.x,
Autograd and Downhill, which no longer run on a current stack. This repository re-implements the
**techniques** with today's tools instead of porting the listings.

> **Not affiliated with the author or publisher.** All code and text here are original. Nothing
> in this repository reproduces the book's listings or prose. To study the material in depth,
> get the book.

## What's inside

```
src/dlf/
├── autodiff/       reverse-mode Tensor, forward-mode dual numbers, numerical gradients
├── layers/         Module / Parameter base, Dense, Sequential
├── activations.py  linear, sigmoid, tanh, ReLU, softmax, log-softmax
├── losses.py       binary cross-entropy, cross-entropy, mean squared error
├── init.py         Xavier/Glorot and He initialization
├── optim/          SGD (momentum, Nesterov), Adagrad, RMSprop, Adadelta, Adam, Rprop,
│                   Equilibrated SGD, and learning-rate schedules
└── data.py         toy datasets and mini-batching
notebooks/          one notebook per chapter: idea → from scratch → check against PyTorch
tests/              gradient checks against finite differences and torch.autograd
```

## Chapter map

| Ch. | Topic | Where it lives | Status |
|---:|---|---|---|
| 2 | ML fundamentals: generalization, capacity, regularization | `notebooks/02_ml_fundamentals.ipynb` | ✅ v0.1 |
| 3 | Feed-forward networks, activations, losses from maximum likelihood | `dlf.layers`, `dlf.losses`, `notebooks/03_feed_forward_networks.ipynb` | ✅ v0.1 |
| 4 | Computational graphs (the book uses Theano) | `dlf.autodiff.Tensor` + JAX/PyTorch comparison notebook | 🟡 engine done, notebook planned |
| 5 | Convolutional networks: convolution, pooling, variants | `dlf.layers.Conv2D`, `MaxPool2D` | ⬜ v0.3 |
| 6 | Recurrent networks: BPTT, bidirectional, clipping, LSTM | `dlf.layers.RNN`, `LSTM` | ⬜ v0.4 |
| 7 | High-level APIs (the book uses Keras 1.x) | Keras 3 port of the examples | ⬜ v0.5 |
| 8 | SGD and its variants, training tricks | `dlf.optim`, `notebooks/08_optimizers.ipynb` | 🟡 optimizers and schedules done, training tricks next |
| 9 | Automatic differentiation: numerical, symbolic, forward, reverse | `dlf.autodiff` | 🟡 engine done, notebook planned |
| 10 | GPU computation | CPU vs. GPU benchmarks (CuPy / PyTorch CUDA) | ⬜ v0.5 |

## Getting started

Requires Python 3.10 or newer.

```bash
git clone https://github.com/saragsil/deep-learning-foundations.git
cd deep-learning-foundations
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

To use only the library, `pip install -e .` installs nothing but NumPy. PyTorch is needed only by
the tests that compare against it, which are skipped when it is not installed.

```python
import numpy as np
from dlf.autodiff import Tensor

x = Tensor(np.array([1.0, 2.0, 3.0]), requires_grad=True)
y = (x ** 2).sum()
y.backward()
print(x.grad)  # [2. 4. 6.]
```

## How each chapter is built

1. **Implement** the technique in `src/dlf/` using only NumPy.
2. **Test** it in `tests/`: gradients against central finite differences, values and gradients
   against PyTorch.
3. **Explain** it in a notebook: the idea, the from-scratch version in use, and a side-by-side
   check against the reference framework.

## Roadmap

- **v0.1** — Chapters 2–3, autodiff engine, SGD
- **v0.2** — Chapter 8: every optimizer from scratch and learning-rate schedules (done); training
  tricks: batch normalization, early stopping, gradient noise, a Hogwild simulation (next)
- **v0.3** — Chapter 5: convolution (im2col), pooling, LeNet-style MNIST model
- **v0.4** — Chapter 6: RNN, bidirectional RNN, gradient clipping, LSTM, character-level model
- **v0.5** — Chapters 4, 7, 9, 10 notebooks: JAX/PyTorch graphs, Keras 3 port, autodiff modes, GPU

## License

[MIT](LICENSE)
