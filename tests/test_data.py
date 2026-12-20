import numpy as np

from dlf.data import (
    make_moons,
    make_sine,
    minibatches,
    one_hot,
    polynomial_features,
    train_val_split,
)


def test_make_moons_is_balanced_and_reproducible():
    X, y = make_moons(101, rng=3)
    assert X.shape == (101, 2) and y.shape == (101,)
    assert set(np.unique(y)) == {0, 1} and abs(int(y.sum()) - 50) <= 1
    X2, y2 = make_moons(101, rng=3)
    np.testing.assert_array_equal(X, X2)
    np.testing.assert_array_equal(y, y2)


def test_make_sine_is_sorted():
    x, y = make_sine(30, rng=0)
    assert x.shape == y.shape == (30,)
    assert np.all(np.diff(x) >= 0)


def test_polynomial_features():
    features = polynomial_features(np.array([2.0, 3.0]), 2)
    np.testing.assert_array_equal(features, [[1, 2, 4], [1, 3, 9]])


def test_one_hot():
    np.testing.assert_array_equal(one_hot([0, 2, 1]), np.eye(3)[[0, 2, 1]])
    assert one_hot([0, 1], num_classes=4).shape == (2, 4)


def test_train_val_split_partitions_rows():
    X = np.arange(20).reshape(10, 2)
    y = np.arange(10)
    X_tr, X_val, y_tr, y_val = train_val_split(X, y, val_fraction=0.3, rng=0)
    assert len(X_val) == 3 and len(X_tr) == 7
    assert sorted(np.concatenate([y_tr, y_val])) == list(range(10))
    np.testing.assert_array_equal(X_tr[:, 0] // 2, y_tr)


def test_minibatches_cover_every_row_once():
    X = np.arange(10)[:, None]
    y = np.arange(10)
    seen = np.concatenate([yb for _, yb in minibatches(X, y, batch_size=3, rng=0)])
    assert sorted(seen) == list(range(10))
    sizes = [len(yb) for _, yb in minibatches(X, y, batch_size=3, shuffle=False)]
    assert sizes == [3, 3, 3, 1]
