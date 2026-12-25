"""
title: Blind to order
prompt: Attention alone gives the same answers when the tokens are shuffled, only
    shuffled too. Finish `with_positions` so that order starts to matter, by adding to
    each token the row of `table` for the place where it stands.
hint: The first token gets `table[0]`, the second `table[1]`, and so on.
    `table[:len(x)]`
    has one row for each place.
"""

# --- starter ---
import numpy as np


def attention(x):
    scores = x @ x.T / np.sqrt(x.shape[1])
    weights = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)
    return weights @ x


def with_positions(x, table):
    """x (time, width), table (longest time, width)."""
    return x  # your code here


rng = np.random.default_rng(17)
x, table = rng.standard_normal((4, 3)), rng.standard_normal((8, 3))
order = [2, 0, 3, 1]
for name, f in [
    ("without", attention),
    ("with", lambda t: attention(with_positions(t, table))),
]:
    print(f"{name:8} gap {np.abs(f(x[order]) - f(x)[order]).max():.3f}")


# --- solution ---
import numpy as np


def attention(x):
    scores = x @ x.T / np.sqrt(x.shape[1])
    weights = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)
    return weights @ x


def with_positions(x, table):
    """x (time, width), table (longest time, width)."""
    return x + table[: len(x)]


rng = np.random.default_rng(17)
x, table = rng.standard_normal((4, 3)), rng.standard_normal((8, 3))
order = [2, 0, 3, 1]
for name, f in [
    ("without", attention),
    ("with", lambda t: attention(with_positions(t, table))),
]:
    print(f"{name:8} gap {np.abs(f(x[order]) - f(x)[order]).max():.3f}")


# --- tests ---
rng = np.random.default_rng(3)
X, T = rng.standard_normal((4, 3)), rng.standard_normal((8, 3))


def test_shape_stays():
    "One vector for each token, of the same width"
    assert with_positions(X, T).shape == X.shape, "Add only the first len(x) rows."


def test_each_place_gets_its_row():
    "Token number i gets row number i of the table"
    got = with_positions(X, T)
    assert not np.allclose(got, X), "Nothing was added yet."
    assert np.allclose(got, X + T[:4]), "Add table[0] to the first token, and so on."


def test_order_now_matters():
    "Shuffled tokens no longer give shuffled answers"
    order = [1, 3, 0, 2]
    a = attention(with_positions(X[order], T))
    b = attention(with_positions(X, T))[order]
    assert not np.allclose(a, b), "The positions must stay put when tokens move."
