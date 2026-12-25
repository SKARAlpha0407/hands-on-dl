"""
title: One recurrent step, then a whole sentence
prompt: Finish `step`, which makes a new state as tanh(x W + state U + b). Then finish
    `read`, which starts from a state of zeros, takes the words one at a time and
    returns the last state. It gets the true `length`, and must not read the padding
    after it.
hint: The same `W`, `U` and `b` are used for every word. Loop over `range(length)` and
    give each step the state that the step before has made.
"""

# --- starter ---
import numpy as np


def step(x, state, W, U, b):
    return state  # your code here


def read(X, length, W, U, b):
    """X has one row per position. Returns the state after `length` rows."""
    state = np.zeros(len(b))
    return state  # your code here


W, U, b = np.array([[1.0]]), np.array([[0.5]]), np.array([0.0])
print("read 1, -1:", read(np.array([[1.0], [-1.0]]), 2, W, U, b))
print("read -1, 1:", read(np.array([[-1.0], [1.0]]), 2, W, U, b))


# --- solution ---
import numpy as np


def step(x, state, W, U, b):
    return np.tanh(x @ W + state @ U + b)


def read(X, length, W, U, b):
    """X has one row per position. Returns the state after `length` rows."""
    state = np.zeros(len(b))
    for t in range(length):
        state = step(X[t], state, W, U, b)
    return state


W, U, b = np.array([[1.0]]), np.array([[0.5]]), np.array([0.0])
print("read 1, -1:", read(np.array([[1.0], [-1.0]]), 2, W, U, b))
print("read -1, 1:", read(np.array([[-1.0], [1.0]]), 2, W, U, b))


# --- tests ---
def weights():
    rng = np.random.default_rng(0)
    return rng.normal(size=(3, 2)), rng.normal(size=(2, 2)), rng.normal(size=2)


def test_one_step():
    "One step uses the input, the old state and the bias"
    W, U, b = weights()
    x, h = np.array([1.0, -2.0, 0.5]), np.array([0.3, -0.7])
    got = step(x, h, W, U, b)
    assert np.allclose(got, np.tanh(x @ W + h @ U + b)), (
        "A step is tanh(x @ W + state @ U + b). Check that the old state is used."
    )


def test_the_state_is_carried():
    "Every word changes the state that the next word sees"
    W, U, b = weights()
    X = np.random.default_rng(1).normal(size=(4, 3))
    h = np.zeros(2)
    for x in X:
        h = np.tanh(x @ W + h @ U + b)
    assert np.allclose(read(X, 4, W, U, b), h), (
        "Start from zeros and pass each new state into the next step."
    )


def test_padding_is_not_read():
    "Rows after the true length change nothing"
    W, U, b = weights()
    X = np.random.default_rng(2).normal(size=(3, 3))
    padded = np.vstack([X, np.zeros((5, 3))])
    assert np.allclose(read(padded, 3, W, U, b), read(X, 3, W, U, b)), (
        "Loop over `length` rows, not over all rows of X."
    )
    assert not np.allclose(read(X, 3, W, U, b), 0), (
        "`read` still returns its start state."
    )
