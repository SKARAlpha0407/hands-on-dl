"""
title: Forward, and keep everything
prompt: Finish `forward` for a network with one hidden layer of ReLU units. Return all
    three stages, `z1`, `a1` and `scores`. The next lesson needs every one of them, and
    nobody wants to work them out twice.
hint: Three lines. A dense layer turns X into `z1`, `relu` turns `z1` into `a1`, and a
    second dense layer turns `a1` into the scores. The scores get no ReLU.
"""

# --- starter ---
import numpy as np


def relu(z):
    return np.maximum(0, z)


def forward(X, W1, b1, W2, b2):
    n, K = len(X), W2.shape[1]
    z1 = np.zeros((n, W1.shape[1]))  # your code here
    a1 = np.zeros((n, W1.shape[1]))  # your code here
    scores = np.zeros((n, K))  # your code here
    return z1, a1, scores


# Two points, three hidden units, two classes.
X = np.array([[1.0, 0.0], [2.0, 1.0]])
W1 = np.array([[1.0, -1.0, 2.0], [0.0, 1.0, -1.0]])
b1 = np.array([0.0, 0.0, -1.0])
W2 = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 2.0]])
b2 = np.array([0.5, 0.0])

for name, value in zip(("z1", "a1", "scores"), forward(X, W1, b1, W2, b2)):
    print(f"{name:6s} {value.shape}  {value.tolist()}")


# --- solution ---
import numpy as np


def relu(z):
    return np.maximum(0, z)


def forward(X, W1, b1, W2, b2):
    z1 = X @ W1 + b1
    a1 = relu(z1)
    scores = a1 @ W2 + b2
    return z1, a1, scores


# Two points, three hidden units, two classes.
X = np.array([[1.0, 0.0], [2.0, 1.0]])
W1 = np.array([[1.0, -1.0, 2.0], [0.0, 1.0, -1.0]])
b1 = np.array([0.0, 0.0, -1.0])
W2 = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 2.0]])
b2 = np.array([0.5, 0.0])

for name, value in zip(("z1", "a1", "scores"), forward(X, W1, b1, W2, b2)):
    print(f"{name:6s} {value.shape}  {value.tolist()}")


# --- tests ---
def network(seed=0, n=5, d=2, units=7, K=3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    W1, b1 = rng.normal(size=(d, units)), rng.normal(size=units)
    W2, b2 = rng.normal(size=(units, K)), rng.normal(size=K)
    return X, W1, b1, W2, b2


def test_three_stages_with_the_right_shapes():
    "5 rows, 7 units and 3 classes give (5, 7), (5, 7) and (5, 3)"
    result = forward(*network())
    assert len(result) == 3, "Return z1, a1 and scores, in this order."
    shapes = [np.shape(value) for value in result]
    assert shapes == [(5, 7), (5, 7), (5, 3)], f"The shapes are {shapes}."


def test_the_first_stage():
    "z1 holds the weighted sums plus the biases"
    X, W1, b1, W2, b2 = network(1)
    z1, _, _ = forward(X, W1, b1, W2, b2)
    assert np.any(z1), "z1 is still all zeros. Work it out from X, W1 and b1."
    assert not np.allclose(z1, X @ W1), "z1 is missing the biases b1."
    assert np.allclose(z1, X @ W1 + b1), "z1 should be X @ W1 + b1, before the ReLU."


def test_the_hidden_units():
    "a1 keeps the positive numbers and turns the others into 0"
    X, W1, b1, W2, b2 = network(2)
    _, a1, _ = forward(X, W1, b1, W2, b2)
    assert np.all(np.asarray(a1) >= 0), "a1 has numbers below 0. Use relu on z1."
    assert np.allclose(a1, np.maximum(0, X @ W1 + b1)), "a1 should be relu(z1)."


def test_the_scores():
    "The scores come from a1, and they may be negative"
    X, W1, b1, W2, b2 = network(3)
    _, _, scores = forward(X, W1, b1, W2, b2)
    right = np.maximum(0, X @ W1 + b1) @ W2 + b2
    assert not np.allclose(scores, (X @ W1 + b1) @ W2 + b2), (
        "The scores were worked out from z1, so the ReLU had no effect. Use a1."
    )
    assert not np.allclose(scores, np.maximum(0, right)), (
        "A ReLU on the scores wipes out every negative one. Leave them as they are."
    )
    assert np.allclose(scores, right), "The scores should be a1 @ W2 + b2."
