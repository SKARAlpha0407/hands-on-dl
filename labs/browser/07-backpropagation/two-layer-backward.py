"""
title: The backward pass of two layers
prompt: The forward pass is the one from lesson 6, and the slope at the scores is done.
    Write the six lines that carry it back to `W2`, `b2`, `W1` and `b1`.
hint: Every table of weights gets (what came in).T @ (the slope of what went out). A
    bias gets the sum over the rows. Going back through `W2` takes `W2.T`, and ReLU lets
    the slope pass only where `z1` is above 0.
"""

# --- starter ---
import numpy as np


def forward(params, X):
    W1, b1, W2, b2 = params
    z1 = X @ W1 + b1
    a1 = np.maximum(z1, 0)
    scores = a1 @ W2 + b2
    return z1, a1, scores


def softmax(scores):
    powers = np.exp(scores - scores.max(axis=1, keepdims=True))
    return powers / powers.sum(axis=1, keepdims=True)


def loss(params, X, y):
    probs = softmax(forward(params, X)[-1])
    return -np.log(probs[np.arange(len(y)), y]).mean()


def backward(params, X, y):
    W1, b1, W2, b2 = params
    z1, a1, scores = forward(params, X)
    truth = np.eye(scores.shape[1])[y]
    grad_scores = (softmax(scores) - truth) / len(y)  # done for you

    # your code here: six lines, from the last layer back to the first
    grad_W2 = np.zeros_like(W2)
    grad_b2 = np.zeros_like(b2)
    grad_a1 = np.zeros_like(a1)
    grad_z1 = np.zeros_like(z1)
    grad_W1 = np.zeros_like(W1)
    grad_b1 = np.zeros_like(b1)
    return grad_W1, grad_b1, grad_W2, grad_b2


rng = np.random.default_rng(7)
X, y = rng.normal(size=(5, 2)), np.array([0, 1, 2, 1, 0])
params = [rng.normal(size=shape) for shape in ((2, 4), 4, (4, 3), 3)]
for name, w, grad in zip(("W1", "b1", "W2", "b2"), params, backward(params, X, y)):
    size = np.abs(grad).max()
    print(f"{name} {w.shape}: gradient {grad.shape}, largest {size:.3f}")


# --- solution ---
import numpy as np


def forward(params, X):
    W1, b1, W2, b2 = params
    z1 = X @ W1 + b1
    a1 = np.maximum(z1, 0)
    scores = a1 @ W2 + b2
    return z1, a1, scores


def softmax(scores):
    powers = np.exp(scores - scores.max(axis=1, keepdims=True))
    return powers / powers.sum(axis=1, keepdims=True)


def loss(params, X, y):
    probs = softmax(forward(params, X)[-1])
    return -np.log(probs[np.arange(len(y)), y]).mean()


def backward(params, X, y):
    W1, b1, W2, b2 = params
    z1, a1, scores = forward(params, X)
    truth = np.eye(scores.shape[1])[y]
    grad_scores = (softmax(scores) - truth) / len(y)  # done for you

    grad_W2 = a1.T @ grad_scores
    grad_b2 = grad_scores.sum(axis=0)
    grad_a1 = grad_scores @ W2.T
    grad_z1 = grad_a1 * (z1 > 0)
    grad_W1 = X.T @ grad_z1
    grad_b1 = grad_z1.sum(axis=0)
    return grad_W1, grad_b1, grad_W2, grad_b2


rng = np.random.default_rng(7)
X, y = rng.normal(size=(5, 2)), np.array([0, 1, 2, 1, 0])
params = [rng.normal(size=shape) for shape in ((2, 4), 4, (4, 3), 3)]
for name, w, grad in zip(("W1", "b1", "W2", "b2"), params, backward(params, X, y)):
    size = np.abs(grad).max()
    print(f"{name} {w.shape}: gradient {grad.shape}, largest {size:.3f}")


# --- tests ---
def small_case(seed=0):
    rng = np.random.default_rng(seed)
    X, y = rng.normal(size=(6, 3)), rng.integers(0, 2, 6)
    params = [rng.normal(size=shape) for shape in ((3, 5), 5, (5, 2), 2)]
    return params, X, y


def by_nudge(params, X, y, k):
    grad = np.zeros_like(params[k])
    for place in np.ndindex(*grad.shape):
        for sign in (1, -1):
            moved = [w.copy() for w in params]
            moved[k][place] += sign * 1e-5
            grad[place] += sign * loss(moved, X, y) / 2e-5
    return grad


def check(k, name, advice):
    params, X, y = small_case()
    grad = np.asarray(backward(params, X, y)[k])
    assert grad.shape == params[k].shape, (
        f"The gradient of {name} should have the shape {params[k].shape} of {name}, "
        f"but it has {grad.shape}."
    )
    assert np.any(grad), f"The gradient of {name} is still 0 everywhere."
    assert np.allclose(grad, by_nudge(params, X, y, k), atol=1e-6), advice


def test_last_weights():
    "The gradient of W2 matches the nudges"
    check(2, "W2", "What comes into W2 is `a1`, so use `a1.T @ grad_scores`.")


def test_last_bias():
    "The gradient of b2 matches the nudges"
    check(
        3,
        "b2",
        "Add `grad_scores` over the rows. An average would divide by the number of "
        "rows a second time.",
    )


def test_first_weights():
    "The gradient of W1 matches the nudges"
    params, X, y = small_case()
    z1, _, scores = forward(params, X)
    no_gate = X.T @ ((softmax(scores) - np.eye(2)[y]) / len(y) @ params[2].T)
    grad = np.asarray(backward(params, X, y)[0])
    assert grad.shape != no_gate.shape or not np.allclose(grad, no_gate), (
        "The slope went straight through ReLU. Where `z1` is 0 or less, block it."
    )
    check(
        0,
        "W1",
        "Go back in three moves: through `W2.T`, through ReLU, then `X.T @ grad_z1`.",
    )


def test_first_bias():
    "The gradient of b1 matches the nudges"
    check(1, "b1", "Add `grad_z1` over the rows, as you did for `b2`.")
