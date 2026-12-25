"""
title: Solve XOR with nothing but NumPy
prompt: Forward and backward are ready. Finish `train`. In every step, get the four
    gradients, move all four tables against them, and append the new loss.
hint: `backward` returns the gradients in the same order as `params`. The step is the
    one from lesson 4, `w - rate * grad`, once for each of the four.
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

    grad_W2 = a1.T @ grad_scores
    grad_b2 = grad_scores.sum(axis=0)
    grad_a1 = grad_scores @ W2.T
    grad_z1 = grad_a1 * (z1 > 0)
    grad_W1 = X.T @ grad_z1
    grad_b1 = grad_z1.sum(axis=0)
    return grad_W1, grad_b1, grad_W2, grad_b2


def train(params, X, y, rate, steps):
    params = list(params)
    losses = [loss(params, X, y)]
    for step in range(steps):
        pass  # your code here: find the slopes, take the step, note the loss
    return params, losses


X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
y = np.array([0, 1, 1, 0])  # 1 when exactly one input is 1

rng = np.random.default_rng(7)
W1, W2 = rng.normal(size=(2, 16)), rng.normal(size=(16, 2))
start = [W1, np.zeros(16), W2, np.zeros(2)]
params, losses = train(start, X, y, rate=0.5, steps=500)
print(f"loss {losses[0]:.3f} at the start, {losses[-1]:.3f} at the end")
print("its answers:", forward(params, X)[-1].argmax(axis=1), "and the truth:", y)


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


def train(params, X, y, rate, steps):
    params = list(params)
    losses = [loss(params, X, y)]
    for step in range(steps):
        grads = backward(params, X, y)
        params = [w - rate * grad for w, grad in zip(params, grads)]
        losses.append(loss(params, X, y))
    return params, losses


X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
y = np.array([0, 1, 1, 0])  # 1 when exactly one input is 1

rng = np.random.default_rng(7)
W1, W2 = rng.normal(size=(2, 16)), rng.normal(size=(16, 2))
start = [W1, np.zeros(16), W2, np.zeros(2)]
params, losses = train(start, X, y, rate=0.5, steps=500)
print(f"loss {losses[0]:.3f} at the start, {losses[-1]:.3f} at the end")
print("its answers:", forward(params, X)[-1].argmax(axis=1), "and the truth:", y)


# --- tests ---
def new_start(seed=0):
    rng = np.random.default_rng(seed)
    return [
        rng.normal(size=(2, 16)),
        np.zeros(16),
        rng.normal(size=(16, 2)),
        np.zeros(2),
    ]


def test_one_step_moves_all_four_tables():
    "One step moves both weight tables and both biases downhill"
    before = new_start()
    after, _ = train([w.copy() for w in before], X, y, 0.5, 1)
    grads = backward(before, X, y)
    for name, old, new, grad in zip(("W1", "b1", "W2", "b2"), before, after, grads):
        assert not np.allclose(old, new), f"{name} did not move. Update all four."
        assert not np.allclose(new, old + 0.5 * grad), (
            f"{name} went uphill. Subtract the rate times the gradient."
        )
        assert np.allclose(new, old - 0.5 * grad), (
            f"{name} should move by rate times its gradient. Work out all four "
            "gradients before you move the first table."
        )


def test_one_loss_for_every_stop():
    "The list holds the loss at the start and after every step"
    end, losses = train(new_start(), X, y, 0.5, 5)
    assert len(losses) == 6, f"5 steps make 6 losses, but there are {len(losses)}."
    assert np.isclose(losses[-1], loss(end, X, y)), (
        "The last loss does not belong to the final weights. Append after the move."
    )


def test_it_solves_the_puzzle():
    "From three different starts, all four corners come out right"
    for seed in (0, 1000, 2000):
        end, losses = train(new_start(seed), X, y, 0.5, 500)
        answers = forward(end, X)[-1].argmax(axis=1)
        assert list(answers) == [0, 1, 1, 0], (
            f"It answers {list(answers)}, not 0 1 1 0."
        )
        assert losses[-1] < 0.05, f"The loss is still {losses[-1]:.3f}."
