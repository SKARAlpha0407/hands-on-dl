"""
title: Train one neuron
prompt: Finish the loop in `train`. The slope of the cross-entropy at each score is
    `p - y`. Turn it into a slope for the weights and one for the bias, then take the
    step.
hint: Call `p - y` the `miss`. The slope for the weights is `X.T @ miss / len(y)`, and
    the slope for the bias is the average miss. Then move both against their slopes, as
    in lesson 4.
"""

# --- starter ---
import numpy as np

rng = np.random.default_rng(5)
# Two groups of made-up flowers: petal length and width, already on a common scale.
short = rng.normal([-1.0, -1.0], 0.5, size=(30, 2))
long = rng.normal([1.0, 1.0], 0.5, size=(30, 2))
X = np.vstack([short, long])
y = np.repeat([0, 1], 30)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def train(X, y, rate, steps):
    w, b = np.zeros(X.shape[1]), 0.0
    for step in range(steps):
        p = sigmoid(X @ w + b)
        # your code here: the miss, the two slopes, and one step for w and for b
    return w, b


w, b = train(X, y, rate=0.5, steps=100)
p = sigmoid(X @ w + b)
print("weights:", np.round(w, 2), " bias:", round(float(b), 2))
print(f"{np.sum((p > 0.5) == (y == 1))} of {len(y)} flowers right")


# --- solution ---
import numpy as np

rng = np.random.default_rng(5)
# Two groups of made-up flowers: petal length and width, already on a common scale.
short = rng.normal([-1.0, -1.0], 0.5, size=(30, 2))
long = rng.normal([1.0, 1.0], 0.5, size=(30, 2))
X = np.vstack([short, long])
y = np.repeat([0, 1], 30)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def train(X, y, rate, steps):
    w, b = np.zeros(X.shape[1]), 0.0
    for step in range(steps):
        p = sigmoid(X @ w + b)
        miss = p - y
        w = w - rate * X.T @ miss / len(y)
        b = b - rate * np.mean(miss)
    return w, b


w, b = train(X, y, rate=0.5, steps=100)
p = sigmoid(X @ w + b)
print("weights:", np.round(w, 2), " bias:", round(float(b), 2))
print(f"{np.sum((p > 0.5) == (y == 1))} of {len(y)} flowers right")


# --- tests ---
def one_step_by_hand():
    # Two flowers with one input, 1 and 3. At w = 0 both get p = 0.5, so the misses are
    # 0.5 and -0.5, and the slope is (0.5 * 1 - 0.5 * 3) / 2 = -0.5.
    return np.array([[1.0], [3.0]]), np.array([0, 1])


def test_first_step_matches_the_sum_by_hand():
    "Inputs 1 and 3 with labels 0 and 1: one step at rate 1 ends at w = 0.5"
    w, b = train(*one_step_by_hand(), rate=1.0, steps=1)
    assert np.shape(w) == (1,), "w should hold one weight for each input."
    assert w[0] != 0, "The weight did not move. Take a step inside the loop."
    assert w[0] > 0, "The weight went down, which is uphill here. Subtract the slope."
    assert not np.isclose(w[0], 1.0), (
        "The step is twice too long. Divide by the number of rows, and leave out the "
        "factor 2, which belongs to squared error."
    )
    assert not np.isclose(w[0], [0.125, 0.25]).any(), (
        "The step is too short. The slope at the score is p - y and nothing else: the "
        "factor p * (1 - p) belongs to squared error."
    )
    assert np.isclose(w[0], 0.5), f"w should be 0.5, but it is {w[0]:.4g}."
    assert np.isclose(b, 0), f"Both misses cancel, so b stays at 0, not {float(b):.4g}."


def test_the_bias_moves_too():
    "With more flowers of kind 1, the bias goes up"
    _, b = train(np.zeros((4, 1)), np.array([1, 1, 1, 0]), rate=1.0, steps=1)
    assert b != 0, "The bias did not move. Its slope is the average miss."
    assert np.isclose(b, 0.25), f"After one step b should be 0.25, not {float(b):.4g}."


def test_a_neuron_learns_how_often_yes_is_true():
    "Without any clue, it ends at the share of kind 1: 3 out of 4"
    _, b = train(np.zeros((4, 1)), np.array([1, 1, 1, 0]), rate=1.0, steps=200)
    share = sigmoid(b)
    assert np.isclose(share, 0.75, atol=0.01), (
        f"It ends at a probability of {share:.2f}. Work p out again in every step, and "
        "use p itself, not whether it is above 0.5."
    )


def test_it_splits_the_two_groups():
    "On the two groups, at least 58 of 60 flowers are right"
    w, b = train(X, y, rate=0.5, steps=100)
    right = np.sum((sigmoid(X @ w + b) > 0.5) == (y == 1))
    assert right >= 58, f"Only {right} of 60 are right."
