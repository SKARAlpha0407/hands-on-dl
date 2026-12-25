"""
title: What the first loss should be
prompt: Finish `check_first_loss`. It returns the loss of a batch of raw scores, and
    `True` if that loss is less than 1 away from what a model without a clue would
    show.
hint: A clueless model gives every class the same probability, so its loss is
    `np.log(classes)`. The number of classes is `scores.shape[1]`.
"""

# --- starter ---
import numpy as np


def cross_entropy(scores, y):
    shifted = scores - scores.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return float(-log_probs[np.arange(len(y)), y].mean())


def check_first_loss(scores, y):
    loss = cross_entropy(scores, y)
    healthy = True  # your code here
    return loss, healthy


rng = np.random.default_rng(14)
y = rng.integers(0, 10, 32)
print("small scores:", check_first_loss(rng.normal(0, 0.3, (32, 10)), y))
print("huge scores: ", check_first_loss(rng.normal(0, 16, (32, 10)), y))

# --- solution ---
import numpy as np


def cross_entropy(scores, y):
    shifted = scores - scores.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return float(-log_probs[np.arange(len(y)), y].mean())


def check_first_loss(scores, y):
    loss = cross_entropy(scores, y)
    healthy = bool(abs(loss - np.log(scores.shape[1])) < 1)
    return loss, healthy


rng = np.random.default_rng(14)
y = rng.integers(0, 10, 32)
print("small scores:", check_first_loss(rng.normal(0, 0.3, (32, 10)), y))
print("huge scores: ", check_first_loss(rng.normal(0, 16, (32, 10)), y))


# --- tests ---
def test_no_clue_is_healthy():
    "Equal scores for 10 classes are healthy"
    loss, ok = check_first_loss(np.zeros((4, 10)), np.array([0, 1, 2, 3]))
    assert abs(loss - np.log(10)) < 1e-6, "Return the loss that `cross_entropy` gives."
    assert ok, "A loss of ln(10) is just what you expect. Return True."


def test_huge_scores_are_flagged():
    "Confident and wrong is flagged"
    scores = np.zeros((2, 10))
    scores[:, 0] = 20
    assert not check_first_loss(scores, np.array([1, 2]))[1], (
        "This loss is about 20, far above ln(10) = 2.3. Compare the loss with "
        "`np.log` of the number of classes."
    )


def test_the_number_of_classes_counts():
    "The expected value depends on the number of classes"
    y = np.array([0, 1])
    assert check_first_loss(np.zeros((2, 1000)), y)[1], (
        "With 1,000 classes a loss of 6.9 is healthy. Do not write 10 into the code: "
        "use `scores.shape[1]`."
    )
    confident = np.array([[9.0, 0.0], [9.0, 0.0]])
    assert not check_first_loss(confident, y)[1], "With 2 classes, 4.5 is too high."
