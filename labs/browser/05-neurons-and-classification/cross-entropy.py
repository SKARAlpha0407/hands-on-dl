"""
title: Price a prediction
prompt: Finish `cross_entropy`. `log_probs` already holds the logarithm of every
    probability. Pick the one of the true class in each row, and return minus their
    average.
hint: Writing `log_probs[np.arange(len(y)), y]` takes one number out of each row. From
    row 0 it takes column `y[0]`, from row 1 column `y[1]`, and so on. Then use
    `np.mean`, and mind the sign.
"""

# --- starter ---
import numpy as np


def cross_entropy(scores, y):
    """scores: one row for each flower. y: the number of the true class, from 0."""
    lifted = scores - scores.max(axis=1, keepdims=True)
    log_probs = lifted - np.log(np.exp(lifted).sum(axis=1, keepdims=True))
    return 0.0  # your code here


scores = np.array([[1.0, 3.0, 2.0], [4.0, 0.0, 0.0]])
y = np.array([2, 0])  # the first flower is of kind 2, the second of kind 0
print(f"loss: {cross_entropy(scores, y):.3f}")
print(f"no idea, 3 classes: {cross_entropy(np.zeros((1, 3)), np.array([0])):.3f}")


# --- solution ---
import numpy as np


def cross_entropy(scores, y):
    """scores: one row for each flower. y: the number of the true class, from 0."""
    lifted = scores - scores.max(axis=1, keepdims=True)
    log_probs = lifted - np.log(np.exp(lifted).sum(axis=1, keepdims=True))
    return -np.mean(log_probs[np.arange(len(y)), y])


scores = np.array([[1.0, 3.0, 2.0], [4.0, 0.0, 0.0]])
y = np.array([2, 0])  # the first flower is of kind 2, the second of kind 0
print(f"loss: {cross_entropy(scores, y):.3f}")
print(f"no idea, 3 classes: {cross_entropy(np.zeros((1, 3)), np.array([0])):.3f}")


# --- tests ---
def test_our_flower():
    "Scores 1, 3, 2 with truth 2 cost 1.408"
    loss = cross_entropy(np.array([[1.0, 3.0, 2.0]]), np.array([2]))
    assert np.ndim(loss) == 0, "Return one number: the average over the rows."
    assert loss != 0, "The loss is still 0. Pick the entry of the true class."
    assert loss > 0, "The loss is below 0. The logarithm needs a minus sign."
    assert not np.isclose(loss, 0.4076, atol=0.001), (
        "This is the cost for class 1, the highest score. Use the true class, y."
    )
    assert np.isclose(loss, 1.4076, atol=0.001), f"It should be 1.408, not {loss:.3f}."


def test_no_idea_costs_ln_k():
    "Equal scores cost ln(K): 1.099 for 3 classes, 2.303 for 10"
    for classes in (3, 10):
        y = np.arange(classes)
        loss = cross_entropy(np.zeros((classes, classes)), y)
        assert np.isclose(loss, np.log(classes)), (
            f"{classes} equal scores should cost {np.log(classes):.3f}, but you return "
            f"{loss:.3f}. Take one number from each row, then the average."
        )


def test_average_over_rows():
    "Two rows: the average of both costs"
    scores = np.array([[1.0, 3.0, 2.0], [4.0, 0.0, 0.0]])
    first = cross_entropy(scores[:1], np.array([2]))
    second = cross_entropy(scores[1:], np.array([0]))
    both = cross_entropy(scores, np.array([2, 0]))
    assert both != 0, "The loss is still 0."
    assert not np.isclose(both, first + second), "This is the sum. Take the average."
    assert np.isclose(both, (first + second) / 2), (
        f"It should be 0.722, not {both:.3f}."
    )


def test_sure_and_wrong_costs_most():
    "Being sure and wrong costs more than having no idea"
    y = np.array([0])
    sure = cross_entropy(np.array([[0.0, 8.0, 0.0]]), y)
    unsure = cross_entropy(np.array([[0.0, 0.0, 0.0]]), y)
    assert sure > unsure, f"Sure and wrong cost {sure:.3f}, no idea cost {unsure:.3f}."
    assert np.isclose(sure, 8.0007, atol=0.001), f"It should be 8.001, not {sure:.3f}."
