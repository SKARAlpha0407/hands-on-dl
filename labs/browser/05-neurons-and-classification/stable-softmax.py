"""
title: Turn scores into probabilities
prompt: Finish `softmax`. Each row of `scores` belongs to one flower, and each row of
    the result has to add up to 1. It must also survive scores of 1,000.
hint: Take the highest score of each row away first, with `scores.max(axis=1,
    keepdims=True)`. Then use `np.exp`, and divide each row by its own sum, again with
    `axis=1` and `keepdims=True`.
"""

# --- starter ---
import numpy as np


def softmax(scores):
    return scores  # your code here


scores = np.array([[1.0, 3.0, 2.0], [0.0, 0.0, 0.0]])
print("ordinary scores:")
print(np.round(softmax(scores), 3))
print("the same scores, each one 1000 higher:")
print(np.round(softmax(scores + 1000), 3))


# --- solution ---
import numpy as np


def softmax(scores):
    lifted = np.exp(scores - scores.max(axis=1, keepdims=True))
    return lifted / lifted.sum(axis=1, keepdims=True)


scores = np.array([[1.0, 3.0, 2.0], [0.0, 0.0, 0.0]])
print("ordinary scores:")
print(np.round(softmax(scores), 3))
print("the same scores, each one 1000 higher:")
print(np.round(softmax(scores + 1000), 3))


# --- tests ---
def test_every_row_adds_up_to_one():
    "Every row adds up to 1"
    rows = softmax(np.array([[1.0, 3.0, 2.0], [0.5, -1.0, 4.0]]))
    assert np.shape(rows) == (2, 3), "Two rows of three scores give two rows of three."
    assert not np.isclose(np.sum(rows), 1), (
        "The whole table adds up to 1. Divide each row by its own sum, with axis=1."
    )
    sums = np.sum(rows, axis=1)
    assert np.allclose(sums, 1), f"The rows add up to {np.round(sums, 3)}, not to 1."


def test_our_flower():
    "Scores 1, 3, 2 become 0.090, 0.665, 0.245"
    row = np.round(softmax(np.array([[1.0, 3.0, 2.0]]))[0], 3)
    assert not np.allclose(row, [0.167, 0.5, 0.333], atol=0.002), (
        "These are the scores divided by their sum. Take np.exp of each score first."
    )
    assert np.allclose(row, [0.09, 0.665, 0.245], atol=0.002), f"The row is {row}."


def test_negative_scores():
    "Scores below 0 still give probabilities above 0"
    row = softmax(np.array([[-2.0, -1.0, -3.0]]))[0]
    assert np.all(row > 0) and np.isclose(row.sum(), 1), (
        f"The row is {np.round(row, 3)}."
    )
    assert np.argmax(row) == 1, "The highest score should get the highest probability."


def test_large_scores():
    "Scores around 1,000 do not overflow"
    row = softmax(np.array([[1001.0, 1003.0, 1002.0]]))[0]
    assert np.isfinite(row).all(), (
        "The result holds nan, because exp(1003) is too large for the computer. Take "
        "the highest score of each row away before you use np.exp."
    )
    assert np.allclose(row, [0.09003, 0.66524, 0.24473], atol=1e-4), (
        "Adding the same number to every score should not change the probabilities."
    )


def test_each_row_uses_its_own_highest_score():
    "Two rows of very different size do not disturb each other"
    rows = softmax(np.array([[1000.0, 1001.0], [0.0, 1.0]]))
    assert np.isfinite(rows).all(), (
        "The second row was lost. Take away the highest score of each row, not the "
        "highest score of the whole table."
    )
    assert np.allclose(rows[0], rows[1]), "Both rows have a gap of 1, so they match."
