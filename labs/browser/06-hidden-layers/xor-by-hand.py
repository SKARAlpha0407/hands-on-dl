"""
title: Solve the puzzle with two units
prompt: Unit 1 already counts how many inputs are on. Its values at the corners are 0,
    1, 1 and 2, but the score has to be 0, 1, 1 and 0. Choose the weights and the bias
    of unit 2, and then the weight of unit 2 in `W2`, so that every score is right.
hint: Only the corner (1, 1) is wrong. Give unit 2 a bias that keeps it at 0 until both
    inputs are on. Then let `W2` take away as much of unit 2 as you need.
"""

# --- starter ---
import numpy as np


def relu(z):
    return np.maximum(0, z)


# One column for each unit. Unit 2 is the second column: change its zeros.
W1 = np.array([[1.0, 0.0], [1.0, 0.0]])
b1 = np.array([0.0, 0.0])
W2 = np.array([1.0, 0.0])
b2 = 0.0

corners = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
a1 = relu(corners @ W1 + b1)
score = a1 @ W2 + b2
print("corner      unit 1  unit 2  score  wanted")
for corner, units, value, y in zip(corners.tolist(), a1, score, (0, 1, 1, 0)):
    print(f"{corner}  {units[0]:6.1f}  {units[1]:6.1f}  {value:5.1f}  {y:6d}")


# --- solution ---
import numpy as np


def relu(z):
    return np.maximum(0, z)


# Unit 2 has the same weights as unit 1, but it wakes up one step later.
W1 = np.array([[1.0, 1.0], [1.0, 1.0]])
b1 = np.array([0.0, -1.0])
W2 = np.array([1.0, -2.0])
b2 = 0.0

corners = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
a1 = relu(corners @ W1 + b1)
score = a1 @ W2 + b2
print("corner      unit 1  unit 2  score  wanted")
for corner, units, value, y in zip(corners.tolist(), a1, score, (0, 1, 1, 0)):
    print(f"{corner}  {units[0]:6.1f}  {units[1]:6.1f}  {value:5.1f}  {y:6d}")


# --- tests ---
def units_at(corner):
    return np.maximum(0, np.array(corner) @ np.asarray(W1) + np.asarray(b1))


def score_at(corner):
    return float(units_at(corner) @ np.asarray(W2) + b2)


def test_two_units_and_one_score():
    "The network has two inputs, two units and one score"
    assert np.shape(W1) == (2, 2), "W1 needs two rows and two columns."
    assert np.shape(b1) == (2,), "b1 needs one bias for each unit."
    assert np.shape(W2) == (2,), "W2 needs one weight for each unit."


def test_the_second_unit_takes_part():
    "Unit 2 does something, and the score uses it"
    values = [units_at(corner)[1] for corner in ([0, 0], [0, 1], [1, 0], [1, 1])]
    assert any(values), "Unit 2 is 0 at every corner, so it cannot repair anything."
    assert W2[1] != 0, "The score ignores unit 2. Give it a weight in W2."


def test_blue_corners():
    "The score is 0 at (0, 0) and at (1, 1)"
    assert np.isclose(score_at([0, 0]), 0), (
        f"At (0, 0) the score is {score_at([0, 0]):.3g}, not 0."
    )
    assert np.isclose(score_at([1, 1]), 0), (
        f"At (1, 1) the score is {score_at([1, 1]):.3g}, not 0. "
        "Take away more or less of unit 2."
    )


def test_red_corners():
    "The score is 1 at (0, 1) and at (1, 0)"
    for corner in ([0, 1], [1, 0]):
        assert np.isclose(score_at(corner), 1), (
            f"At {tuple(corner)} the score is {score_at(corner):.3g}, not 1. "
            "Unit 2 should still be asleep there."
        )
