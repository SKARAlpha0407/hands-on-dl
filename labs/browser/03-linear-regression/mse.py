"""
title: Score a line
prompt: Finish `mse`, so that it returns the average squared miss. The code below it
    scores three walks. Then change the last prediction to 80 and watch the score.
hint: Do three things, from the inside out. Subtract the targets from the predictions,
    square the result with `** 2`, and take `np.mean` of the squares.
"""

# --- starter ---
import numpy as np


def mse(pred, target):
    return 0.0  # your code here


minutes = np.array([42.0, 50.0, 70.0])  # what the walks took
pred = np.array([44.0, 49.0, 67.0])  # what a line said
print("misses:", pred - minutes)
print("loss:", round(mse(pred, minutes), 2))


# --- solution ---
import numpy as np


def mse(pred, target):
    return np.mean((pred - target) ** 2)


minutes = np.array([42.0, 50.0, 70.0])  # what the walks took
pred = np.array([44.0, 49.0, 67.0])  # what a line said
print("misses:", pred - minutes)
print("loss:", round(mse(pred, minutes), 2))


# --- tests ---
def score(pred, target):
    result = mse(np.array(pred), np.array(target))
    assert result is not None, "The function returns nothing. Add a `return`."
    assert np.shape(result) == (), (
        f"The loss has to be one number, but it has shape {np.shape(result)}. "
        "Take the mean of the squares."
    )
    return float(result)


def test_the_sum_by_hand():
    "The two walks from the lesson score 360 at a weight of 0"
    loss = score([0.0, 0.0], [12.0, 24.0])
    assert loss != 0, "The loss is still 0. Replace the 0.0 with your calculation."
    assert loss != 720, "720 is the sum of the squares. Divide by the number of walks."
    assert loss != 18, "18 is the average miss without squares. Square each miss first."
    assert loss != 324, "324 squares the average. Square first, then take the average."
    assert np.isclose(loss, 360), f"It should be 360, but it is {loss:.4g}."


def test_misses_do_not_cancel():
    "One guess 3 too high and one 3 too low do not make a perfect score"
    loss = score([13.0, 7.0], [10.0, 10.0])
    assert loss != 0, (
        "The two misses cancelled out. Square each one before you average."
    )
    assert np.isclose(loss, 9), f"Both squares are 9, so not {loss:.4g}."


def test_a_perfect_line():
    "A line that hits every walk has a loss of 0"
    loss = score([12.0, 24.0, 36.0], [12.0, 24.0, 36.0])
    assert loss == 0, f"There are no misses here, but the loss is {loss:.4g}."


def test_one_large_miss():
    "One miss of 10 counts for more than ten misses of 1"
    one, many = score([10.0] + [0.0] * 9, [0.0] * 10), score([1.0] * 10, [0.0] * 10)
    assert np.isclose(one, 10), f"One miss of 10 in ten walks gives 10, not {one:.4g}."
    assert np.isclose(many, 1), f"Ten misses of 1 give 1, not {many:.4g}."
