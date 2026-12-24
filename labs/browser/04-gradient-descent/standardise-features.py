"""
title: Put every column on the same scale
prompt: Finish `standardise`, so that every column has an average of 0 and a spread of
    1. Then finish `undo`, which turns weights found on the scaled columns into
    weights for the original ones.
hint: Use `axis=0` to work down each column. A prediction uses `(X - mean) / spread`,
    so each weight ends up divided by its spread, and the parts with `mean` belong to
    the bias.
"""

# --- starter ---
import numpy as np

# Six patients: age in years, and a blood reading that runs into the hundreds.
X = np.array(
    [
        [59.0, 157.0],
        [48.0, 183.0],
        [72.0, 156.0],
        [24.0, 198.0],
        [50.0, 192.0],
        [23.0, 139.0],
    ]
)


def standardise(X):
    mean = 0.0  # your code here: one number for each column
    spread = 1.0  # your code here: one number for each column
    return (X - mean) / spread, mean, spread


def undo(w, b, mean, spread):
    return w, b  # your code here


Z, mean, spread = standardise(X)
print("averages:", np.round(Z.mean(axis=0), 3))
print("spreads: ", np.round(Z.std(axis=0), 3))


# --- solution ---
import numpy as np

# Six patients: age in years, and a blood reading that runs into the hundreds.
X = np.array(
    [
        [59.0, 157.0],
        [48.0, 183.0],
        [72.0, 156.0],
        [24.0, 198.0],
        [50.0, 192.0],
        [23.0, 139.0],
    ]
)


def standardise(X):
    mean = X.mean(axis=0)
    spread = X.std(axis=0)
    return (X - mean) / spread, mean, spread


def undo(w, b, mean, spread):
    return w / spread, b - np.sum(w * mean / spread)


Z, mean, spread = standardise(X)
print("averages:", np.round(Z.mean(axis=0), 3))
print("spreads: ", np.round(Z.std(axis=0), 3))


# --- tests ---
def test_every_column_has_an_average_of_zero():
    "Every column has an average of 0"
    averages = standardise(X)[0].mean(axis=0)
    assert np.allclose(averages, 0), f"The averages are {np.round(averages, 2)}."


def test_every_column_has_a_spread_of_one():
    "Every column has a spread of 1"
    spreads = standardise(X)[0].std(axis=0)
    assert np.allclose(spreads, 1), f"The spreads are {np.round(spreads, 2)}."


def test_each_column_keeps_its_own_numbers():
    "Each column has its own mean and spread"
    _, mean, spread = standardise(X)
    assert np.shape(mean) == (2,), (
        "`mean` should hold two numbers, one for each column. Use axis=0."
    )
    assert np.shape(spread) == (2,), (
        "`spread` should hold two numbers, one for each column. Use axis=0."
    )


def test_undo_gives_the_same_predictions():
    "The undone weights predict the same from the original columns"
    mean, spread = np.array([46.0, 170.0]), np.array([18.0, 22.0])
    w, b = np.array([3.0, -5.0]), 150.0
    w_raw, b_raw = undo(w, b, mean, spread)
    from_scaled = (X - mean) / spread @ w + b
    from_raw = X @ w_raw + b_raw
    assert not np.allclose(w_raw, w), "The weights are still the scaled ones."
    assert np.allclose(w_raw, w / spread), "Divide each weight by its own spread."
    assert np.allclose(from_raw, from_scaled), (
        "The weights are right, the bias is not. Subtract the sum of w * mean / spread."
    )
