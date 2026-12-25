"""
title: Find the label bug
prompt: This pipeline shuffles the data, and a model trained on it learns nothing.
    Find the fault and repair `shuffle`, so that every row keeps its own label.
hint: Make one order with `rng.permutation(len(X))` and use it for both arrays.
"""

# --- starter ---
import numpy as np


def shuffle(X, y, seed):
    rng = np.random.default_rng(seed)
    X_new = X[rng.permutation(len(X))]
    y_new = y[rng.permutation(len(y))]
    return X_new, y_new


# Row i holds the number i, and its label is 10 times as large.
X = np.arange(6.0).reshape(6, 1)
X_new, y_new = shuffle(X, 10 * np.arange(6), seed=14)
print("rows:  ", X_new[:, 0])
print("labels:", y_new)

# --- solution ---
import numpy as np


def shuffle(X, y, seed):
    order = np.random.default_rng(seed).permutation(len(X))
    return X[order], y[order]


# Row i holds the number i, and its label is 10 times as large.
X = np.arange(6.0).reshape(6, 1)
X_new, y_new = shuffle(X, 10 * np.arange(6), seed=14)
print("rows:  ", X_new[:, 0])
print("labels:", y_new)


# --- tests ---
def run(seed):
    X = np.arange(50.0).reshape(50, 1)
    return shuffle(X, 10 * np.arange(50), seed)


def test_pairs_stay_together():
    "Every row keeps its own label"
    for seed in (0, 1000):
        X_new, y_new = run(seed)
        assert np.array_equal(y_new, 10 * X_new[:, 0]), (
            "Some rows now carry the label of another row. Use one order for both."
        )


def test_it_still_shuffles():
    "The rows really are mixed, and none is lost"
    rows = run(3)[0][:, 0]
    assert not np.array_equal(rows, np.arange(50)), "The rows are still in order."
    assert np.array_equal(np.sort(rows), np.arange(50)), "Each row should come once."


def test_the_seed_decides():
    "The seed decides the order"
    assert np.array_equal(run(5)[0], run(5)[0]), "The same seed, the same order."
    assert not np.array_equal(run(5)[0], run(6)[0]), "Another seed, another order."
