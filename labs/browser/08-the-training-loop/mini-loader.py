"""
title: A loader of your own
prompt: Finish `batches` so that it gives one pass over the data. Every row comes once,
    together with its own label, in an order that the seed decides. The last batch may
    be short.
hint: Ask `np.random.default_rng(seed)` for a `permutation` of the row numbers. Then
    walk through that order in jumps of `size`, and use each slice of row numbers to
    pick rows from X and from y.
"""

# --- starter ---
import numpy as np


def batches(X, y, size, seed):
    result = []
    # your code here: mix the row numbers, cut them into groups, collect (X, y) pairs
    return result


# Row i holds the number i, and its label is 10 times as large.
X = np.arange(10.0).reshape(10, 1)
y = 10 * np.arange(10)

for X_batch, y_batch in batches(X, y, size=4, seed=0):
    print(X_batch[:, 0], y_batch)
print("number of batches:", len(batches(X, y, size=4, seed=0)))


# --- solution ---
import numpy as np


def batches(X, y, size, seed):
    order = np.random.default_rng(seed).permutation(len(X))
    result = []
    for first in range(0, len(X), size):
        rows = order[first : first + size]
        result.append((X[rows], y[rows]))
    return result


# Row i holds the number i, and its label is 10 times as large.
X = np.arange(10.0).reshape(10, 1)
y = 10 * np.arange(10)

for X_batch, y_batch in batches(X, y, size=4, seed=0):
    print(X_batch[:, 0], y_batch)
print("number of batches:", len(batches(X, y, size=4, seed=0)))


# --- tests ---
def one_pass(rows, size, seed):
    X = np.arange(float(rows)).reshape(rows, 1)
    parts = list(batches(X, 10 * np.arange(rows), size, seed))
    assert parts, "No batches came back. Collect a pair (X, y) for each group of rows."
    return [part[0][:, 0] for part in parts], [part[1] for part in parts]


def test_the_last_batch_is_short():
    "10 rows in batches of 4 make batches of 4, 4 and 2"
    sizes = [len(part) for part in one_pass(10, 4, 0)[0]]
    assert sizes != [4, 4], "Two rows are lost. Keep the short batch at the end."
    assert sizes == [4, 4, 2], f"The batches should have 4, 4 and 2 rows, not {sizes}."


def test_no_empty_batch_when_it_fits():
    "8 rows in batches of 4 make exactly two batches"
    sizes = [len(part) for part in one_pass(8, 4, 0)[0]]
    assert sizes == [4, 4], f"The batches should have 4 and 4 rows, not {sizes}."


def test_every_row_comes_once():
    "Every row comes exactly once"
    seen = sorted(np.concatenate(one_pass(50, 8, 1)[0]).astype(int).tolist())
    assert seen == list(range(50)), (
        "Some rows are missing or come twice. Mix the row numbers once with "
        "`permutation`, then cut that one order into groups."
    )


def test_labels_stay_with_their_rows():
    "Every label stays with its own row"
    X_parts, y_parts = one_pass(50, 8, 1)
    assert np.array_equal(np.concatenate(y_parts), 10 * np.concatenate(X_parts)), (
        "Some rows arrived with the label of another row. Use one order for X and y."
    )


def test_the_seed_decides():
    "The seed decides the order"

    def order(seed):
        return np.concatenate(one_pass(50, 8, seed)[0]).tolist()

    assert order(1) != sorted(order(1)), "The rows still stand in their old order."
    assert order(1) == order(1), "The same seed should give the same order twice."
    assert order(1) != order(2), "Another seed should give another order."
