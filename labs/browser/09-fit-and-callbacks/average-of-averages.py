"""
title: The average of averages
prompt: Finish `epoch_loss`. Each batch reports the mean loss of its own rows. Return
    the mean over all rows of the epoch, when the last batch is short.
hint: Multiply each batch mean by its number of rows, add these up, and divide by the
    total number of rows.
"""

# --- starter ---
import numpy as np


def epoch_loss(batch_means, batch_sizes):
    return float(np.mean(batch_means))  # wrong when the sizes differ


# Two batches: 32 easy rows and 1 hard row.
print("epoch loss:", epoch_loss([0.2, 2.0], [32, 1]))


# --- solution ---
import numpy as np


def epoch_loss(batch_means, batch_sizes):
    return float(np.sum(np.multiply(batch_means, batch_sizes)) / np.sum(batch_sizes))


# Two batches: 32 easy rows and 1 hard row.
print("epoch loss:", epoch_loss([0.2, 2.0], [32, 1]))


# --- tests ---
def test_short_batch():
    "A batch of 1 row counts as 1 row"
    got = epoch_loss([0.2, 2.0], [32, 1])
    assert got is not None, "Return the loss."
    assert not np.isclose(got, 1.1), "That counts both batches the same. Weigh by rows."
    assert np.isclose(got, 8.4 / 33), "Add mean times rows, then divide by all rows."


def test_equal_batches():
    "With equal batches, the plain average is right"
    assert np.isclose(epoch_loss([1.0, 3.0], [4, 4]), 2.0), "Two equal batches give 2."


def test_one_batch():
    "One batch keeps its own mean"
    assert np.isclose(epoch_loss([0.7], [9]), 0.7), "Divide by rows, not by batches."
