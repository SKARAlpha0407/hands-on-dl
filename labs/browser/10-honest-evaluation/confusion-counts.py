"""
title: Four counts, two scores
prompt: Finish `confusion`. It returns `tp, fp, fn, tn, precision, recall`. A case is
    flagged when its probability is above the threshold. If nothing is flagged, or
    nothing is positive, the score that would divide by 0 is 0.
hint: Make `flagged = p > threshold`, then count with `np.sum(flagged & (y == 1))` and
    its three relatives. Precision divides by all flagged cases, recall by all
    positive ones.
"""

# --- starter ---
import numpy as np


def confusion(y, p, threshold):
    tp = fp = fn = tn = 0  # your counts here
    precision = recall = 0.0
    return tp, fp, fn, tn, precision, recall


y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
p = np.array([0.9, 0.6, 0.2, 0.7, 0.4, 0.3, 0.2, 0.1])
print(confusion(y, p, 0.5))


# --- solution ---
import numpy as np


def confusion(y, p, threshold):
    flagged = p > threshold
    tp = int(np.sum(flagged & (y == 1)))
    fp = int(np.sum(flagged & (y == 0)))
    fn = int(np.sum(~flagged & (y == 1)))
    tn = int(np.sum(~flagged & (y == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return tp, fp, fn, tn, precision, recall


y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
p = np.array([0.9, 0.6, 0.2, 0.7, 0.4, 0.3, 0.2, 0.1])
print(confusion(y, p, 0.5))


# --- tests ---
Y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
P = np.array([0.9, 0.6, 0.2, 0.7, 0.4, 0.3, 0.2, 0.1])


def test_the_four_counts():
    "The four counts"
    got = tuple(confusion(Y, P, 0.5)[:4])
    assert got == (2, 1, 1, 4), f"Expected tp, fp, fn, tn = 2, 1, 1, 4 and got {got}."


def test_precision_and_recall():
    "Precision and recall"
    precision, recall = confusion(Y, P, 0.35)[4:]
    assert np.isclose(precision, 0.5), "At 0.35, 2 of 4 flagged cases are positive."
    assert np.isclose(recall, 2 / 3), "At 0.35, 2 of 3 positive cases are found."


def test_nothing_flagged():
    "Nothing flagged: precision is 0"
    out = confusion(Y, P, 0.95)
    assert tuple(out[:4]) == (0, 0, 3, 5), "Above 0.95 nothing is flagged."
    assert out[4] == 0 and out[5] == 0, "Give 0 instead of dividing by 0."
