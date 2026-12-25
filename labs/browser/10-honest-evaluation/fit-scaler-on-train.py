"""
title: Scale without looking
prompt: This `scale` works, but it learns its mean and spread from the training and
    the test rows together. Repair it, so that only the training rows are used.
hint: Work out `mean` and `spread` from `X_train` alone, then apply the same two to
    both.
"""

# --- starter ---
import numpy as np


def scale(X_train, X_test):
    everything = np.concatenate([X_train, X_test])
    mean = everything.mean(axis=0)
    spread = everything.std(axis=0)
    return (X_train - mean) / spread, (X_test - mean) / spread


X_train = np.array([[1.0], [2.0], [3.0]])
X_test = np.array([[10.0]])
print(scale(X_train, X_test)[0][:, 0].round(2))


# --- solution ---
import numpy as np


def scale(X_train, X_test):
    mean = X_train.mean(axis=0)
    spread = X_train.std(axis=0)
    return (X_train - mean) / spread, (X_test - mean) / spread


X_train = np.array([[1.0], [2.0], [3.0]])
X_test = np.array([[10.0]])
print(scale(X_train, X_test)[0][:, 0].round(2))


# --- tests ---
A = np.array([[1.0, 10.0], [2.0, 30.0], [3.0, 50.0]])
B = np.array([[10.0, 90.0], [2.0, 30.0]])


def test_training_rows_have_mean_0_and_spread_1():
    "The training rows end up with mean 0 and spread 1"
    out = scale(A, B)[0]
    assert np.allclose(out.mean(axis=0), 0), "The test rows still move the mean."
    assert np.allclose(out.std(axis=0), 1), "Take the spread of the training rows."


def test_test_rows_use_the_training_numbers():
    "Test rows are scaled with the training numbers"
    out = scale(A, B)[1]
    want = (B - A.mean(axis=0)) / A.std(axis=0)
    assert np.allclose(out, want), "Use the training mean and spread for the test rows."


def test_training_does_not_depend_on_test_rows():
    "Other test rows leave the training rows alone"
    same = np.allclose(scale(A, B)[0], scale(A, B * 100)[0])
    assert same, "The test rows still leak into the scaling."
