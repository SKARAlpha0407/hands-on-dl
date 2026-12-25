"""Lesson 10: an evaluation module you can trust. TensorFlow version.

1. group_split(groups, fractions, seed)
   `groups` names the patient of every row. Returns one sorted array of row numbers for
   each entry of `fractions`. The fractions are shares of the patients, not of the rows
   (round each share to whole patients; the last part takes the rest). All rows of one
   patient are in the same part. The same seed gives the same parts.
2. Standardiser()
   `fit(X)` learns a mean and a spread for every column and returns the object.
   `transform(X)` uses them, and never learns again. A column with spread 0 comes out
   as 0 on the rows it was fitted on (divide by 1 there).
3. report(y, p, threshold, groups)
   A case is flagged when p > threshold. Returns a dict with tp, fp, fn, tn, accuracy,
   precision, recall (0.0 when it would divide by 0), standard_error (of the accuracy)
   and group_accuracy, a dict from group name to the accuracy on that group.
4. train_and_report(X, y, patients, seed)
   X is raw (not scaled), one row per visit. Split by patient, fit the scaling on the
   training rows, train a small network, and report on patients it never saw. Returns
   (predict, result): predict(X_raw) gives probabilities, and result is what report()
   returns for your test rows at threshold 0.5, with the patient numbers as groups.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras


def train_network(X, y, seed):
    """Plain SGD on a small network. Returns a function from rows to probabilities."""
    raise NotImplementedError(
        "Train a small network with plain SGD and return predict(rows)"
    )


def group_split(groups, fractions, seed):
    raise NotImplementedError(
        "Mix the patients, not the rows, then collect each part's rows"
    )


class Standardiser:
    def fit(self, X):
        raise NotImplementedError(
            "Learn the mean and spread of every column from X, and return self"
        )

    def transform(self, X):
        raise NotImplementedError("Use the mean and spread that fit() stored")


def report(y, p, threshold, groups):
    raise NotImplementedError(
        "Count tp, fp, fn, tn, then the scores, the error and the groups"
    )


def train_and_report(X, y, patients, seed):
    raise NotImplementedError(
        "Split by patient, scale from training rows, train, report on test rows"
    )
