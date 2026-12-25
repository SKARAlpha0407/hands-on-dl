"""Lesson 10: an evaluation module you can trust. PyTorch version.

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
import torch
from torch import nn


def train_network(X, y, seed):
    """Plain SGD on a small network. Returns a function from rows to probabilities."""
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(X.shape[1], 32), nn.ReLU(), nn.Linear(32, 1))
    optimiser = torch.optim.SGD(model.parameters(), lr=0.1)
    X_all = torch.tensor(X, dtype=torch.float32)
    y_all = torch.tensor(y, dtype=torch.float32)
    for epoch in range(40):
        for rows in torch.randperm(len(X)).split(32):
            optimiser.zero_grad()
            scores = model(X_all[rows])[:, 0]
            nn.functional.binary_cross_entropy_with_logits(
                scores, y_all[rows]
            ).backward()
            optimiser.step()

    def predict(X_new):
        with torch.inference_mode():
            scores = model(torch.tensor(X_new, dtype=torch.float32))[:, 0]
        return torch.sigmoid(scores).numpy()

    return predict


def group_split(groups, fractions, seed):
    names = np.random.default_rng(seed).permutation(np.unique(groups))
    cuts = (np.cumsum(fractions)[:-1] * len(names)).round().astype(int)
    return [np.flatnonzero(np.isin(groups, part)) for part in np.split(names, cuts)]


class Standardiser:
    def fit(self, X):
        self.mean = X.mean(axis=0)
        spread = X.std(axis=0)
        self.spread = np.where(spread > 1e-12, spread, 1.0)
        return self

    def transform(self, X):
        return (X - self.mean) / self.spread


def report(y, p, threshold, groups):
    flagged = p > threshold
    tp = int(np.sum(flagged & (y == 1)))
    fp = int(np.sum(flagged & (y == 0)))
    fn = int(np.sum(~flagged & (y == 1)))
    tn = int(np.sum(~flagged & (y == 0)))
    accuracy = (tp + tn) / len(y)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": accuracy,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "standard_error": float(np.sqrt(accuracy * (1 - accuracy) / len(y))),
        "group_accuracy": {
            g.item(): float(np.mean(flagged[groups == g] == y[groups == g]))
            for g in np.unique(groups)
        },
    }


def train_and_report(X, y, patients, seed):
    train, test = group_split(patients, [0.7, 0.3], seed)
    scaler = Standardiser().fit(X[train])
    net = train_network(scaler.transform(X[train]), y[train], seed)

    def predict(X_raw):
        return net(scaler.transform(X_raw))

    return predict, report(y[test], predict(X[test]), 0.5, patients[test])
