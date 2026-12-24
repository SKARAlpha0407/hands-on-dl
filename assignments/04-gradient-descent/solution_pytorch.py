"""Descent from scratch, in PyTorch: a finished answer.

Try the starter first. Yours may look different and still be right.
"""

import math

import torch

PATIENCE = 10  # epochs
SMALLEST_GAIN = 0.0001  # 0.01% of the loss


def mse(X, y, w, b):
    """The mean squared error over all rows, as a Python number. Use it as it is."""
    return ((X @ w + b - y) ** 2).mean().item()


def minibatches(X, y, size, seed):
    """One pass over the data in a random order, as a list of (X_part, y_part).

    Every row is in exactly one part, together with its own target. Every part has
    `size` rows, except the last one, which holds what is left. The same seed gives the
    same order.
    """
    shuffler = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(y), generator=shuffler)
    return [(X[rows], y[rows]) for rows in order.split(size)]


def train(X, y, lr, batch_size, epochs, seed):
    """Fit y = X @ w + b with mini-batch gradient descent, starting at zero.

    Returns (w, b, losses, status):
    - losses: the loss over all rows at the start and after every epoch.
    - w, b: the weights that gave the lowest number in `losses`.
    - status: "diverged", "converged" or "running". After each epoch, in this order:
      stop with "diverged" if the loss is inf, nan or higher than at the start;
      stop with "converged" if the lowest loss of the last PATIENCE epochs is less than
      SMALLEST_GAIN (a share of the loss) below the lowest loss before them;
      otherwise go on. When the epochs run out, the status is "running".

    Shuffle again for every epoch: give `minibatches` a new seed each time.
    """
    w, b = torch.zeros(X.shape[1]), torch.tensor(0.0)
    best = w, b
    losses = [mse(X, y, w, b)]
    for epoch in range(epochs):
        for X_part, y_part in minibatches(X, y, batch_size, seed + epoch):
            miss = X_part @ w + b - y_part
            w = w - lr * 2 * X_part.T @ miss / len(y_part)
            b = b - lr * 2 * miss.mean()

        loss = mse(X, y, w, b)
        if loss < min(losses):  # never true for nan, so broken weights are not kept
            best = w, b
        losses.append(loss)

        if not math.isfinite(loss) or loss > losses[0]:
            return *best, losses, "diverged"
        if len(losses) > PATIENCE:
            before, recent = min(losses[:-PATIENCE]), min(losses[-PATIENCE:])
            if recent > before * (1 - SMALLEST_GAIN):
                return *best, losses, "converged"
    return *best, losses, "running"
