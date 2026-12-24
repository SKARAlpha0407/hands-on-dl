"""Descent from scratch, in TensorFlow.

Write `minibatches` and `train`. No built-in optimiser: the update rule is yours.
"""

import math

import keras
import tensorflow as tf

PATIENCE = 10  # epochs
SMALLEST_GAIN = 0.0001  # 0.01% of the loss


def mse(X, y, w, b):
    """The mean squared error over all rows, as a Python number. Use it as it is."""
    return float(tf.reduce_mean((tf.linalg.matvec(X, w) + b - y) ** 2))


def minibatches(X, y, size, seed):
    """One pass over the data in a random order, as a list of (X_part, y_part).

    Every row is in exactly one part, together with its own target. Every part has
    `size` rows, except the last one, which holds what is left. The same seed gives the
    same order.
    """
    raise NotImplementedError(
        "Put the row numbers in a random order, cut that order into groups of `size`, "
        "and collect X and y for each group in a list."
    )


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
    raise NotImplementedError(
        "Start w and b at zero. In every epoch, take one step for each part that "
        "`minibatches` gives you, then measure the loss over all rows and decide "
        "whether to stop."
    )
