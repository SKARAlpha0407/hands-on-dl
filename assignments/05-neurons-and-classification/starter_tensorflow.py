"""A softmax classifier by hand, in TensorFlow.

Write the four functions below. No built-in softmax, loss, slope or optimiser. The
logarithm, exp and sums are yours to use.
"""

import keras
import tensorflow as tf

BATCH = 16  # rows for each step


def log_softmax(z):
    """The logarithm of the softmax of every row of `z`, which has shape (n, classes).

    It has to stay finite for scores of plus and minus 1,000, so never take the
    logarithm of a probability that may have been rounded to 0.
    """
    raise NotImplementedError(
        "Take the highest score of each row away, then subtract the logarithm of the "
        "sum of exp along the row."
    )


def cross_entropy(z, y):
    """The average over all rows of minus the log-probability of the true class.

    `y` holds class numbers from 0, with shape (n,). Returns a single number (a tensor
    without any axis).
    """
    raise NotImplementedError(
        "Take one number out of each row of log_softmax(z), the one of the true class. "
        "Return minus their average."
    )


def grad_wrt_logits(z, y):
    """The slope of `cross_entropy(z, y)` for every score, in the shape of `z`.

    Use your own formula. The loss is an average over n rows, so n is part of it.
    """
    raise NotImplementedError(
        "Subtract the one-hot labels from the probabilities. Then think about what the "
        "average over n rows does to each slope."
    )


def train_classifier(X, y, classes, lr, epochs, seed):
    """Fit one softmax layer with mini-batches of BATCH rows, starting at zero weights.

    Returns (W, b, losses):
    - W has shape (inputs, classes), b has shape (classes,), and the scores are
      X @ W + b.
    - losses: the cross-entropy over all rows at the start and after every epoch.

    Every epoch goes through all rows once, in a new random order. The same seed gives
    the same result. Take the slopes from `grad_wrt_logits`, once for each batch.
    """
    raise NotImplementedError(
        "Start W and b at zero. In every epoch, shuffle the rows, cut them into groups "
        "of BATCH, and take one step for each group. Record the loss after the epoch."
    )
