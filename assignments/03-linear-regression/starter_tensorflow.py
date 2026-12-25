"""Best line, two ways, in TensorFlow.

Write four short functions. Each one is a few lines long.
"""

import tensorflow as tf  # noqa: F401


def predict(X, w, b):
    """One prediction for each row of X, as a tensor of shape (n,).

    X has shape (n, d), w has shape (d,), and b is a single number.
    """
    raise NotImplementedError(
        "Multiply X by w with one matrix product, then add b. No loop is needed."
    )


def mse(pred, y):
    """The mean squared error between two tensors of shape (n,), as a single number."""
    raise NotImplementedError(
        "Subtract y from the predictions, square the misses, and take their mean."
    )


def mse_grad(X, y, w, b):
    """The slopes of the mean squared error at the point (w, b).

    Returns (slope_w, slope_b). slope_w has the shape of w, slope_b is a single number.
    Work out the formula yourself. The framework's own slopes are not allowed here,
    because the tests use them to check yours.
    """
    raise NotImplementedError(
        "Work out the slope of one squared miss with the chain rule, for w and for b. "
        "Then average over all rows."
    )


def fit_least_squares(X, y):
    """The weights and the bias with the lowest mean squared error, in one go.

    Returns (w, b). w has shape (d,), and b is a single number. You may use a function
    of the framework that solves least squares, but it knows nothing about a bias.
    """
    raise NotImplementedError(
        "Give X one more column that is always 1, so that the bias becomes a weight. "
        "Solve for all the weights together, then split the answer into w and b."
    )
