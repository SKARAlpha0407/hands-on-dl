"""Best line, two ways, in TensorFlow: a finished answer.

Try the starter first. Yours may look different and still be right.
"""

import tensorflow as tf


def predict(X, w, b):
    """One prediction for each row of X, as a tensor of shape (n,).

    X has shape (n, d), w has shape (d,), and b is a single number.
    """
    return tf.linalg.matvec(X, w) + b


def mse(pred, y):
    """The mean squared error between two tensors of shape (n,), as a single number."""
    return tf.reduce_mean((pred - y) ** 2)


def mse_grad(X, y, w, b):
    """The slopes of the mean squared error at the point (w, b).

    Returns (slope_w, slope_b). slope_w has the shape of w, slope_b is a single number.
    Work out the formula yourself. The framework's own slopes are not allowed here,
    because the tests use them to check yours.
    """
    miss = predict(X, w, b) - y
    slope_w = 2 * tf.linalg.matvec(X, miss, transpose_a=True) / len(y)
    return slope_w, 2 * tf.reduce_mean(miss)


def fit_least_squares(X, y):
    """The weights and the bias with the lowest mean squared error, in one go.

    Returns (w, b). w has shape (d,), and b is a single number. You may use a function
    of the framework that solves least squares, but it knows nothing about a bias.
    """
    columns = tf.concat([X, tf.ones((len(X), 1))], axis=1)
    answer = tf.linalg.lstsq(columns, y[:, None], fast=False)[:, 0]
    return answer[:-1], answer[-1]
