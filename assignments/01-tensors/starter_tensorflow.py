"""A small tensor toolkit, in TensorFlow.

Write four functions. No loop over rows: let the tensor operations do it.
"""

import tensorflow as tf


def batch_images(images, size):
    """Cut a stack of pictures into batches, with one picture in each row.

    `images` has shape (n, height, width). Returns a list of float32 tensors of shape
    (size, height * width). The last one may have fewer rows. The order stays the same.
    You may loop over the batches, but not over the pictures.
    """
    raise NotImplementedError(
        "Turn each picture into a row with one reshape, convert to float32, then cut "
        "the table into pieces of `size` rows."
    )


def rescale_columns(x):
    """Map every column of `x`, shape (n, d), to the range from 0 to 1.

    The smallest value of a column becomes 0 and the largest becomes 1. A column in
    which all values are equal becomes 0. Returns float32 and leaves `x` as it was.
    """
    raise NotImplementedError(
        "Convert to float32, find the smallest and the largest value of each column, "
        "subtract and divide. Decide what to divide by when the two are equal."
    )


def pairwise_sq_dists(a, b):
    """Squared distances between every row of `a` and every row of `b`.

    `a` has shape (n, d) and `b` has shape (m, d). The result has shape (n, m) and is
    float32. Its cell (i, j) is the sum of (a[i] - b[j]) ** 2 over the d columns.
    """
    raise NotImplementedError(
        "Give `a` and `b` an extra axis of size 1, so that broadcasting pairs every "
        "row with every row. Then add up the squares over the last axis."
    )


def safe_squared_error(pred, target):
    """The mean of (pred - target) ** 2, as a float32 tensor without axes.

    Raises ValueError, with both shapes in the message, if the shapes differ in any way.
    """
    raise NotImplementedError(
        "Compare the two shapes first and raise a ValueError if they differ. Then "
        "convert to float32, subtract, square and average."
    )
