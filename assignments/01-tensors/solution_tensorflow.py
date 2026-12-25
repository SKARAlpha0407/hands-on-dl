"""A small tensor toolkit, in TensorFlow: a finished answer.

Try the starter first. Yours may look different and still be right.
"""

import tensorflow as tf


def batch_images(images, size):
    """Cut a stack of pictures into batches, with one picture in each row.

    `images` has shape (n, height, width). Returns a list of float32 tensors of shape
    (size, height * width). The last one may have fewer rows. The order stays the same.
    You may loop over the batches, but not over the pictures.
    """
    rows = tf.cast(tf.reshape(images, (len(images), -1)), tf.float32)
    return [rows[start : start + size] for start in range(0, len(rows), size)]


def rescale_columns(x):
    """Map every column of `x`, shape (n, d), to the range from 0 to 1.

    The smallest value of a column becomes 0 and the largest becomes 1. A column in
    which all values are equal becomes 0. Returns float32 and leaves `x` as it was.
    """
    x = tf.cast(x, tf.float32)
    smallest, largest = tf.reduce_min(x, axis=0), tf.reduce_max(x, axis=0)
    width = largest - smallest
    width = tf.where(width > 0, width, 1.0)  # a constant column stays at 0 / 1
    return (x - smallest) / width


def pairwise_sq_dists(a, b):
    """Squared distances between every row of `a` and every row of `b`.

    `a` has shape (n, d) and `b` has shape (m, d). The result has shape (n, m) and is
    float32. Its cell (i, j) is the sum of (a[i] - b[j]) ** 2 over the d columns.
    """
    a, b = tf.cast(a, tf.float32), tf.cast(b, tf.float32)
    miss = a[:, None, :] - b[None, :, :]  # (n, 1, d) - (1, m, d) gives (n, m, d)
    return tf.reduce_sum(miss**2, axis=2)


def safe_squared_error(pred, target):
    """The mean of (pred - target) ** 2, as a float32 tensor without axes.

    Raises ValueError, with both shapes in the message, if the shapes differ in any way.
    """
    if pred.shape != target.shape:
        shapes = f"{tuple(pred.shape)} and {tuple(target.shape)}"
        raise ValueError(f"pred and target have different shapes: {shapes}")
    # Convert before subtracting: whole numbers without a sign cannot go below 0.
    miss = tf.cast(pred, tf.float32) - tf.cast(target, tf.float32)
    return tf.reduce_mean(miss**2)
