"""A softmax classifier by hand, in TensorFlow: a finished answer.

Try the starter first. Yours may look different and still be right.
"""

import keras
import tensorflow as tf

BATCH = 16  # rows for each step


def log_softmax(z):
    """The logarithm of the softmax of every row of `z`, which has shape (n, classes).

    It has to stay finite for scores of plus and minus 1,000, so never take the
    logarithm of a probability that may have been rounded to 0.
    """
    lifted = z - tf.reduce_max(z, axis=1, keepdims=True)
    return lifted - tf.math.log(tf.reduce_sum(tf.exp(lifted), axis=1, keepdims=True))


def cross_entropy(z, y):
    """The average over all rows of minus the log-probability of the true class.

    `y` holds class numbers from 0, with shape (n,). Returns a single number (a tensor
    without any axis).
    """
    return -tf.reduce_mean(tf.gather(log_softmax(z), y, batch_dims=1))


def grad_wrt_logits(z, y):
    """The slope of `cross_entropy(z, y)` for every score, in the shape of `z`.

    Use your own formula. The loss is an average over n rows, so n is part of it.
    """
    probs = tf.exp(log_softmax(z))
    return (probs - tf.one_hot(y, z.shape[1])) / len(y)


def train_classifier(X, y, classes, lr, epochs, seed):
    """Fit one softmax layer with mini-batches of BATCH rows, starting at zero weights.

    Returns (W, b, losses):
    - W has shape (inputs, classes), b has shape (classes,), and the scores are
      X @ W + b.
    - losses: the cross-entropy over all rows at the start and after every epoch.

    Every epoch goes through all rows once, in a new random order. The same seed gives
    the same result. Take the slopes from `grad_wrt_logits`, once for each batch.
    """
    chance = keras.random.SeedGenerator(seed)  # moves on after every shuffle
    W, b = tf.zeros((X.shape[1], classes)), tf.zeros(classes)
    losses = [float(cross_entropy(X @ W + b, y))]
    for epoch in range(epochs):
        order = keras.random.shuffle(tf.range(len(y)), seed=chance)
        for start in range(0, len(y), BATCH):
            rows = order[start : start + BATCH]
            X_batch, y_batch = tf.gather(X, rows), tf.gather(y, rows)
            slope_z = grad_wrt_logits(X_batch @ W + b, y_batch)
            W = W - lr * tf.matmul(X_batch, slope_z, transpose_a=True)
            b = b - lr * tf.reduce_sum(slope_z, axis=0)
        losses.append(float(cross_entropy(X @ W + b, y)))
    return W, b, losses
