"""A multilayer perceptron from raw matrices, in TensorFlow.

Write the five functions below. No layers, models or optimisers from the framework. Its
loss and its slopes are yours to use.
"""

import keras  # noqa: F401  keras.random and keras.losses
import tensorflow as tf  # noqa: F401

SPREAD = 0.5  # of the random weights at the start


def init_params(sizes, seed):
    """Start values for a network, as a list with one pair (W, b) for each layer.

    sizes [2, 16, 2] means 2 inputs, 16 hidden units and 2 scores. It gives two pairs:
    W (2, 16) with b (16,), then W (16, 2) with b (2,).
    - W holds random numbers around 0 with a spread of SPREAD, different in every layer.
    - b holds zeros.
    The same seed gives the same numbers, and another seed gives others.
    """
    raise NotImplementedError(
        "Go through the neighbours in sizes. For each pair, draw a table W of shape "
        "(inputs, units) and make a list b of zeros. One generator serves all layers."
    )


def forward(params, X):
    """The scores of the network for every row of X, with shape (n, sizes[-1]).

    A ReLU follows every layer except the last. It works for any number of layers,
    also for a single one.
    """
    raise NotImplementedError(
        "Pass X through one layer after the other, with values @ W + b. Put a ReLU "
        "after each layer, but not after the last one."
    )


def collapse(W1, b1, W2, b2):
    """One layer (W, b) that does the same as two layers without a ReLU between them.

    X @ W + b equals (X @ W1 + b1) @ W2 + b2 for every X.
    """
    raise NotImplementedError(
        "Multiply the brackets away in (X @ W1 + b1) @ W2 + b2. The table that X meets "
        "is W, and all the rest is b."
    )


def count_params(sizes):
    """How many weights and biases a network with these layer sizes has, as an int."""
    raise NotImplementedError(
        "Add up two things for every layer: inputs times units, and one bias per unit."
    )


def train_moons(X, y, seed):
    """Train a network on two classes of points, and return its params.

    X has shape (n, 2), and y holds the classes 0 and 1. The sizes, the learning rate
    and the number of steps are your choice, but finish within a few seconds. The seed
    decides the start, so the same seed gives the same network.

    The loss may come from `keras.losses`, and the slopes from `tf.GradientTape`. The
    tape watches a `tf.Variable` on its own, and `assign_sub` changes one in place.
    Take the step yourself: weight minus rate times slope.
    """
    raise NotImplementedError(
        "Start with init_params. Then repeat: work out the scores, the loss and the "
        "slopes, and move every weight a step against its slope."
    )
