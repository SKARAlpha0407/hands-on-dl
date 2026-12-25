"""An automatic run doctor: five checks that look at a model before you train it.

Every function gets a `model` from `build_model` and a `batch`, a pair `(X, y)` of
NumPy arrays. No function may change the model it is given: work on a copy.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras

LABELS = [
    "healthy",
    "wrong-labels",
    "unscaled-inputs",
    "frozen-layer",
    "rate-too-high",
    "output-softmax",
]


def build_model(W1, W2, softmax=False, freeze=False):
    """Given. A network of one hidden ReLU layer, from two tables of first weights."""
    layers = [
        keras.Input((W1.shape[0],)),
        keras.layers.Dense(W1.shape[1], activation="relu"),
        keras.layers.Dense(W2.shape[1]),
    ]
    if softmax:
        layers.append(keras.layers.Softmax())
    net = keras.Sequential(layers)
    for layer, W in zip(net.layers[:2], (W1, W2)):
        layer.set_weights([W, np.zeros(W.shape[1], "float32")])
    net.layers[0].trainable = not freeze
    return net


def get_weights(model):
    """Given. Every weight and bias as NumPy arrays."""
    return [w.copy() for w in model.get_weights()]


def check_first_loss(model, batch, classes):
    """True if the loss of this batch is less than 1 away from ln(classes).

    The model's output counts as raw scores, whatever its last layer is.
    """
    raise NotImplementedError("write check_first_loss: the docstring has the rules")


def can_overfit(model, batch):
    """True if a copy of the model learns this batch by heart.

    Take 600 steps of plain SGD at rate 0.1 on the whole batch. True if the loss on
    the batch is then below 0.1.
    """
    raise NotImplementedError("write can_overfit: the docstring has the rules")


def update_ratios(model, batch, rate=0.1):
    """One number for each table of weights (not the biases), first layer first.

    Take one step of plain SGD at `rate` on a copy. The number is the length of the
    change of the table divided by the length of the table before the step.
    A frozen table gives exactly 0.
    """
    raise NotImplementedError("write update_ratios: the docstring has the rules")


def dead_unit_share(model, batch):
    """Share of hidden units that give 0 for every row of the batch."""
    raise NotImplementedError("write dead_unit_share: the docstring has the rules")


def diagnose(model, batch, config):
    """One label from LABELS. `config` holds "rate", "classes" and "reference".

    `config["reference"]` is a table with one average picture for each class. Apply
    these rules in this order, and return at the first that holds:

    1. "wrong-labels": fewer than half of the labels agree with the class whose
       reference picture is most similar to the row (cosine similarity).
    2. "unscaled-inputs": `check_first_loss` fails.
    3. "frozen-layer": an update ratio at `config["rate"]` is exactly 0.
    4. "rate-too-high": an update ratio at `config["rate"]` is above 0.1.
    5. "output-softmax": `can_overfit` fails.
    6. "healthy" otherwise.
    """
    raise NotImplementedError("write diagnose: the docstring has the rules")
