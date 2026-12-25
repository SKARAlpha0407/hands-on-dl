"""Rescue a network that memorises, in TensorFlow.

Write the four pieces that have a TODO. Images are float32 NumPy arrays (rows, 64) with
values 0 to 1, each row an 8 x 8 picture. Labels are int64 (rows,). `build_model` is
given: it makes a network with your Dropout layer and returns raw scores.

config is a dict with the keys seed, epochs, batch_size, rate, hidden, dropout, decay
and max_shift.
"""

import keras
import numpy as np
import tensorflow as tf


class Dropout(keras.layers.Layer):
    """In training, set each value to 0 with probability `rate` and divide the
    survivors by 1 - rate. In evaluation, return x unchanged. Draw a new mask on every
    call. Do not use the library's own dropout.
    """

    def __init__(self, rate):
        super().__init__()
        self.rate = rate

    def call(self, x, training=False):
        raise NotImplementedError("TODO: mask and scale in training mode only")


def build_model(hidden, rate):
    layers = [keras.Input((64,))]
    for width in hidden:
        layers += [keras.layers.Dense(width, "relu"), Dropout(rate)]
    return keras.Sequential(layers + [keras.layers.Dense(10)])  # raw scores


def l2_penalty(params):
    """The sum of all squared values in a list of weight tables, as one tensor that
    gradients can flow through. No factor in front: the caller adds it.
    """
    raise NotImplementedError("TODO: add up the squares of every table in params")


def shift_images(x, max_shift, seed):
    """Move every picture by its own random whole number of pixels, from -max_shift to
    max_shift, down and to the right. Blank pixels (0) come in: nothing wraps round to
    the other side. The same seed gives the same result, another seed another one.
    Return a new float32 array (rows, 64) and leave x as it was.
    """
    raise NotImplementedError(
        "TODO: pad with zeros, then cut an 8 x 8 window out of each picture"
    )


def train_regularised(train, val, config):
    """Train on train = (X, y) with plain SGD and return (model, history).

    - In every epoch, take the rows in a new random order, in batches of batch_size.
    - If max_shift > 0, train each epoch on shift_images of the original training
      pictures, with a new seed every epoch. Never shift the validation pictures.
    - The loss of a batch is cross-entropy plus decay / 2 * l2_penalty of the weight
      tables (not the biases). Dropout is on for training steps only.
    - After each epoch, measure cross-entropy on val = (X, y), in evaluation mode and
      without penalty. history = {"valid": [one number per epoch], "best_epoch": n},
      with n counted from 1.
    - Return the model with the weights of the best epoch, ready for evaluation.
    """
    raise NotImplementedError(
        "TODO: the training loop with shifts, penalty, dropout and best weights"
    )
