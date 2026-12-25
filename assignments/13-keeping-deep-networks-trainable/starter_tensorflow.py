"""Rescue a network that will not learn: TensorFlow."""

import keras
import numpy as np
import tensorflow as tf
from keras import layers

WIDTH = 32


def he_init(shape, seed):
    """He starting weights for a ReLU layer.

    shape is (inputs, outputs). Return a float32 NumPy array of that shape: normal
    draws with mean 0 and variance 2 / inputs, from np.random.default_rng(seed).
    """
    raise NotImplementedError("draw he_init weights")


class LayerNorm(layers.Layer):
    """Layer norm over the last axis, for rows of `width` features.

    Subtract each row's mean, divide by the root of (its variance + eps), with the
    variance divided by `width`. Then multiply by the learned `self.scale` (starts
    at 1) and add the learned `self.shift` (starts at 0), one of each per feature.
    """

    def __init__(self, width, eps=1e-5):
        super().__init__()
        raise NotImplementedError("write LayerNorm.__init__")

    def call(self, x):
        raise NotImplementedError("write LayerNorm.call")


def linear(weights):
    """Supplied: a layer with the given (inputs, outputs) weights and zero biases."""
    layer = layers.Dense(weights.shape[1])
    layer.build((None, weights.shape[0]))
    layer.kernel.assign(weights)  # Dense stores (in, out), as we do
    return layer


class ResidualBlock(layers.Layer):
    """x + F(x), where F is: self.norm, self.first, ReLU, self.last.

    self.norm is your LayerNorm. self.first starts with he_init weights (use `seed`).
    self.last starts with all weights and biases at zero, so that a fresh block
    returns its input unchanged. Nothing comes after the addition.
    """

    def __init__(self, width, seed):
        super().__init__()
        raise NotImplementedError("write ResidualBlock.__init__")

    def call(self, x):
        raise NotImplementedError("write ResidualBlock.call")


def build_deep(depth, seed=0):
    """A digit classifier that takes (n, 64) and returns (n, 10) raw scores.

    A layer from 64 to WIDTH with ReLU, then `depth` residual blocks, then a
    LayerNorm, then a layer from WIDTH to 10. The first and last layer start with
    he_init weights. Give every layer its own seed, counted up from `seed`.
    """
    raise NotImplementedError("stack the layers that build_deep describes")


def build_plain(depth, seed=0):
    """Supplied, and broken on purpose: no skips, and weights of spread 0.02."""
    rng = np.random.default_rng(seed)

    def poor(n_in, n_out):
        return (rng.standard_normal((n_in, n_out)) * 0.02).astype("float32")

    stack = [keras.Input((64,)), linear(poor(64, WIDTH)), layers.ReLU()]
    for _ in range(depth):
        stack += [linear(poor(WIDTH, WIDTH)), layers.ReLU()]
    return keras.Sequential([*stack, linear(poor(WIDTH, 10))])
