"""Rescue a network that will not learn: PyTorch."""

import numpy as np
import torch
from torch import nn

WIDTH = 32


def he_init(shape, seed):
    """He starting weights for a ReLU layer.

    shape is (inputs, outputs). Return a float32 NumPy array of that shape: normal
    draws with mean 0 and variance 2 / inputs, from np.random.default_rng(seed).
    """
    raise NotImplementedError("draw he_init weights")


class LayerNorm(nn.Module):
    """Layer norm over the last axis, for rows of `width` features.

    Subtract each row's mean, divide by the root of (its variance + eps), with the
    variance divided by `width`. Then multiply by the learned `self.scale` (starts
    at 1) and add the learned `self.shift` (starts at 0), one of each per feature.
    """

    def __init__(self, width, eps=1e-5):
        super().__init__()
        raise NotImplementedError("write LayerNorm.__init__")

    def forward(self, x):
        raise NotImplementedError("write LayerNorm.forward")


def linear(weights):
    """Supplied: a layer with the given (inputs, outputs) weights and zero biases."""
    layer = nn.Linear(*weights.shape)
    with torch.no_grad():
        layer.weight.copy_(torch.from_numpy(weights.T))  # Linear stores (out, in)
        layer.bias.zero_()
    return layer


class ResidualBlock(nn.Module):
    """x + F(x), where F is: self.norm, self.first, ReLU, self.last.

    self.norm is your LayerNorm. self.first starts with he_init weights (use `seed`).
    self.last starts with all weights and biases at zero, so that a fresh block
    returns its input unchanged. Nothing comes after the addition.
    """

    def __init__(self, width, seed):
        super().__init__()
        raise NotImplementedError("write ResidualBlock.__init__")

    def forward(self, x):
        raise NotImplementedError("write ResidualBlock.forward")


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

    layers = [linear(poor(64, WIDTH)), nn.ReLU()]
    for _ in range(depth):
        layers += [linear(poor(WIDTH, WIDTH)), nn.ReLU()]
    return nn.Sequential(*layers, linear(poor(WIDTH, 10)))
