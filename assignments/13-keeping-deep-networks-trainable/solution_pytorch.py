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
    draws = np.random.default_rng(seed).standard_normal(shape)
    return (draws * np.sqrt(2 / shape[0])).astype("float32")


class LayerNorm(nn.Module):
    """Layer norm over the last axis, for rows of `width` features.

    Subtract each row's mean, divide by the root of (its variance + eps), with the
    variance divided by `width`. Then multiply by the learned `self.scale` (starts
    at 1) and add the learned `self.shift` (starts at 0), one of each per feature.
    """

    def __init__(self, width, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(width))
        self.shift = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, correction=0)
        return (x - mean) / torch.sqrt(var + self.eps) * self.scale + self.shift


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
        self.norm = LayerNorm(width)
        self.first = linear(he_init((width, width), seed))
        self.last = linear(np.zeros((width, width), "float32"))

    def forward(self, x):
        return x + self.last(torch.relu(self.first(self.norm(x))))


def build_deep(depth, seed=0):
    """A digit classifier that takes (n, 64) and returns (n, 10) raw scores.

    A layer from 64 to WIDTH with ReLU, then `depth` residual blocks, then a
    LayerNorm, then a layer from WIDTH to 10. The first and last layer start with
    he_init weights. Give every layer its own seed, counted up from `seed`.
    """
    return nn.Sequential(
        linear(he_init((64, WIDTH), seed)),
        nn.ReLU(),
        *[ResidualBlock(WIDTH, seed + 1 + i) for i in range(depth)],
        LayerNorm(WIDTH),
        linear(he_init((WIDTH, 10), seed + depth + 1)),
    )


def build_plain(depth, seed=0):
    """Supplied, and broken on purpose: no skips, and weights of spread 0.02."""
    rng = np.random.default_rng(seed)

    def poor(n_in, n_out):
        return (rng.standard_normal((n_in, n_out)) * 0.02).astype("float32")

    layers = [linear(poor(64, WIDTH)), nn.ReLU()]
    for _ in range(depth):
        layers += [linear(poor(WIDTH, WIDTH)), nn.ReLU()]
    return nn.Sequential(*layers, linear(poor(WIDTH, 10)))
