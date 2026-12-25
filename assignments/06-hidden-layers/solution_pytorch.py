"""A multilayer perceptron from raw matrices, in PyTorch: a finished answer.

Try the starter first. Yours may look different and still be right.
"""

import torch
import torch.nn.functional as F

SPREAD = 0.5  # of the random weights at the start
SIZES = [2, 32, 2]
RATE = 0.5
STEPS = 2000


def init_params(sizes, seed):
    """Start values for a network, as a list with one pair (W, b) for each layer.

    sizes [2, 16, 2] means 2 inputs, 16 hidden units and 2 scores. It gives two pairs:
    W (2, 16) with b (16,), then W (16, 2) with b (2,).
    - W holds random numbers around 0 with a spread of SPREAD, different in every layer.
    - b holds zeros.
    The same seed gives the same numbers, and another seed gives others.
    """
    generator = torch.Generator().manual_seed(seed)
    params = []
    for inputs, units in zip(sizes[:-1], sizes[1:]):
        W = SPREAD * torch.randn(inputs, units, generator=generator)
        params.append((W, torch.zeros(units)))
    return params


def forward(params, X):
    """The scores of the network for every row of X, with shape (n, sizes[-1]).

    A ReLU follows every layer except the last. It works for any number of layers,
    also for a single one.
    """
    values = X
    for W, b in params[:-1]:
        values = F.relu(values @ W + b)
    W, b = params[-1]
    return values @ W + b


def collapse(W1, b1, W2, b2):
    """One layer (W, b) that does the same as two layers without a ReLU between them.

    X @ W + b equals (X @ W1 + b1) @ W2 + b2 for every X.
    """
    return W1 @ W2, b1 @ W2 + b2


def count_params(sizes):
    """How many weights and biases a network with these layer sizes has, as an int."""
    return sum(inputs * units + units for inputs, units in zip(sizes[:-1], sizes[1:]))


def train_moons(X, y, seed):
    """Train a network on two classes of points, and return its params.

    X has shape (n, 2), and y holds the classes 0 and 1. The sizes, the learning rate
    and the number of steps are your choice, but finish within a few seconds. The seed
    decides the start, so the same seed gives the same network.

    The loss may come from `F.cross_entropy`, and the slopes from
    `torch.autograd.grad(loss, weights)`. The weights need `requires_grad_()` for that.
    Take the step yourself: weight minus rate times slope.
    """
    params = init_params(SIZES, seed)
    weights = [w.requires_grad_() for layer in params for w in layer]
    for step in range(STEPS):
        loss = F.cross_entropy(forward(params, X), y)
        slopes = torch.autograd.grad(loss, weights)
        with torch.no_grad():
            for w, slope in zip(weights, slopes):
                w -= RATE * slope
    return params
