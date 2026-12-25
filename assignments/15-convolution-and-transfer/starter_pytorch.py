"""Learn new classes from a few labels (PyTorch).

Pictures are NumPy arrays of shape (n, 20, 20). Models take tensors (n, 1, 20, 20).
"""

import torch
from torch import nn
from torch.nn import functional as F


def as_input(X):
    """Given. (n, 20, 20) NumPy pictures as the tensor that the models take."""
    return torch.from_numpy(X).float().unsqueeze(1)


def fit(model, X, y, epochs, rate):
    """Given. Trains every weight with Adam, in training mode, on batches of 64."""
    optimiser = torch.optim.Adam(model.parameters(), lr=rate)
    X, y = as_input(X), torch.from_numpy(y).long()
    model.train()
    for _ in range(epochs):
        for rows in torch.randperm(len(y)).split(64):
            optimiser.zero_grad()
            F.cross_entropy(model(X[rows]), y[rows]).backward()
            optimiser.step()


def predict(model, X):
    """Given. Raw scores (n, classes) as a NumPy array, in evaluation mode."""
    model.eval()
    with torch.no_grad():
        return model(as_input(X)).numpy()


def conv_output_size(n, k, padding=0, stride=1):
    """Width after a layer of size k: floor((n + 2 * padding - k) / stride) + 1."""
    raise NotImplementedError(
        "apply the formula of the docstring with whole-number division"
    )


def build_cnn(classes):
    """A new network nn.Sequential(body, head), at most 30,000 parameters.

    model[0] is the body: convolutions with batch norm, ending in global pooling
    and Flatten. model[1] is the head: one nn.Linear with `classes` raw scores.
    """
    raise NotImplementedError(
        "build the body and the head that the docstring describes"
    )


def replace_head(model, classes):
    """A new model: a copy of the body of `model` and a new head for `classes`.

    The copy keeps the trained weights and averages. `model` itself must not change,
    then or later.
    """
    raise NotImplementedError(
        "copy the body with its trained state and add a new output layer"
    )


def transfer(
    model,
    few_X,
    few_y,
    classes,
    head_epochs=80,
    head_rate=0.01,
    fine_epochs=40,
    fine_rate=0.0003,
):
    """Returns a new model for `classes`, learned from the few labels.

    1. Replace the head.
    2. Freeze the body and train only the head: Adam at head_rate, head_epochs passes.
    3. Unfreeze and train everything: Adam at fine_rate, fine_epochs passes.
    The batch-norm averages of the body must not move in either stage.
    0 epochs means that the stage is skipped. `model` itself must not change.
    """
    raise NotImplementedError(
        "replace the head, train it with the body frozen, then train everything"
    )
