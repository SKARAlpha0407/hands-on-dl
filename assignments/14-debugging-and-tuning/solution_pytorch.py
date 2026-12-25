"""An automatic run doctor: five checks that look at a model before you train it.

Every function gets a `model` from `build_model` and a `batch`, a pair `(X, y)` of
NumPy arrays. No function may change the model it is given: work on a copy.
"""

import copy

import numpy as np
import torch
from torch import nn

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
    net = nn.Sequential(
        nn.Linear(W1.shape[0], W1.shape[1]), nn.ReLU(), nn.Linear(*W2.shape)
    )
    with torch.no_grad():
        for layer, W in ((net[0], W1), (net[2], W2)):
            layer.weight.copy_(torch.from_numpy(W.T))
            layer.bias.zero_()
    if softmax:
        net.append(nn.Softmax(dim=1))
    net[0].requires_grad_(not freeze)
    return net


def get_weights(model):
    """Given. Every weight and bias as NumPy arrays."""
    return [p.detach().numpy().copy() for p in model.parameters()]


def loss_of(model, X, y):
    scores = model(torch.from_numpy(X))
    return nn.functional.cross_entropy(scores, torch.from_numpy(y))


def sgd(model, batch, rate, steps):
    """A trained copy."""
    model = copy.deepcopy(model)
    optimiser = torch.optim.SGD(model.parameters(), lr=rate)
    for step in range(steps):
        optimiser.zero_grad()
        loss_of(model, *batch).backward()
        optimiser.step()
    return model


def check_first_loss(model, batch, classes):
    """True if the loss of this batch is less than 1 away from ln(classes).

    The model's output counts as raw scores, whatever its last layer is.
    """
    with torch.inference_mode():
        loss = loss_of(model, *batch).item()
    return bool(abs(loss - np.log(classes)) < 1)


def can_overfit(model, batch):
    """True if a copy of the model learns this batch by heart.

    Take 600 steps of plain SGD at rate 0.1 on the whole batch. True if the loss on
    the batch is then below 0.1.
    """
    trained = sgd(model, batch, 0.1, 600)
    with torch.inference_mode():
        return loss_of(trained, *batch).item() < 0.1


def update_ratios(model, batch, rate=0.1):
    """One number for each table of weights (not the biases), first layer first.

    Take one step of plain SGD at `rate` on a copy. The number is the length of the
    change of the table divided by the length of the table before the step.
    A frozen table gives exactly 0.
    """
    after = sgd(model, batch, rate, 1)
    return [
        float((b.weight - a.weight).detach().norm() / a.weight.detach().norm())
        for a, b in zip(model, after)
        if isinstance(a, nn.Linear)
    ]


def dead_unit_share(model, batch):
    """Share of hidden units that give 0 for every row of the batch."""
    with torch.inference_mode():
        hidden = model[:2](torch.from_numpy(batch[0]))
    return float((hidden == 0).all(0).float().mean())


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
    X, y = batch
    classes, reference = config["classes"], config["reference"]
    rows = X / np.linalg.norm(X, axis=1, keepdims=True)
    pictures = reference / np.linalg.norm(reference, axis=1, keepdims=True)
    if np.mean((rows @ pictures.T).argmax(1) == y) < 0.5:
        return "wrong-labels"
    if not check_first_loss(model, batch, classes):
        return "unscaled-inputs"
    ratios = update_ratios(model, batch, config["rate"])
    if min(ratios) == 0:
        return "frozen-layer"
    if max(ratios) > 0.1:
        return "rate-too-high"
    if not can_overfit(model, batch):
        return "output-softmax"
    return "healthy"
