"""A softmax classifier by hand, in PyTorch: a finished answer.

Try the starter first. Yours may look different and still be right.
"""

import torch

BATCH = 16  # rows for each step


def log_softmax(z):
    """The logarithm of the softmax of every row of `z`, which has shape (n, classes).

    It has to stay finite for scores of plus and minus 1,000, so never take the
    logarithm of a probability that may have been rounded to 0.
    """
    lifted = z - z.max(dim=1, keepdim=True).values
    return lifted - torch.log(torch.exp(lifted).sum(dim=1, keepdim=True))


def cross_entropy(z, y):
    """The average over all rows of minus the log-probability of the true class.

    `y` holds class numbers from 0, with shape (n,). Returns a single number (a tensor
    without any axis).
    """
    return -log_softmax(z)[torch.arange(len(y)), y].mean()


def grad_wrt_logits(z, y):
    """The slope of `cross_entropy(z, y)` for every score, in the shape of `z`.

    Use your own formula. The loss is an average over n rows, so n is part of it.
    """
    probs = torch.exp(log_softmax(z))
    one_hot = torch.eye(z.shape[1])[y]
    return (probs - one_hot) / len(y)


def train_classifier(X, y, classes, lr, epochs, seed):
    """Fit one softmax layer with mini-batches of BATCH rows, starting at zero weights.

    Returns (W, b, losses):
    - W has shape (inputs, classes), b has shape (classes,), and the scores are
      X @ W + b.
    - losses: the cross-entropy over all rows at the start and after every epoch.

    Every epoch goes through all rows once, in a new random order. The same seed gives
    the same result. Take the slopes from `grad_wrt_logits`, once for each batch.
    """
    chance = torch.Generator().manual_seed(seed)
    W, b = torch.zeros(X.shape[1], classes), torch.zeros(classes)
    losses = [cross_entropy(X @ W + b, y).item()]
    for epoch in range(epochs):
        for rows in torch.randperm(len(y), generator=chance).split(BATCH):
            slope_z = grad_wrt_logits(X[rows] @ W + b, y[rows])
            W = W - lr * X[rows].T @ slope_z
            b = b - lr * slope_z.sum(dim=0)
        losses.append(cross_entropy(X @ W + b, y).item())
    return W, b, losses
