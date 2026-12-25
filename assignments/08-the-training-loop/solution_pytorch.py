"""A trainer you can trust, in PyTorch. Our answer."""

import torch
import torch.nn.functional as F
from torch import nn


class DigitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(64, 32)
        self.out = nn.Linear(32, 10)

    def forward(self, X):
        return self.out(torch.relu(self.hidden(X)))


def update(model, optimiser, rows):
    """One step with the average gradient of `rows` rows, then a clean start."""
    for w in model.parameters():
        if w.grad is not None:
            w.grad /= rows  # the pile holds a sum, and the step wants an average
    optimiser.step()
    optimiser.zero_grad()


def train_epoch(model, batches, optimiser, accumulate=1):
    model.train()
    optimiser.zero_grad()  # somebody may have left gradients behind
    total, seen = 0.0, 0
    waiting, rows = 0, 0  # batches and rows in the pile
    for X_batch, y_batch in batches:
        loss = F.cross_entropy(model(X_batch), y_batch, reduction="sum")
        loss.backward()  # adds to the pile
        total += loss.item()
        seen += len(y_batch)
        waiting, rows = waiting + 1, rows + len(y_batch)
        if waiting == accumulate:
            update(model, optimiser, rows)
            waiting, rows = 0, 0
    if waiting:  # the last group may be short
        update(model, optimiser, rows)
    return total / seen


def evaluate(model, batches):
    was_training = model.training
    model.eval()
    total, right, seen = 0.0, 0, 0
    with torch.inference_mode():
        for X_batch, y_batch in batches:
            scores = model(X_batch)
            total += F.cross_entropy(scores, y_batch, reduction="sum").item()
            right += (scores.argmax(dim=1) == y_batch).sum().item()
            seen += len(y_batch)
    model.train(was_training)
    return total / seen, right / seen
