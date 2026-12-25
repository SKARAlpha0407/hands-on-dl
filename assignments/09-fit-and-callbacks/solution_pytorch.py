"""Build a fit with callbacks (PyTorch).

build_model(sizes): dense layers of those sizes, ReLU between them, raw scores out.

BestWeights: keeps a copy of the weights of the epoch with the lowest
logs["val_loss"] so far (only a strictly lower value counts). Attributes best and
best_epoch (from 0). on_train_end puts those weights back, also when the run was
never stopped. on_train_begin forgets everything from an earlier run.

EarlyStopper(patience, min_delta): an epoch improves when val_loss is below
best - min_delta. After `patience` epochs in a row without improvement it sets
self.model.stop_training = True and stopped_epoch to that epoch (from 0, else None).
on_train_begin forgets everything from an earlier run.

fit_model(...): plain SGD, rows in the order given (no shuffling), the last batch
may be short. Returns {"loss", "val_loss", "val_accuracy"}, one value per epoch run.
"loss" is the mean over rows of the batch losses seen while training. The two
validation values are measured after the epoch. Callbacks are called in order.
"""

import copy

import torch
from torch import nn


def build_model(sizes):
    layers = []
    for d, width in zip(sizes[:-1], sizes[1:], strict=True):
        layers += [nn.Linear(d, width), nn.ReLU()]
    return nn.Sequential(*layers[:-1])


class Callback:
    """Given. fit_model sets self.model before on_train_begin."""

    model = None

    def on_train_begin(self):
        pass

    def on_epoch_end(self, epoch, logs):
        pass

    def on_train_end(self):
        pass


class BestWeights(Callback):
    def on_train_begin(self, logs=None):
        self.best, self.best_epoch, self.weights = float("inf"), None, None

    def on_epoch_end(self, epoch, logs=None):
        if logs["val_loss"] < self.best:
            self.best, self.best_epoch = logs["val_loss"], epoch
            self.weights = copy.deepcopy(self.model.state_dict())

    def on_train_end(self, logs=None):
        if self.weights is not None:
            self.model.load_state_dict(self.weights)


class EarlyStopper(Callback):
    def __init__(self, patience, min_delta=0.0):
        super().__init__()
        self.patience, self.min_delta = patience, min_delta

    def on_train_begin(self, logs=None):
        self.best, self.waited, self.stopped_epoch = float("inf"), 0, None

    def on_epoch_end(self, epoch, logs=None):
        if logs["val_loss"] < self.best - self.min_delta:
            self.best, self.waited = logs["val_loss"], 0
            return
        self.waited += 1
        if self.waited >= self.patience:
            self.stopped_epoch = epoch
            self.model.stop_training = True


def fit_model(
    model, X_train, y_train, X_valid, y_valid, rate, epochs, batch_size=32, callbacks=()
):
    X_train = torch.as_tensor(X_train, dtype=torch.float32)
    X_valid = torch.as_tensor(X_valid, dtype=torch.float32)
    y_train = torch.as_tensor(y_train, dtype=torch.int64)
    y_valid = torch.as_tensor(y_valid, dtype=torch.int64)
    loss_fn = nn.CrossEntropyLoss()
    optimiser = torch.optim.SGD(model.parameters(), lr=rate)
    history = {"loss": [], "val_loss": [], "val_accuracy": []}
    model.stop_training = False
    for cb in callbacks:
        cb.model = model
        cb.on_train_begin()
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for first in range(0, len(y_train), batch_size):
            batch = slice(first, first + batch_size)
            optimiser.zero_grad()
            loss = loss_fn(model(X_train[batch]), y_train[batch])
            loss.backward()
            optimiser.step()
            total += loss.item() * len(y_train[batch])
        model.eval()
        with torch.no_grad():
            scores = model(X_valid)
            logs = {
                "loss": total / len(y_train),
                "val_loss": loss_fn(scores, y_valid).item(),
                "val_accuracy": (scores.argmax(1) == y_valid).float().mean().item(),
            }
        for key, value in logs.items():
            history[key].append(value)
        for cb in callbacks:
            cb.on_epoch_end(epoch, logs)
        if model.stop_training:
            break
    for cb in callbacks:
        cb.on_train_end()
    return history
