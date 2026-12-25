"""Rescue a network that memorises, in PyTorch.

Write the four pieces that have a TODO. Images are float32 NumPy arrays (rows, 64) with
values 0 to 1, each row an 8 x 8 picture. Labels are int64 (rows,). `build_model` is
given: it makes a network with your Dropout layer and returns raw scores.

config is a dict with the keys seed, epochs, batch_size, rate, hidden, dropout, decay
and max_shift.
"""

import numpy as np
import torch
from torch import nn


class Dropout(nn.Module):
    """In training, set each value to 0 with probability `rate` and divide the
    survivors by 1 - rate. In evaluation, return x unchanged. Draw a new mask on every
    call. Do not use the library's own dropout.
    """

    def __init__(self, rate):
        super().__init__()
        self.rate = rate

    def forward(self, x):
        if not self.training:  # set by model.train() and model.eval()
            return x
        keep = torch.rand_like(x) >= self.rate
        return x * keep / (1 - self.rate)


def build_model(hidden, rate):
    layers, d = [], 64
    for width in hidden:
        layers += [nn.Linear(d, width), nn.ReLU(), Dropout(rate)]
        d = width
    return nn.Sequential(*layers, nn.Linear(d, 10))  # raw scores


def l2_penalty(params):
    """The sum of all squared values in a list of weight tables, as one tensor that
    gradients can flow through. No factor in front: the caller adds it.
    """
    return sum((w**2).sum() for w in params)


def shift_images(x, max_shift, seed):
    """Move every picture by its own random whole number of pixels, from -max_shift to
    max_shift, down and to the right. Blank pixels (0) come in: nothing wraps round to
    the other side. The same seed gives the same result, another seed another one.
    Return a new float32 array (rows, 64) and leave x as it was.
    """
    rng = np.random.default_rng(seed)
    padded = np.pad(
        x.reshape(-1, 8, 8), ((0, 0), (max_shift, max_shift), (max_shift, max_shift))
    )
    moves = rng.integers(-max_shift, max_shift + 1, (len(x), 2))
    out = [
        p[max_shift - d : max_shift - d + 8, max_shift - r : max_shift - r + 8]
        for p, (d, r) in zip(padded, moves)
    ]
    return np.stack(out).reshape(len(x), 64).astype("float32")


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
    (X, y), (X_val, y_val) = train, val
    torch.manual_seed(config["seed"])
    rng = np.random.default_rng(config["seed"])
    model = build_model(config["hidden"], config["dropout"])
    weights = [w for w in model.parameters() if w.ndim == 2]
    optimiser = torch.optim.SGD(model.parameters(), lr=config["rate"])
    y_t, X_val_t, y_val_t = map(torch.tensor, (y, X_val, y_val))
    history = {"valid": [], "best_epoch": 0}
    for epoch in range(config["epochs"]):
        order = rng.permutation(len(y))
        X_epoch = X
        if config["max_shift"] > 0:
            X_epoch = shift_images(X, config["max_shift"], int(rng.integers(1 << 30)))
        X_t = torch.tensor(X_epoch)
        model.train()
        for start in range(0, len(y), config["batch_size"]):
            rows = order[start : start + config["batch_size"]]
            optimiser.zero_grad()
            loss = nn.functional.cross_entropy(model(X_t[rows]), y_t[rows])
            loss = loss + config["decay"] / 2 * l2_penalty(weights)
            loss.backward()
            optimiser.step()
        model.eval()
        with torch.no_grad():
            value = nn.functional.cross_entropy(model(X_val_t), y_val_t).item()
        history["valid"].append(value)
        if value == min(history["valid"]):
            best = {k: v.clone() for k, v in model.state_dict().items()}
            history["best_epoch"] = epoch + 1
    model.load_state_dict(best)
    return model, history
