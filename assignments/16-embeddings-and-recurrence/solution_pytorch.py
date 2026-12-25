"""Forecast demand without seeing the future (PyTorch).

A mountain hut wants to know how many bowls of soup to cook tomorrow. The series is made
up: one row per day, column 0 the bowls sold, column 1 a flag that is 1 on the day of an
event. Events are planned long ahead, so the flag of tomorrow is known today.
"""

import numpy as np
import torch
from torch import nn


def make_series(seed=0, days=730):
    """Given: a weekly pattern, a slow trend, events and noise. Shape (days, 2)."""
    rng = np.random.default_rng(seed)
    week = np.array([0, -3, -2, 0, 4, 12, 9])
    t = np.arange(days)
    events = (rng.random(days) < 0.08).astype(float)
    sold = 30 + week[t % 7] + 0.02 * t + 15 * events + rng.normal(0, 1.5, days)
    return np.stack([sold, events], axis=1)


def make_windows(series, length, horizon):
    """Cut a series into inputs and targets, in the order of time.

    `series` has time as its first axis. Window i has the input series[i : i + length]
    and the target series[i + length : i + length + horizon]. Returns (X, y), with every
    window that fits completely and no other: len(series) - length - horizon + 1.
    """
    starts = range(len(series) - length - horizon + 1)
    X = np.stack([series[i : i + length] for i in starts])
    y = np.stack([series[i + length : i + length + horizon] for i in starts])
    return X, y


def time_split(series, fraction):
    """Returns (earlier, later). The first int(len(series) * fraction) rows are earlier.

    Nothing is shuffled.
    """
    cut = int(len(series) * fraction)
    return series[:cut], series[cut:]


def gru_cell(x, state, weights):
    """One GRU step from matrix products, as nn.GRU computes it.

    x is (batch, inputs), state is (batch, units). `weights` is what one nn.GRU layer
    holds: (weight_ih_l0, weight_hh_l0, bias_ih_l0, bias_hh_l0), with shapes
    (3 units, inputs), (3 units, units), (3 units,) and (3 units,). Each holds three
    blocks, one after another: reset r, update z, proposal n. Returns the new state.

        r = sigmoid(x W_ir + b_ir + state W_hr + b_hr)
        z = sigmoid(x W_iz + b_iz + state W_hz + b_hz)
        n = tanh(x W_in + b_in + r * (state W_hn + b_hn))
        new = z * state + (1 - z) * n
    """
    weight_ih, weight_hh, bias_ih, bias_hh = weights
    from_x = (x @ weight_ih.T + bias_ih).chunk(3, dim=1)
    from_state = (state @ weight_hh.T + bias_hh).chunk(3, dim=1)
    r = torch.sigmoid(from_x[0] + from_state[0])
    z = torch.sigmoid(from_x[1] + from_state[1])
    proposal = torch.tanh(from_x[2] + r * from_state[2])
    return z * state + (1 - z) * proposal


LENGTH = 14


def features(series, t, scale):
    """The inputs for day t: one row for each of the LENGTH days that end at t.

    Each row holds the change of the day before, the event flag of the day itself and
    the flag of a week earlier.
    """
    days = np.arange(t - LENGTH + 1, t + 1)
    change = (series[days - 1, 0] - series[days - 8, 0]) / scale
    rows = [change, series[days, 1], series[days - 7, 1]]
    return np.stack(rows, axis=1).astype("float32")


def train_forecaster(series, seed=0):
    """Train a small GRU on the first 80% of the days, and return `forecast`.

    Use time_split(series, 0.8). Nothing from the later 20% may reach the model: not in
    the training windows, not in a mean and not in a spread.

    The target is the change from the same day last week: sold[t] - sold[t - 7].

    forecast(series, days) returns a NumPy array with one forecast of the bowls sold
    for each day t in `days` (every t is at least 21). For day t it may read the rows
    before t, and series[t, 1], the event flag of that day. It never reads series[t, 0]
    or anything later. The same seed has to give the same forecasts.
    """
    torch.manual_seed(seed)
    earlier, _ = time_split(series, 0.8)
    change = earlier[7:, 0] - earlier[:-7, 0]
    scale = change.std()
    days = range(LENGTH + 7, len(earlier))
    X = torch.from_numpy(np.stack([features(earlier, t, scale) for t in days]))
    y = torch.tensor([change[t - 7] / scale for t in days], dtype=torch.float32)

    gru = nn.GRU(3, 16, batch_first=True)
    head = nn.Linear(16, 1)
    params = list(gru.parameters()) + list(head.parameters())
    optimiser = torch.optim.Adam(params, lr=0.01)
    for _ in range(300):
        rows = torch.randint(len(y), (64,))
        optimiser.zero_grad()
        pred = head(gru(X[rows])[0][:, -1])[:, 0]
        nn.functional.mse_loss(pred, y[rows]).backward()
        optimiser.step()

    def forecast(series, days):
        inputs = np.stack([features(series, t, scale) for t in days])
        with torch.no_grad():
            pred = head(gru(torch.from_numpy(inputs))[0][:, -1])[:, 0].numpy()
        return series[np.asarray(days) - 7, 0] + scale * pred

    return forecast
