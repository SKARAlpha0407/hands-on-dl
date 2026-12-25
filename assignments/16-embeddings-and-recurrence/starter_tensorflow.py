"""Forecast demand without seeing the future (TensorFlow).

A mountain hut wants to know how many bowls of soup to cook tomorrow. The series is made
up: one row per day, column 0 the bowls sold, column 1 a flag that is 1 on the day of an
event. Events are planned long ahead, so the flag of tomorrow is known today.
"""

import keras
import numpy as np
import tensorflow as tf
from keras import layers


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
    raise NotImplementedError("Cut the windows, and keep them in the order of time.")


def time_split(series, fraction):
    """Returns (earlier, later). The first int(len(series) * fraction) rows are earlier.

    Nothing is shuffled.
    """
    raise NotImplementedError("Cut once, at int(len(series) * fraction).")


def gru_cell(x, state, weights):
    """One GRU step from matrix products, as keras.layers.GRU computes it.

    x is (batch, inputs), state is (batch, units). `weights` is what one GRU layer
    holds: (kernel, recurrent_kernel, bias), with shapes (inputs, 3 units),
    (units, 3 units) and (2, 3 units). The three blocks lie side by side: update z,
    reset r, proposal n. Row 0 of the bias belongs to the input, row 1 to the state.
    Returns the new state.

        z = sigmoid(x W_iz + b_iz + state W_hz + b_hz)
        r = sigmoid(x W_ir + b_ir + state W_hr + b_hr)
        n = tanh(x W_in + b_in + r * (state W_hn + b_hn))
        new = z * state + (1 - z) * n
    """
    raise NotImplementedError(
        "Split each weight into its three blocks, then follow the four lines."
    )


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
    raise NotImplementedError("Split by time first. Then scale, window and train.")
