"""Tests for "Forecast demand without seeing the future", PyTorch and TensorFlow."""

import numpy as np
import pytest

SPLIT = 584  # int(730 * 0.8)
LATER = np.arange(SPLIT, 730)


def make_series(seed=0, days=730):
    """The same series as in the starter file."""
    rng = np.random.default_rng(seed)
    week = np.array([0, -3, -2, 0, 4, 12, 9])
    t = np.arange(days)
    events = (rng.random(days) < 0.08).astype(float)
    sold = 30 + week[t % 7] + 0.02 * t + 15 * events + rng.normal(0, 1.5, days)
    return np.stack([sold, events], axis=1)


def test_windows_by_hand(impl):
    """Days 0 to 5, windows of 3, the next 2 as target:
    [0 1 2] -> [3 4] and [1 2 3] -> [4 5]. That is 6 - 3 - 2 + 1 = 2 windows."""
    X, y = impl.make_windows(np.arange(6), 3, 2)
    assert np.array_equal(X, [[0, 1, 2], [1, 2, 3]]), f"Wrong inputs: {X}"
    assert np.array_equal(y, [[3, 4], [4, 5]]), (
        f"A target starts right after its input and never overlaps it. Got {y}."
    )


def test_no_window_sees_the_future(impl):
    series = np.stack([np.arange(40), np.arange(40)], axis=1)
    X, y = impl.make_windows(series, 7, 3)
    assert len(X) == len(y) == 31, f"40 - 7 - 3 + 1 = 31 windows. Got {len(X)}."
    assert X.shape == (31, 7, 2) and y.shape == (31, 3, 2), "Keep every column."
    assert (X[:, :, 0].max(axis=1) < y[:, :, 0].min(axis=1)).all(), (
        "Every day of an input has to lie before every day of its target."
    )
    assert np.array_equal(y[-1, -1], [39, 39]), "The last target ends on the last day."


def test_time_split(impl):
    earlier, later = impl.time_split(np.arange(10), 0.75)
    assert np.array_equal(earlier, np.arange(7)), (
        f"The first int(10 * 0.75) = 7 days, in order and unshuffled. Got {earlier}."
    )
    assert np.array_equal(later, [7, 8, 9]), f"The rest is later. Got {later}."


@pytest.fixture
def layer(request):
    """A library GRU with random weights: what it holds, and what it computes."""
    rng = np.random.default_rng(5)
    X = rng.normal(size=(4, 6, 3)).astype("float32")
    if request.config.getoption("framework") == "pytorch":
        import torch

        torch.manual_seed(3)
        gru = torch.nn.GRU(3, 5, batch_first=True)
        with torch.no_grad():  # large weights and biases, so that no mistake hides
            for w in gru.parameters():
                w.uniform_(-1.5, 1.5)
            want = gru(torch.from_numpy(X))[0].numpy()
        weights = tuple(w.detach() for w in gru.parameters())
        return torch.from_numpy(X), torch.zeros(4, 5), weights, want
    import keras
    import tensorflow as tf

    keras.utils.set_random_seed(3)
    gru = keras.layers.GRU(5, return_sequences=True)
    gru.build((None, 6, 3))
    for w in gru.weights:
        w.assign(rng.uniform(-1.5, 1.5, w.shape).astype("float32"))
    want = gru(X).numpy()
    weights = tuple(tf.convert_to_tensor(w) for w in gru.weights)
    return tf.constant(X), tf.zeros((4, 5)), weights, want


def test_cell_matches_the_library(impl, layer):
    X, state, weights, want = layer
    for t in range(6):
        state = impl.gru_cell(X[:, t], state, weights)
        assert np.allclose(np.asarray(state), want[:, t], atol=1e-5), (
            f"Position {t} differs from the library's GRU. Check the order of the "
            "three blocks, which part r multiplies, and whether z keeps or replaces."
        )


@pytest.fixture(scope="module")
def trained(impl):
    series = make_series()
    return series, impl.train_forecaster(series, seed=0)


def test_beats_last_week(trained):
    series, forecast = trained
    pred = np.asarray(forecast(series, LATER))
    assert pred.shape == LATER.shape, f"One number for each day. Got {pred.shape}."
    mine = np.abs(pred - series[LATER, 0]).mean()
    naive = np.abs(series[LATER - 7, 0] - series[LATER, 0]).mean()
    assert mine < 0.85 * naive, (
        f"Mean absolute error {mine:.2f}, same day last week {naive:.2f}. You need "
        "15% less. Predict the change, and give the model the event flags."
    )


def test_forecast_does_not_read_the_future(trained):
    series, forecast = trained
    for day in (600, 650):
        changed = series.copy()
        changed[day, 0] += 500
        changed[day + 1 :] += 500
        before = np.asarray(forecast(series, np.array([day])))
        after = np.asarray(forecast(changed, np.array([day])))
        assert np.allclose(before, after, atol=1e-3), (
            f"The forecast for day {day} changed when the sales of that day or later "
            "days changed. It may only read the rows before it, and its event flag."
        )


def test_later_days_do_not_shape_the_model(impl, trained):
    series, forecast = trained
    changed = series.copy()
    changed[SPLIT:, 0] = 5 * changed[SPLIT:, 0] + 100
    other = impl.train_forecaster(changed, seed=0)
    days = np.arange(100, 130)
    assert np.allclose(forecast(series, days), other(series, days), atol=1e-2), (
        "The later 20% changed the model. Split by time before you work out a mean or "
        "a spread, and train on the earlier days only."
    )
