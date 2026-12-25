"""Tests for "Build a fit with callbacks". They work for PyTorch and TensorFlow."""

import numpy as np
import pytest
from sklearn.datasets import load_digits

SIZES = [64, 16, 10]


@pytest.fixture(scope="module")
def data():
    digits = load_digits()
    X = (digits.data / 16).astype("float32")
    y = digits.target.astype("int64")
    return X[:100], y[:100], X[100:160], y[100:160]  # 100 rows: a short last batch


@pytest.fixture
def fw(request):
    return request.config.getoption("framework")


def weights(fw, model):
    if fw == "tensorflow":
        return [np.array(w) for w in model.get_weights()]
    return [p.detach().numpy().copy() for p in model.parameters()]


def set_weights(fw, model, values):
    if fw == "tensorflow":
        model.set_weights(values)
        return
    import torch

    with torch.no_grad():
        for p, v in zip(model.parameters(), values, strict=True):
            p.copy_(torch.from_numpy(v))


def scores(fw, model, X):
    if fw == "tensorflow":
        return np.asarray(model(X))
    import torch

    with torch.no_grad():
        return model(torch.from_numpy(X)).numpy()


def fresh(fw, impl, seed=0):
    """A model from build_model with fixed first weights."""
    model = impl.build_model(SIZES)
    rng = np.random.default_rng(seed)
    start = [
        (rng.normal(0, 0.1, w.shape) if w.ndim == 2 else np.zeros(w.shape)).astype(
            "float32"
        )
        for w in weights(fw, model)
    ]
    set_weights(fw, model, start)
    return model


def attach(fw, callback, model):
    if fw == "tensorflow":
        callback.set_model(model)
    else:
        callback.model = model
    model.stop_training = False
    callback.on_train_begin()


def cross_entropy(S, y):
    top = S.max(1, keepdims=True)
    logs = np.log(np.exp(S - top).sum(1)) + top[:, 0]
    return float(np.mean(logs - S[np.arange(len(y)), y]))


def stop_epoch(fw, impl, losses, patience, min_delta=0.0, stopper=None):
    model = fresh(fw, impl)
    stopper = stopper or impl.EarlyStopper(patience, min_delta)
    attach(fw, stopper, model)
    for epoch, loss in enumerate(losses):
        stopper.on_epoch_end(epoch, {"val_loss": loss})
        if model.stop_training:
            assert stopper.stopped_epoch == epoch, "Set stopped_epoch when you stop."
            return epoch
    assert stopper.stopped_epoch is None, "stopped_epoch is None without a stop."
    return None


def test_model_has_the_asked_layers_and_raw_scores(fw, impl):
    model = fresh(fw, impl)
    assert sum(w.size for w in weights(fw, model)) == 64 * 16 + 16 + 16 * 10 + 10
    X = np.random.default_rng(1).normal(0, 3, (20, 64)).astype("float32")
    S = scores(fw, model, X)
    assert S.shape == (20, 10)
    assert S.min() < 0, (
        "Return raw scores: no softmax and no ReLU after the last layer."
    )
    W1, b1, W2, b2 = weights(fw, model)
    if fw == "pytorch":
        W1, W2 = W1.T, W2.T
    want = np.maximum(X @ W1 + b1, 0) @ W2 + b2
    assert np.allclose(S, want, atol=1e-4), "Put ReLU between the layers only."


# By hand, patience 2: 0.9, 0.6 improve; 0.7 is 1 without, 0.65 is 2: stop at epoch 3.
@pytest.mark.parametrize(
    "losses, patience, min_delta, want",
    [
        ([0.9, 0.6, 0.7, 0.65, 0.4], 2, 0.0, 3),
        ([5, 6, 4, 5, 3, 4], 2, 0.0, None),  # the count starts again
        ([1.0, 1.0, 1.0, 1.0], 2, 0.0, 2),  # a tie is no gain
        ([1.0, 0.95, 0.92, 0.5], 2, 0.1, 2),  # small gains do not count
        ([1.0, 0.95, 0.89, 0.85, 0.84], 2, 0.1, 4),  # gains add up against best
        ([1.0, 2.0, 2.0], 1, 0.0, 1),
    ],
)
def test_early_stopper(fw, impl, losses, patience, min_delta, want):
    assert stop_epoch(fw, impl, losses, patience, min_delta) == want


def test_early_stopper_starts_afresh(fw, impl):
    stopper = impl.EarlyStopper(2)
    assert stop_epoch(fw, impl, [0.1, 0.2, 0.3], 2, stopper=stopper) == 2
    assert stop_epoch(fw, impl, [0.9, 0.8, 0.7], 2, stopper=stopper) is None


def run_best(fw, impl, losses, keeper=None):
    """Feeds losses; during epoch i every weight equals i."""
    model = fresh(fw, impl)
    keeper = keeper or impl.BestWeights()
    attach(fw, keeper, model)
    shapes = [w.shape for w in weights(fw, model)]
    for epoch, loss in enumerate(losses):
        set_weights(fw, model, [np.full(s, epoch, "float32") for s in shapes])
        keeper.on_epoch_end(epoch, {"val_loss": loss})
    # one more update in place, so that a weight that was not copied shows up
    set_weights(fw, model, [np.full(s, 99, "float32") for s in shapes])
    keeper.on_train_end()
    return keeper, {float(v) for w in weights(fw, model) for v in np.unique(w)}


@pytest.mark.parametrize(
    "losses, best",
    [([3.0, 1.0, 2.0, 1.5], 1), ([3.0, 2.0, 1.0], 2), ([1.0, 1.0, 2.0], 0)],
)
def test_best_weights(fw, impl, losses, best):
    keeper, found = run_best(fw, impl, losses)
    assert (keeper.best, keeper.best_epoch) == (min(losses), best)
    assert found == {float(best)}, "on_train_end should put the best weights back."


def test_best_weights_starts_afresh(fw, impl):
    keeper, _ = run_best(fw, impl, [0.1, 0.2])
    keeper, found = run_best(fw, impl, [5.0, 4.0], keeper)
    assert keeper.best == 4.0 and found == {1.0}


def test_history_is_measured_over_rows(fw, impl, data):
    X, y, X_valid, y_valid = data
    model = fresh(fw, impl)
    S, S_valid = scores(fw, model, X), scores(fw, model, X_valid)
    h = impl.fit_model(model, X, y, X_valid, y_valid, rate=0.0, epochs=2)
    assert set(h) == {"loss", "val_loss", "val_accuracy"}
    assert all(len(v) == 2 for v in h.values())
    assert h["loss"][0] == pytest.approx(cross_entropy(S, y), abs=1e-5), (
        "With rate 0 the training loss is the mean over all rows. Weigh by rows."
    )
    assert h["val_loss"][1] == pytest.approx(cross_entropy(S_valid, y_valid), abs=1e-5)
    assert h["val_accuracy"][1] == pytest.approx(np.mean(S_valid.argmax(1) == y_valid))


def test_training_is_plain_sgd_in_order(fw, impl, data):
    X, y, X_valid, y_valid = data
    model = fresh(fw, impl)
    W1, b1, W2, b2 = (w.astype("float64") for w in weights(fw, model))
    if fw == "pytorch":
        W1, W2 = W1.T.copy(), W2.T.copy()
    seen = []
    for _ in range(3):
        total = 0.0
        for first in range(0, len(y), 32):
            A, t = X[first : first + 32], y[first : first + 32]
            z = A @ W1 + b1
            a = np.maximum(z, 0)
            S = a @ W2 + b2
            total += cross_entropy(S, t) * len(t)
            p = np.exp(S - S.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            p[np.arange(len(t)), t] -= 1
            p /= len(t)
            back = (p @ W2.T) * (z > 0)
            W2 -= 0.5 * a.T @ p
            b2 -= 0.5 * p.sum(0)
            W1 -= 0.5 * A.T @ back
            b1 -= 0.5 * back.sum(0)
        seen.append(total / len(y))
    h = impl.fit_model(model, X, y, X_valid, y_valid, rate=0.5, epochs=3)
    assert h["loss"] == pytest.approx(seen, abs=1e-4)
    got = weights(fw, model)[0]
    assert np.allclose(got.T if fw == "pytorch" else got, W1, atol=1e-4)


@pytest.mark.parametrize("seed", [0, 2000])
def test_callbacks_work_inside_fit(fw, impl, data, seed):
    X, y, X_valid, y_valid = data
    model = fresh(fw, impl, seed)
    stopper, keeper = impl.EarlyStopper(patience=3), impl.BestWeights()
    for _ in range(2):  # the second run must start afresh
        h = impl.fit_model(
            model, X, y, X_valid, y_valid, 0.5, 200, callbacks=[keeper, stopper]
        )
        run = len(h["val_loss"])
        assert run < 200, "The run should stop early."
        assert stopper.stopped_epoch == run - 1
        best = cross_entropy(scores(fw, model, X_valid), y_valid)
        assert best == pytest.approx(min(h["val_loss"]), abs=1e-5)
