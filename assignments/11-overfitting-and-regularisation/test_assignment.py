"""Tests for "Rescue a network that memorises", in PyTorch and in TensorFlow."""

import inspect

import numpy as np
import pytest
from sklearn.datasets import load_digits

# Test accuracy of the same network with no remedy at all, over several seeds, was
# between 0.80 and 0.86 in both frameworks. Your run has to average more than this.
TARGET = 0.865

PLAIN = {
    "seed": 0,
    "epochs": 100,
    "batch_size": 30,
    "rate": 0.1,
    "hidden": [256, 256],
    "dropout": 0.0,
    "decay": 0.0,
    "max_shift": 0,
}
TREATED = {**PLAIN, "dropout": 0.5, "decay": 0.01}


def splits():
    """300 training digits with 60 wrong labels, then clean validation and test."""
    digits = load_digits()
    rng = np.random.default_rng(11)
    order = rng.permutation(len(digits.target))
    X = digits.data[order].astype("float32") / 16
    y = digits.target[order].astype("int64")
    y_train = y[:300].copy()
    wrong = rng.choice(300, size=60, replace=False)
    y_train[wrong] = (y_train[wrong] + rng.integers(1, 10, size=60)) % 10
    return (X[:300], y_train), (X[1257:1527], y[1257:1527]), (X[1527:], y[1527:])


@pytest.fixture(scope="module")
def fw(request):
    return request.config.getoption("framework")


def run_dropout(fw, layer, x, training):
    if fw == "pytorch":
        import torch

        layer.train(training)
        return layer(torch.from_numpy(x)).numpy()
    return np.asarray(layer(x, training=training))


def scores_of(fw, model, X):
    if fw == "pytorch":
        import torch

        with torch.no_grad():
            return model(torch.from_numpy(X)).numpy()
    return np.asarray(model(X, training=False))


def tables(fw, model):
    if fw == "pytorch":
        return [w.detach().numpy().copy() for w in model.parameters() if w.ndim == 2]
    return [np.array(w) for w in model.get_weights() if w.ndim == 2]


def cross_entropy(scores, y):
    shifted = scores - scores.max(axis=1, keepdims=True)
    log_p = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return float(-log_p[np.arange(len(y)), y].mean())


def test_dropout_keeps_the_average(impl, fw):
    # Ones with rate 0.25: a quarter become 0, the rest 1 / 0.75 = 1.333.
    out = run_dropout(fw, impl.Dropout(0.25), np.ones((200, 100), "float32"), True)
    share = (out == 0).mean()
    assert abs(share - 0.25) < 0.02, f"A share of {share:.2f} is 0, expected 0.25."
    assert np.allclose(out[out != 0], 4 / 3), "Divide the survivors by 1 - rate."


def test_dropout_draws_a_new_mask(impl, fw):
    layer, x = impl.Dropout(0.5), np.ones((10, 100), "float32")
    first, second = (run_dropout(fw, layer, x, True) for _ in range(2))
    assert not np.array_equal(first, second), "The mask must change from call to call."


def test_dropout_in_evaluation_does_nothing(impl, fw):
    x = np.arange(12, dtype="float32").reshape(3, 4)
    out = run_dropout(fw, impl.Dropout(0.5), x, False)
    assert np.array_equal(out, x), "In evaluation mode, return x unchanged."


def test_dropout_is_your_own(impl):
    source = inspect.getsource(impl.Dropout)
    for name in ("nn.Dropout", "layers.Dropout(", "functional.dropout", "nn.dropout"):
        assert name not in source.split('"""')[-1], f"Write the mask, not {name}."


def test_penalty_value(impl, fw):
    # 1 + 4 + 9 = 14
    if fw == "pytorch":
        import torch

        params = [torch.tensor([[1.0, -2.0]]), torch.tensor([[3.0]])]
    else:
        import tensorflow as tf

        params = [tf.constant([[1.0, -2.0]]), tf.constant([[3.0]])]
    got = float(impl.l2_penalty(params))
    assert got == pytest.approx(14), f"1 + 4 + 9 is 14, you returned {got}."


def pictures(n=600):
    x = np.zeros((n, 8, 8), "float32")
    x[:] = np.arange(1, 65, dtype="float32").reshape(8, 8)  # every pixel differs
    return x.reshape(n, 64)


def moved(picture, down, right):
    big = np.zeros((24, 24), "float32")
    big[8 + down : 16 + down, 8 + right : 16 + right] = picture.reshape(8, 8)
    return big[8:16, 8:16].reshape(64)


@pytest.mark.parametrize("max_shift", [1, 2])
def test_shifts_never_wrap(impl, max_shift):
    x = pictures()
    out = impl.shift_images(x, max_shift, seed=5)
    assert out.shape == x.shape and out.dtype == np.float32, "Keep shape and float32."
    assert np.array_equal(x, pictures()), "You changed x. Return a new array."
    steps = range(-max_shift, max_shift + 1)
    allowed = {moved(x[0], d, r).tobytes() for d in steps for r in steps}
    found = {row.tobytes() for row in out}
    assert found <= allowed, "A row is no plain shift. Do pixels wrap round, as roll?"
    assert found == allowed, "Each picture needs its own move, in every direction."


def test_shifts_follow_the_seed(impl):
    x = pictures(50)
    same = impl.shift_images(x, 1, 3)
    assert np.array_equal(same, impl.shift_images(x, 1, 3)), "Same seed, same result."
    assert not np.array_equal(same, impl.shift_images(x, 1, 4)), "Use the seed."
    assert np.array_equal(impl.shift_images(x, 0, 3), x), "max_shift 0 moves nothing."


def test_each_epoch_shifts_the_originals(impl, monkeypatch):
    train, val, _ = splits()
    real, calls = impl.shift_images, []

    def spy(x, max_shift, seed):
        calls.append((np.array(x), seed))
        return real(x, max_shift, seed)

    monkeypatch.setattr(impl, "shift_images", spy)
    impl.train_regularised(train, val, {**PLAIN, "epochs": 4, "max_shift": 1})
    assert len(calls) == 4, f"Shift once in every epoch. 4 epochs, {len(calls)} calls."
    assert all(np.array_equal(x, train[0]) for x, _ in calls), (
        "Shift the original training pictures each time, not the last copy."
    )
    assert len({seed for _, seed in calls}) == 4, "Give every epoch a new seed."


def test_the_penalty_enters_the_step(impl, fw):
    # One step over all rows: the penalty adds -rate * decay * w to every weight table.
    train, val, _ = splits()
    one = {**PLAIN, "epochs": 1, "batch_size": 300, "hidden": [16]}
    start, _ = impl.train_regularised(train, val, {**one, "rate": 0.0})
    plain, _ = impl.train_regularised(train, val, one)
    decayed, _ = impl.train_regularised(train, val, {**one, "decay": 0.5})
    for w0, a, b in zip(*(tables(fw, m) for m in (start, plain, decayed))):
        assert np.allclose(b - a, -0.1 * 0.5 * w0, atol=1e-5), (
            "With decay, one step should move each weight by -rate * decay * w more. "
            "Is the penalty added, halved, and multiplied by config['decay']?"
        )


def test_best_weights_come_back(impl, fw):
    train, val, _ = splits()
    model, history = impl.train_regularised(train, val, PLAIN)
    losses = history["valid"]
    assert len(losses) == PLAIN["epochs"], "Keep one validation loss for every epoch."
    best = int(np.argmin(losses)) + 1
    assert history["best_epoch"] == best, f"The lowest loss is in epoch {best}."
    got = cross_entropy(scores_of(fw, model, val[0]), val[1])
    assert got == pytest.approx(min(losses), abs=1e-4), (
        f"The returned model has validation loss {got:.3f}, the best epoch had "
        f"{min(losses):.3f}. Copy the best weights and load them at the end."
    )


def test_dropout_is_used_and_switched_off_again(impl, fw):
    train, val, _ = splits()
    config = {**PLAIN, "epochs": 3, "dropout": 0.5}
    model, _ = impl.train_regularised(train, val, config)
    if fw == "pytorch":
        assert not model.training, "Return the model in evaluation mode."
    first, second = (scores_of(fw, model, val[0]) for _ in range(2))
    assert np.array_equal(first, second), "Evaluation must not be random."
    without, _ = impl.train_regularised(train, val, {**config, "dropout": 0.0})
    assert not np.allclose(tables(fw, model)[0], tables(fw, without)[0]), (
        "Dropout made no difference. Is training mode on during the steps?"
    )


def test_the_remedies_beat_the_memoriser(impl, fw):
    train, val, test = splits()
    accuracies = []
    for seed in (0, 1000):
        model, _ = impl.train_regularised(train, val, {**TREATED, "seed": seed})
        accuracies.append((scores_of(fw, model, test[0]).argmax(1) == test[1]).mean())
    mean = float(np.mean(accuracies))
    assert mean > TARGET, f"Average test accuracy {mean:.3f}, needed above {TARGET}."


def test_dropout_is_on_in_every_training_step(impl, fw, monkeypatch):
    if fw != "pytorch":
        return  # Keras gets the mode as an argument, which the test above covers
    train, val, _ = splits()
    real, modes = impl.Dropout.forward, []

    def spy(self, x):
        import torch

        if torch.is_grad_enabled():  # a call during a training step
            modes.append(self.training)
        return real(self, x)

    monkeypatch.setattr(impl.Dropout, "forward", spy)
    impl.train_regularised(train, val, {**PLAIN, "epochs": 3, "dropout": 0.5})
    assert modes and all(modes), "Call model.train() at the start of every epoch."
