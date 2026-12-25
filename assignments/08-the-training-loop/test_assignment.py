"""Tests for "A trainer you can trust". They work for PyTorch and for TensorFlow."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.datasets import load_digits


@pytest.fixture(scope="module")
def tools(request):
    """The chosen framework: tensors, small models, and a way to read weights."""
    if request.config.getoption("framework") == "pytorch":
        return pytorch_tools()
    return tensorflow_tools()


def pytorch_tools():
    import copy

    import torch
    from torch import nn

    class Spy(nn.Module):
        """Writes down how it was called, and passes its input on."""

        def __init__(self):
            super().__init__()
            self.modes, self.recording = [], []

        def forward(self, X):
            self.modes.append(self.training)
            self.recording.append(torch.is_grad_enabled())
            return X

    def linear(W, b):
        spy, layer = Spy(), nn.Linear(len(W), len(b))
        with torch.no_grad():
            layer.weight.copy_(torch.tensor(np.transpose(W), dtype=torch.float32))
            layer.bias.copy_(torch.tensor(b, dtype=torch.float32))
        return nn.Sequential(spy, layer), spy

    def leave_old_gradients(model):
        for w in model.parameters():
            w.grad = torch.full_like(w, 5.0)

    return SimpleNamespace(
        seed=torch.manual_seed,
        batch=lambda X, y: (
            torch.tensor(np.asarray(X), dtype=torch.float32),
            torch.tensor(np.asarray(y), dtype=torch.int64),
        ),
        build=lambda net: net(),
        twin=copy.deepcopy,
        sgd=lambda model, rate: torch.optim.SGD(model.parameters(), lr=rate),
        weights=lambda model: [w.detach().numpy().copy() for w in model.parameters()],
        scores=lambda model, X: model(torch.tensor(X)).detach().numpy(),
        linear=linear,
        leave_old_gradients=leave_old_gradients,
    )


def tensorflow_tools():
    import keras
    import tensorflow as tf

    class Spy(keras.layers.Layer):
        """Writes down how it was called, and passes its input on."""

        def __init__(self):
            super().__init__()
            self.modes, self.recording = [], []

        def call(self, X, training=None):
            self.modes.append(training)
            self.recording.append(False)  # recording is the business of a tape
            return X

    def linear(W, b):
        spy, layer = Spy(), keras.layers.Dense(len(b))
        model = keras.Sequential([spy, layer])
        model(np.zeros((1, len(W)), "float32"))
        layer.set_weights([np.array(W, "float32"), np.array(b, "float32")])
        spy.modes.clear()
        return model, spy

    def build(net):
        model = net()
        model(np.zeros((1, 64), "float32"))
        return model

    def twin(model):
        copy = build(type(model))
        copy.set_weights(model.get_weights())
        return copy

    return SimpleNamespace(
        seed=keras.utils.set_random_seed,
        batch=lambda X, y: (
            tf.constant(np.asarray(X), dtype=tf.float32),
            tf.constant(np.asarray(y), dtype=tf.int64),
        ),
        build=build,
        twin=twin,
        sgd=lambda model, rate: keras.optimizers.SGD(rate),
        weights=lambda model: [w.numpy().copy() for w in model.trainable_variables],
        scores=lambda model, X: np.asarray(model(X)),
        linear=linear,
        leave_old_gradients=lambda model: None,  # a tape leaves nothing behind
    )


@pytest.fixture(scope="module")
def digits():
    """The digits of the lesson: 1,257 pictures to train on and 540 held out."""
    X, y = load_digits(return_X_y=True)
    order = np.random.default_rng(8).permutation(len(y))
    X, y = X[order].astype("float32") / 16, y[order]
    return X[:1257], y[:1257], X[1257:], y[1257:]


def cut(tools, X, y, *sizes):
    """Batches of the given sizes, in order."""
    ends = np.cumsum(sizes)
    return [tools.batch(X[e - n : e], y[e - n : e]) for n, e in zip(sizes, ends)]


def largest_gap(ours, theirs):
    return max(float(np.abs(a - b).max()) for a, b in zip(ours, theirs, strict=True))


# --- DigitNet ------------------------------------------------------------------------


def test_the_model_has_the_right_shape(impl, tools, digits):
    model = tools.build(impl.DigitNet)
    sizes = [w.size for w in tools.weights(model)]
    assert sum(sizes) == 2410, (
        f"The model should have 2,410 parameters, and it has {sum(sizes):,}. Keep both "
        "layers in self, or the framework cannot see their weights."
    )
    scores = tools.scores(model, digits[0][:7])
    assert scores.shape == (7, 10), (
        f"7 pictures should give (7, 10), not {scores.shape}."
    )


def test_the_model_returns_raw_scores(impl, tools, digits):
    tools.seed(0)
    scores = tools.scores(tools.build(impl.DigitNet), digits[0][:50])
    assert not np.allclose(scores.sum(axis=1), 1, atol=1e-3), (
        "The rows add up to 1, so the model has a softmax. Leave that to the loss."
    )
    assert scores.min() < 0, "Raw scores can be negative. Is there a ReLU at the end?"


def test_the_model_has_a_bend(impl, tools, digits):
    # A model without ReLU is a straight line: what +X adds, -X takes away again.
    tools.seed(0)
    model, X = tools.build(impl.DigitNet), digits[0][:20]
    middle = tools.scores(model, 0 * X)
    bend = tools.scores(model, X) + tools.scores(model, -X) - 2 * middle
    assert np.abs(bend).max() > 1e-3, "Two layers without ReLU between them are one."


# --- train_epoch ---------------------------------------------------------------------


def test_one_step_matches_the_sum_by_hand(impl, tools):
    # One row [1, 2] with label 0, two classes, all weights 0. Both probabilities are
    # 0.5, so the slopes for the scores are -0.5 and +0.5. Times the inputs, they are
    # -0.5 and 0.5 for the first input, and -1 and 1 for the second. The rate is 1.
    model, _ = tools.linear([[0, 0], [0, 0]], [0, 0])
    batches = [tools.batch([[1.0, 2.0]], [0])]
    loss = impl.train_epoch(model, batches, tools.sgd(model, 1.0))
    assert loss is not None, "train_epoch should return the average loss."
    assert math.isclose(loss, math.log(2), abs_tol=1e-5), (
        f"With two equal scores the loss is ln(2) = 0.693, and you return {loss:.3f}."
    )
    W, b = tools.weights(model)
    W = np.array(sorted(np.ravel(W)))
    assert np.allclose(W, [-1, -0.5, 0.5, 1], atol=1e-5), (
        f"The weights should be -1, -0.5, 0.5 and 1 in some order, not {W}."
    )
    assert np.allclose(b, [0.5, -0.5], atol=1e-5), f"The biases should not be {b}."


def test_every_step_starts_fresh(impl, tools):
    # The same five steps in NumPy. The slope for the scores is probabilities - truth.
    rng = np.random.default_rng(8)
    W, b = np.zeros((2, 2)), np.zeros(2)
    model, _ = tools.linear(W, b)
    pairs = [(rng.normal(size=(4, 2)), rng.integers(0, 2, size=4)) for _ in range(5)]
    for X, y in pairs:
        powers = np.exp(X @ W + b)
        miss = (powers / powers.sum(axis=1, keepdims=True) - np.eye(2)[y]) / len(y)
        W, b = W - 0.5 * X.T @ miss, b - 0.5 * miss.sum(axis=0)
    batches = [tools.batch(X, y) for X, y in pairs]
    impl.train_epoch(model, batches, tools.sgd(model, 0.5))
    ours = max(tools.weights(model), key=np.size)
    gap = min(np.abs(ours - W).max(), np.abs(ours - W.T).max())
    assert gap < 1e-4, (
        "Five steps end at the wrong weights. If the first step is right, the later "
        "ones may still hold the gradients of the steps before. Clear after each step."
    )


def test_accumulated_batches_equal_one_large_batch(impl, tools, digits):
    X, y, *_ = digits
    tools.seed(0)
    whole = tools.build(impl.DigitNet)
    parts, before = tools.twin(whole), tools.weights(whole)
    impl.train_epoch(whole, cut(tools, X, y, 64), tools.sgd(whole, 0.5), 1)
    impl.train_epoch(parts, cut(tools, X, y, 16, 16, 16, 16), tools.sgd(parts, 0.5), 4)
    step = largest_gap(tools.weights(whole), before)
    gap = largest_gap(tools.weights(parts), tools.weights(whole))
    assert step > 1e-3, "One batch of 64 did not move the weights at all."
    assert gap < 1e-3 * step, (
        "Four batches of 16 should move the weights like one batch of 64. Take one "
        "step after four batches, with the average over their 64 rows and not "
        "the sum of four averages."
    )


def test_a_group_may_hold_a_short_batch(impl, tools, digits):
    X, y, *_ = digits
    tools.seed(1)
    whole = tools.build(impl.DigitNet)
    parts = tools.twin(whole)
    impl.train_epoch(whole, cut(tools, X, y, 36), tools.sgd(whole, 0.5), 1)
    impl.train_epoch(parts, cut(tools, X, y, 16, 16, 4), tools.sgd(parts, 0.5), 3)
    gap = largest_gap(tools.weights(parts), tools.weights(whole))
    assert gap < 1e-5, (
        "Batches of 16, 16 and 4 rows should move the weights like one batch of 36. "
        "Each row counts the same, so a batch of 4 counts for less than one of 16."
    )


def test_the_last_group_may_be_short(impl, tools, digits):
    X, y, *_ = digits
    tools.seed(2)
    whole = tools.build(impl.DigitNet)
    parts = tools.twin(whole)
    impl.train_epoch(whole, cut(tools, X, y, 64, 32), tools.sgd(whole, 0.5), 1)
    sixes = cut(tools, X, y, *[16] * 6)
    impl.train_epoch(parts, sixes, tools.sgd(parts, 0.5), 4)
    gap = largest_gap(tools.weights(parts), tools.weights(whole))
    assert gap < 1e-5, (
        "Six batches with accumulate=4 make a group of four and a group of two. The "
        "second group needs its own step, with the average over its own 32 rows."
    )


def test_old_gradients_play_no_part(impl, tools, digits):
    X, y, *_ = digits
    tools.seed(3)
    clean = tools.build(impl.DigitNet)
    dirty = tools.twin(clean)
    tools.leave_old_gradients(dirty)
    for model in (clean, dirty):
        impl.train_epoch(model, cut(tools, X, y, 32, 32), tools.sgd(model, 0.1), 1)
    assert largest_gap(tools.weights(clean), tools.weights(dirty)) < 1e-6, (
        "Gradients from before the call changed the result. Clear them first."
    )


def test_the_training_loss_counts_every_row_once(impl, tools):
    # With a rate of 0 nothing moves. The scores are the inputs, (0, 0) or (3, 0), and
    # the label is 1. So a row costs ln(2) = 0.693 or ln(1 + e^3) = 3.049. Four rows of
    # the first kind and one of the second: (4 x 0.693 + 3.049) / 5 = 1.164.
    model, _ = tools.linear([[1, 0], [0, 1]], [0, 0])
    batches = [tools.batch([[0, 0]] * 4, [1] * 4), tools.batch([[3, 0]], [1])]
    for accumulate in (1, 2):
        loss = impl.train_epoch(model, batches, tools.sgd(model, 0.0), accumulate)
        assert not math.isclose(loss, 1.871, abs_tol=0.01), (
            "This is the average of the two batch averages, 1.871. Four rows and one "
            "row got the same say. Weight each batch by its number of rows."
        )
        assert math.isclose(loss, 1.164, abs_tol=0.001), (
            f"The average loss of the five rows is 1.164, and you return {loss:.3f}."
        )


def test_one_epoch_changes_every_table(impl, tools, digits):
    # Not every single weight: a pixel that is blank in all pictures moves nothing.
    X, y, *_ = digits
    tools.seed(4)
    model = tools.build(impl.DigitNet)
    before = tools.weights(model)
    impl.train_epoch(model, cut(tools, X, y, *[32] * 39, 9), tools.sgd(model, 0.1))
    for old, new in zip(before, tools.weights(model), strict=True):
        assert not np.array_equal(old, new), (
            f"The weights of shape {old.shape} did not move in a whole epoch."
        )


# --- evaluate ------------------------------------------------------------------------


def test_evaluation_counts_every_row_once(impl, tools):
    # The same rows as above. The label is 1 everywhere, except in the last batch.
    model, _ = tools.linear([[1, 0], [0, 1]], [0, 0])
    batches = [tools.batch([[0, 1]] * 4, [1] * 4), tools.batch([[3, 0]], [1])]
    loss, accuracy = impl.evaluate(model, batches)
    assert not math.isclose(accuracy, 0.5, abs_tol=1e-6), (
        "Four right answers out of five are 0.8. You averaged 1.0 and 0.0, the scores "
        "of the two batches, although one batch has four rows and the other has one."
    )
    assert math.isclose(accuracy, 0.8, abs_tol=1e-6), (
        f"Four right answers out of five are 0.8, and you return {accuracy:.3f}."
    )
    # ln(1 + e^-1) = 0.3133 four times, and 3.0486 once: 4.3017 / 5 = 0.8603.
    assert math.isclose(loss, 0.8603, abs_tol=0.001), (
        f"The average loss of the five rows is 0.860, and you return {loss:.3f}."
    )


def test_evaluation_changes_no_weight(impl, tools, digits):
    X, y, *_ = digits
    tools.seed(5)
    model = tools.build(impl.DigitNet)
    before = tools.weights(model)
    impl.evaluate(model, cut(tools, X, y, 100, 100, 7))
    assert largest_gap(before, tools.weights(model)) == 0, "Evaluation moved a weight."


def test_each_function_sets_its_mode(impl, tools):
    model, spy = tools.linear([[1, 0], [0, 1]], [0, 0])
    batches = [tools.batch([[0, 1]] * 4, [1] * 4)] * 2
    impl.evaluate(model, batches)
    assert not any(spy.modes), "The model was in training mode during evaluate."
    assert not any(spy.recording), (
        "PyTorch was recording during evaluate. Use torch.inference_mode()."
    )
    spy.modes.clear()
    if hasattr(model, "eval"):
        model.eval()  # as somebody may have left it
    impl.train_epoch(model, batches, tools.sgd(model, 0.1))
    assert spy.modes and all(spy.modes), (
        "The model was not in training mode during train_epoch."
    )
    if hasattr(model, "eval"):  # PyTorch keeps the mode inside the model
        impl.evaluate(model, batches)
        assert model.training, "After evaluate, go back to training mode."
        model.eval()
        impl.evaluate(model, batches)
        assert not model.training, (
            "The model came in evaluation mode, and evaluate left it in training mode."
        )


# --- all together --------------------------------------------------------------------


def test_it_reads_digits(impl, tools, digits):
    X, y, X_held, y_held = digits
    tools.seed(0)
    model = tools.build(impl.DigitNet)
    optimiser = tools.sgd(model, 0.1)
    rng = np.random.default_rng(8)
    losses = []
    for _ in range(15):
        order = rng.permutation(len(y))
        batches = cut(tools, X[order], y[order], *[32] * 39, 9)
        losses.append(impl.train_epoch(model, batches, optimiser))
    assert losses[-1] < losses[0] / 3, (
        f"The training loss went from {losses[0]:.2f} to {losses[-1]:.2f}."
    )
    _, accuracy = impl.evaluate(model, cut(tools, X_held, y_held, *[64] * 8, 28))
    assert accuracy > 0.9, (
        f"After 15 epochs, more than 90% of the held-out digits should be right. "
        f"Yours is at {accuracy:.1%}."
    )
