"""Tests for AdamW, the schedule and the range test, for PyTorch and TensorFlow."""

import math
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(scope="module")
def tools(request):
    """The chosen framework: parameters, a small model and the library's AdamW."""
    if request.config.getoption("framework") == "pytorch":
        return pytorch_tools()
    return tensorflow_tools()


def pytorch_tools():
    import torch
    from torch import nn

    def param(values):
        return torch.tensor(np.asarray(values), dtype=torch.float64)

    def linear(W):
        layer = nn.Linear(W.shape[0], W.shape[1]).double()
        with torch.no_grad():
            layer.weight.copy_(torch.tensor(W.T))
            layer.bias.zero_()
        return layer

    def library(starts, grads, rate, decay):
        params = {name: param(value) for name, value in starts.items()}
        groups = [
            {"params": [p], "weight_decay": 0.0 if name.endswith("bias") else decay}
            for name, p in params.items()
        ]
        opt = torch.optim.AdamW(groups, lr=rate, betas=(0.9, 0.999), eps=1e-8)
        for grad in grads:
            for name, p in params.items():
                p.grad = param(grad[name])
            opt.step()
        return {name: p.numpy() for name, p in params.items()}

    return SimpleNamespace(
        param=param,
        read=lambda p: p.detach().numpy().copy(),
        linear=linear,
        data=lambda X, y: (torch.tensor(X), torch.tensor(y)),
        library=library,
    )


def tensorflow_tools():
    import keras
    import tensorflow as tf

    keras.config.set_floatx("float64")

    def param(values):
        return keras.Variable(np.asarray(values), dtype="float64")

    def linear(W):
        layer = keras.layers.Dense(W.shape[1])
        model = keras.Sequential([keras.Input((W.shape[0],)), layer])
        layer.set_weights([W, np.zeros(W.shape[1])])
        return model

    def library(starts, grads, rate, decay):
        out = {}
        for name, value in starts.items():
            p = param(value)
            opt = keras.optimizers.AdamW(
                rate,
                beta_1=0.9,
                beta_2=0.999,
                epsilon=1e-8,
                weight_decay=0.0 if name.endswith("bias") else decay,
            )
            for grad in grads:
                opt.apply_gradients([(tf.constant(grad[name]), p)])
            out[name] = p.numpy()
        return out

    return SimpleNamespace(
        param=param,
        read=lambda p: np.array(p.numpy()),
        linear=linear,
        data=lambda X, y: (tf.constant(X), tf.constant(y)),
        library=library,
    )


def run(impl, tools, starts, grads, **settings):
    params = {name: tools.param(value) for name, value in starts.items()}
    opt = impl.AdamW(**settings)
    for grad in grads:
        opt.step(params, {name: tools.param(value) for name, value in grad.items()})
    return {name: tools.read(p) for name, p in params.items()}


def test_first_step_by_hand(impl, tools):
    # m = 0.1 g and v = 0.001 g^2. Corrected they are g and g^2, so the step is
    # rate * g / (|g| + eps): the rate itself, with the sign of the slope.
    got = run(
        impl,
        tools,
        {"w": [0.0, 0.0]},
        [{"w": [30.0, -0.02]}],
        rate=0.1,
        weight_decay=0.0,
    )["w"]
    assert np.any(got != 0), "step() did not change the values of the parameter."
    assert np.allclose(got, [-0.1, 0.1], atol=1e-6), (
        f"Both weights should move by the rate, to [-0.1, 0.1], not {got}. "
        "Check the bias correction."
    )


def test_eps_is_added_after_the_square_root(impl, tools):
    # g = 1e-8 and eps = 1e-8: the step is rate * 1e-8 / (1e-8 + 1e-8) = half.
    got = run(impl, tools, {"w": [0.0]}, [{"w": [1e-8]}], rate=0.1, weight_decay=0.0)[
        "w"
    ]
    assert np.allclose(got, -0.05, atol=1e-6), (
        f"Expected -0.05, got {got}. Add eps to the square root, not inside it."
    )


@pytest.mark.parametrize("seed", [0, 2000])
def test_matches_the_library_over_50_steps(impl, tools, seed):
    rng = np.random.default_rng(seed)
    shapes = {"a.weight": (3, 2), "b.weight": (3, 2), "a.bias": (2,)}
    starts = {name: rng.normal(size=shape) * 3 for name, shape in shapes.items()}
    grads = [
        {name: rng.normal(size=shape) for name, shape in shapes.items()}
        for _ in range(50)
    ]
    got = run(impl, tools, starts, grads, rate=0.02, weight_decay=0.3)
    want = tools.library(starts, grads, 0.02, 0.3)
    for name in shapes:
        gap = np.abs(got[name] - want[name]).max()
        assert gap < 5e-5, (
            f"{name} is off by {gap:.1e}. Look at t (one for each call of step), "
            "at m and v (one pair for each name) and at where the decay goes."
        )


def test_decay_shrinks_weights_and_skips_biases(impl, tools):
    zero = {"w": [0.0, 0.0], "out.bias": [0.0]}
    got = run(
        impl,
        tools,
        {"w": [1.0, 10.0], "out.bias": [5.0]},
        [zero],
        rate=0.1,
        weight_decay=0.1,
    )
    assert np.allclose(got["w"], [0.99, 9.9]), (
        f"With slopes of 0, weights of 1 and 10 should lose 1%, not end at {got['w']}."
    )
    assert np.allclose(got["out.bias"], 5), "A name ending in 'bias' gets no decay."


def test_rate_can_change_between_steps(impl, tools):
    p = tools.param([0.0])
    opt = impl.AdamW(rate=0.1, weight_decay=0.0)
    opt.step({"w": p}, {"w": tools.param([1.0])})
    opt.rate = 0.0
    opt.step({"w": p}, {"w": tools.param([1.0])})
    assert np.allclose(tools.read(p), -0.1, atol=1e-6), "step() must read self.rate."


@pytest.mark.parametrize(
    "step, want",
    [(0, 0.02), (4, 0.1), (9, 0.2), (10, 0.22), (55, 0.11), (100, 0.0)],
)
def test_warm_up_part(impl, step, want):
    total, warmup, peak = (100, 10, 0.22) if step != 9 else (100, 9, 0.2)
    if step == 9:
        want = 0.2  # warmup 9: step 9 is the first of the decay
    got = impl.warmup_cosine(step, total, warmup, peak)
    assert math.isclose(got, want, abs_tol=1e-9), (
        f"warmup_cosine({step}, {total}, {warmup}, {peak}) should be {want}, not {got}."
    )


def test_the_decay_is_a_cosine_and_not_a_line(impl):
    got = impl.warmup_cosine(25, 100, 0, 1.0)
    want = 0.5 * (1 + math.cos(math.pi / 4))
    assert math.isclose(got, want), f"A quarter of the way down: {want:.3f}, not {got}."


def problem(tools, nan_from=None):
    """A linear classifier, its batches, and the losses worked out in NumPy."""
    rng = np.random.default_rng(5)
    W = rng.normal(0, 0.1, (4, 3))
    raw = [(rng.normal(size=(8, 4)), rng.integers(0, 3, 8)) for _ in range(5)]
    if nan_from is not None:
        raw[nan_from][0][0, 0] = np.nan
    rates = np.geomspace(1e-3, 100, 12)
    weights, bias, want = W.copy(), np.zeros(3), []
    for i, rate in enumerate(rates):
        X, y = raw[i % 5]
        z = X @ weights + bias
        z = z - z.max(axis=1, keepdims=True)
        probs = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        want.append(-np.log(probs[np.arange(8), y]).mean())
        miss = probs
        miss[np.arange(8), y] -= 1
        weights = weights - rate * X.T @ miss / 8
        bias = bias - rate * miss.mean(axis=0)
    made = []

    def make_model():
        made.append(tools.linear(W))
        return made[-1]

    return make_model, [tools.data(*b) for b in raw], rates, np.array(want), made


@pytest.mark.parametrize("nan_from", [None, 4])
def test_range_test(impl, tools, nan_from):
    make_model, batches, rates, want, made = problem(tools, nan_from)
    losses, suggested = impl.range_test(make_model, batches, rates)
    assert len(made) == 1, "Call make_model() once, and train that model."
    assert len(losses) == len(rates), "Return one loss for each rate."
    assert np.allclose(losses, want, atol=1e-6, equal_nan=True), (
        "The losses differ. Record each loss before its update, take the batches in "
        "turn, and move by -rate * gradient."
    )
    lowest = int(np.nanargmin(want))
    assert math.isclose(suggested, rates[lowest] / 10), (
        f"The lowest finite loss was at rate {rates[lowest]:.3g}. Suggest a tenth "
        f"of that, not {suggested:.3g}."
    )
