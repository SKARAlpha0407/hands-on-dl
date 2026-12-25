"""Tests for "Rescue a network that will not learn". PyTorch and TensorFlow."""

from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.datasets import load_digits


@pytest.fixture(scope="module")
def tools(request):
    if request.config.getoption("framework") == "pytorch":
        return pytorch_tools()
    return tensorflow_tools()


def pytorch_tools():
    import torch
    from torch import nn

    def assign(variable, value):
        with torch.no_grad():
            variable.copy_(torch.tensor(value, dtype=torch.float32))

    def gradients(model, X, y):
        """One array of gradients for each weight tensor, the input layer first."""
        model.zero_grad()
        nn.functional.cross_entropy(model(torch.tensor(X)), torch.tensor(y)).backward()
        return [
            np.zeros(tuple(w.shape)) if w.grad is None else w.grad.numpy().copy()
            for w in model.parameters()
        ]

    def train(model, X, y, epochs, rate):
        opt = torch.optim.Adam(model.parameters(), lr=rate)
        rng = np.random.default_rng(0)
        for _ in range(epochs):
            for rows in np.split(rng.permutation(len(y))[:1216], 19):
                opt.zero_grad()
                scores = model(torch.tensor(X[rows]))
                nn.functional.cross_entropy(scores, torch.tensor(y[rows])).backward()
                opt.step()

    def sgd_step(model, X, y):
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        gradients(model, X, y)
        opt.step()

    def library_norm(x, scale, shift, eps):
        layer = nn.LayerNorm(x.shape[1], eps=eps)
        assign(layer.weight, scale)
        assign(layer.bias, shift)
        return layer(torch.tensor(x)).detach().numpy()

    return SimpleNamespace(
        run=lambda model, X: model(torch.tensor(X)).detach().numpy(),
        assign=assign,
        value=lambda w: w.detach().numpy(),
        trainable=lambda layer: len(list(layer.parameters())),
        kernels=lambda block: [
            block.first.weight.detach().numpy().T,
            block.last.weight.detach().numpy().T,
            block.last.bias.detach().numpy(),
        ],
        matrices=lambda model: [
            w.detach().numpy().T for w in model.parameters() if w.ndim == 2
        ],
        gradients=gradients,
        train=train,
        sgd_step=sgd_step,
        library_norm=library_norm,
    )


def tensorflow_tools():
    import keras
    import tensorflow as tf

    loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    def gradients(model, X, y):
        with tf.GradientTape() as tape:
            loss = loss_fn(y, model(X))
        grads = tape.gradient(loss, model.trainable_variables)
        return [
            np.zeros(v.shape) if g is None else np.array(g)
            for g, v in zip(grads, model.trainable_variables)
        ]

    def train(model, X, y, epochs, rate):
        opt = keras.optimizers.Adam(rate)

        @tf.function(reduce_retracing=True)
        def step(X_batch, y_batch):
            with tf.GradientTape() as tape:
                loss = loss_fn(y_batch, model(X_batch, training=True))
            grads = tape.gradient(loss, model.trainable_variables)
            opt.apply(grads, model.trainable_variables)

        rng = np.random.default_rng(0)
        for _ in range(epochs):
            for rows in np.split(rng.permutation(len(y))[:1216], 19):
                step(X[rows], y[rows])

    def sgd_step(model, X, y):
        grads = gradients(model, X, y)
        keras.optimizers.SGD(0.1).apply(grads, model.trainable_variables)

    def library_norm(x, scale, shift, eps):
        layer = keras.layers.LayerNormalization(epsilon=eps)
        layer.build(x.shape)
        layer.gamma.assign(scale)
        layer.beta.assign(shift)
        return layer(x).numpy()

    return SimpleNamespace(
        run=lambda model, X: model(X).numpy(),
        assign=lambda variable, value: variable.assign(value),
        value=lambda w: np.array(w),
        trainable=lambda layer: len(layer.trainable_weights),
        kernels=lambda block: [
            block.first.kernel.numpy(),
            block.last.kernel.numpy(),
            block.last.bias.numpy(),
        ],
        matrices=lambda model: [
            w.numpy() for w in model.trainable_variables if len(w.shape) == 2
        ],
        gradients=gradients,
        train=train,
        sgd_step=sgd_step,
        library_norm=library_norm,
    )


digits = load_digits()
order = np.random.default_rng(13).permutation(len(digits.target))
X = digits.data[order].astype("float32") / 16
y = digits.target[order].astype("int64")


def table(rows, width):
    rng = np.random.default_rng(4)
    return (3 + 5 * rng.standard_normal((rows, width))).astype("float32")


def test_he_init_has_the_right_spread(impl):
    # 200 inputs: variance 2 / 200 = 0.01, so the standard deviation is 0.1.
    W = impl.he_init((200, 800), seed=1)
    assert W.shape == (200, 800) and W.dtype == np.float32, "float32, (inputs, outputs)"
    assert abs(W.mean()) < 0.002, "The mean should be 0."
    assert W.std() == pytest.approx(0.1, rel=0.02), (
        f"200 inputs need a standard deviation of 0.1, yours is {W.std():.4f}."
    )
    assert np.mean(np.abs(W) > 0.2) == pytest.approx(0.0455, abs=0.006), (
        "Draw from a normal distribution, not a uniform one."
    )
    narrow = impl.he_init((8, 5000), seed=1)
    assert narrow.std() == pytest.approx(0.5, rel=0.02), "Divide 2 by the inputs."


def test_he_init_follows_the_seed(impl):
    a, b, c = (impl.he_init((6, 4), seed=s) for s in (3, 3, 4))
    assert np.array_equal(a, b), "The same seed must give the same weights."
    assert not np.array_equal(a, c), "Another seed must give other weights."


@pytest.mark.parametrize("eps", [1e-5, 2.0])
def test_layer_norm_matches_the_library(impl, tools, eps):
    x = table(5, 6)
    layer = impl.LayerNorm(6, eps=eps)
    scale, shift = np.linspace(0.5, 2, 6), np.linspace(-1, 1, 6)
    fresh = tools.run(layer, x)
    one, zero = np.ones(6), np.zeros(6)
    np.testing.assert_allclose(
        fresh,
        tools.library_norm(x, one, zero, eps),
        atol=1e-4,
        err_msg="Rows, variance divided by the width, eps inside the root, scale 1.",
    )
    tools.assign(layer.scale, scale.astype("float32"))
    tools.assign(layer.shift, shift.astype("float32"))
    np.testing.assert_allclose(
        tools.run(layer, x),
        tools.library_norm(x, scale, shift, eps),
        atol=1e-4,
        err_msg="Use self.scale and self.shift after normalising.",
    )
    assert tools.trainable(layer) == 2, "scale and shift must both be learned."


def test_a_fresh_block_returns_its_input(impl, tools):
    x = table(4, 8)  # it has negative values, so a ReLU after the sum would show
    block = impl.ResidualBlock(8, seed=2)
    np.testing.assert_allclose(
        tools.run(block, x), x, atol=1e-6, err_msg="A fresh block must return x."
    )
    first, last, bias = tools.kernels(block)
    np.testing.assert_allclose(
        first, impl.he_init((8, 8), seed=2), err_msg="first: he_init with the seed."
    )
    assert not last.any() and not bias.any(), "The last layer starts at zero."


def test_a_trained_block_uses_all_its_parts(impl, tools):
    x = table(4, 8)
    block = impl.ResidualBlock(8, seed=2)
    tools.run(block, x)
    W = np.random.default_rng(0).standard_normal((8, 8)).astype("float32")
    first = tools.kernels(block)[0]
    if hasattr(block.last, "kernel"):
        tools.assign(block.last.kernel, W)
    else:
        tools.assign(block.last.weight, W.T.copy())  # nn.Linear stores (out, in)
    z = (x - x.mean(1, keepdims=True)) / np.sqrt(x.var(1, keepdims=True) + 1e-5)
    np.testing.assert_allclose(
        tools.run(block, x),
        x + np.maximum(z @ first, 0) @ W,
        rtol=1e-4,
        atol=1e-4,
        err_msg="F is: norm, first, ReLU, last. Then add x.",
    )


def test_the_model_is_built_as_described(impl, tools):
    model = impl.build_deep(3, seed=5)
    assert tools.run(model, X[:7]).shape == (7, 10), "10 raw scores for each row."
    found = tools.matrices(model)
    assert len(found) == 8, "1 input layer, 2 layers in each of 3 blocks, 1 output."
    assert found[0].shape == (64, 32) and found[-1].shape == (32, 10)
    for W, seed in ((found[0], 5), (found[1], 6), (found[3], 7), (found[-1], 9)):
        np.testing.assert_allclose(
            W,
            impl.he_init(W.shape, seed),
            err_msg="Use he_init, with seeds counted up from `seed`.",
        )
    total = sum(g.size for g in tools.gradients(model, X[:8], y[:8]))
    assert total == 9002, f"Depth 3 should have 9,002 parameters, yours has {total:,}."
    # With no blocks the model is short enough to work out here.
    bare = impl.build_deep(0, seed=5)
    a = np.maximum(X[:7] @ impl.he_init((64, 32), 5), 0)
    z = (a - a.mean(1, keepdims=True)) / np.sqrt(a.var(1, keepdims=True) + 1e-5)
    np.testing.assert_allclose(
        tools.run(bare, X[:7]),
        z @ impl.he_init((32, 10), 6),
        atol=1e-4,
        err_msg="With depth 0: layer, ReLU, LayerNorm, layer.",
    )


def test_the_gradient_reaches_the_input_layer_at_depth_40(impl, tools):
    model = impl.build_deep(40)
    first = tools.gradients(model, X[:64], y[:64])[0]
    assert np.linalg.norm(first) > 1e-3, "No usable gradient reaches the input layer."


def test_after_one_update_every_tensor_gets_a_gradient(impl, tools):
    # A last layer at zero passes nothing back to the layers before it, at first.
    model = impl.build_deep(40)
    tools.sgd_step(model, X[:64], y[:64])
    grads = tools.gradients(model, X[64:128], y[64:128])
    silent = sum(not np.any(g) for g in grads)
    assert silent == 0, f"{silent} weight tensors still get a gradient of exactly 0."


def test_thirty_blocks_learn_where_the_plain_network_does_not(impl, tools):
    X_train, y_train, X_held, y_held = X[:1257], y[:1257], X[1257:], y[1257:]
    scores = {}
    for name, build in (("plain", impl.build_plain), ("yours", impl.build_deep)):
        model = build(30)
        tools.train(model, X_train, y_train, epochs=5, rate=0.003)
        scores[name] = np.mean(tools.run(model, X_held).argmax(1) == y_held)
    assert scores["plain"] < 0.2, "build_plain is supplied: leave it as it was."
    assert scores["yours"] > 0.85, (
        f"Held-out accuracy {scores['yours']:.2f}, and the pass mark is 0.85."
    )
