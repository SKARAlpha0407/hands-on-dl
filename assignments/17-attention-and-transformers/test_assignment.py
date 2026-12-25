"""Tests for attention and the transformer block, in either framework."""

import numpy as np
import pytest

rng = np.random.default_rng(17)


def normal(*shape):
    return rng.standard_normal(shape).astype("float32")


class Torch:
    def __init__(self):
        import torch

        self.torch = torch
        torch.manual_seed(17)

    def tensor(self, a):
        return self.torch.from_numpy(np.asarray(a))

    def numpy(self, a):
        return a.detach().numpy()

    def library_core(self, q, k, v):
        return self.torch.nn.functional.scaled_dot_product_attention(q, k, v)

    def copy_linear(self, mine, weight, bias):
        with self.torch.no_grad():
            mine.weight.copy_(weight)
            mine.bias.copy_(bias)

    def copy_attention(self, mine, library):
        names = [mine.to_q, mine.to_k, mine.to_v]
        weights = library.in_proj_weight.chunk(3)
        biases = library.in_proj_bias.chunk(3)
        for layer, weight, bias in zip(names, weights, biases):
            self.copy_linear(layer, weight, bias)
        out = library.out_proj
        self.copy_linear(mine.to_out, out.weight, out.bias)

    def shared_attention(self, impl, x, context, width, heads):
        """(your output, the library's output) with the same weights."""
        library = self.torch.nn.MultiheadAttention(width, heads, batch_first=True)
        mine = impl.MultiHeadAttention(width, heads)
        self.copy_attention(mine, library)
        x, context = self.tensor(x), self.tensor(context)
        theirs = library(x, context, context, need_weights=False)[0]
        got = mine(x, context=context)
        return self.numpy(got), self.numpy(theirs)

    def shared_block(self, impl, x, width, heads, mlp_width):
        nn = self.torch.nn
        library = nn.TransformerEncoderLayer(
            width,
            heads,
            mlp_width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        with self.torch.no_grad():
            for norm in (library.norm1, library.norm2):
                norm.weight.uniform_(0.5, 1.5)
                norm.bias.uniform_(-0.5, 0.5)
        mine = impl.TransformerBlock(width, heads, mlp_width)
        mine.norm1.load_state_dict(library.norm1.state_dict())
        mine.norm2.load_state_dict(library.norm2.state_dict())
        self.copy_attention(mine.attention, library.self_attn)
        for i, linear in ((0, library.linear1), (2, library.linear2)):
            self.copy_linear(mine.mlp[i], linear.weight, linear.bias)
        x = self.tensor(x)
        return self.numpy(mine(x)), self.numpy(library(x))

    def gradient_norms(self, block, x):
        block(self.tensor(x)).square().sum().backward()
        return [
            0.0 if p.grad is None else float(p.grad.abs().sum())
            for p in block.parameters()
        ]


class TensorFlow:
    def __init__(self):
        import tensorflow as tf

        self.tf = tf
        tf.keras.utils.set_random_seed(17)

    def tensor(self, a):
        return self.tf.constant(np.asarray(a))

    def numpy(self, a):
        return a.numpy()

    def library_core(self, q, k, v):
        layer = self.tf.keras.layers.Attention(use_scale=False)
        return layer([q / q.shape[-1] ** 0.5, v, k])

    def copy_attention(self, mine, library, width):
        w = library.get_weights()
        for i, layer in enumerate([mine.to_q, mine.to_k, mine.to_v]):
            layer.set_weights(
                [w[2 * i].reshape(width, width), w[2 * i + 1].reshape(width)]
            )
        mine.to_out.set_weights([w[6].reshape(width, width), w[7]])

    def shared_attention(self, impl, x, context, width, heads):
        layers = self.tf.keras.layers
        library = layers.MultiHeadAttention(heads, width // heads)
        x, context = self.tensor(x), self.tensor(context)
        theirs = library(x, context)
        mine = impl.MultiHeadAttention(width, heads)
        mine(x, context=context)  # Keras makes the weights on the first call
        self.copy_attention(mine, library, width)
        return mine(x, context=context).numpy(), theirs.numpy()

    def shared_block(self, impl, x, width, heads, mlp_width):
        layers = self.tf.keras.layers
        x = self.tensor(x)
        norm1 = layers.LayerNormalization(epsilon=1e-5)
        norm2 = layers.LayerNormalization(epsilon=1e-5)
        library = layers.MultiHeadAttention(heads, width // heads)
        first = layers.Dense(mlp_width, activation="gelu")
        second = layers.Dense(width)
        for norm in (norm1, norm2):
            norm(x)
            norm.set_weights(
                [
                    rng.uniform(0.5, 1.5, width).astype("float32"),
                    rng.uniform(-0.5, 0.5, width).astype("float32"),
                ]
            )
        h = norm1(x)
        middle = x + library(h, h)
        theirs = middle + second(first(norm2(middle)))
        mine = impl.TransformerBlock(width, heads, mlp_width)
        mine(x)
        mine.norm1.set_weights(norm1.get_weights())
        mine.norm2.set_weights(norm2.get_weights())
        self.copy_attention(mine.attention, library, width)
        mine.mlp.layers[0].set_weights(first.get_weights())
        mine.mlp.layers[1].set_weights(second.get_weights())
        return mine(x).numpy(), theirs.numpy()

    def gradient_norms(self, block, x):
        with self.tf.GradientTape() as tape:
            loss = self.tf.reduce_sum(block(self.tensor(x)) ** 2)
        grads = tape.gradient(loss, block.trainable_variables)
        return [0.0 if g is None else float(np.abs(g.numpy()).sum()) for g in grads]


@pytest.fixture
def fw(request):
    name = request.config.getoption("framework")
    return Torch() if name == "pytorch" else TensorFlow()


def test_three_keys_by_hand(impl, fw):
    # Scores 2, 0, -2. Divided by the root of 2: 1.414, 0, -1.414.
    # Softmax: 0.768, 0.187, 0.045. Output: 7.68 + 3.73 + 1.36 = 12.77.
    q = fw.tensor(np.array([[2.0, 0.0]], "float32"))
    k = fw.tensor(np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], "float32"))
    v = fw.tensor(np.array([[10.0], [20.0], [30.0]], "float32"))
    out, weights = impl.attention(q, k, v)
    assert np.allclose(fw.numpy(weights), [[0.768, 0.187, 0.045]], atol=1e-3), (
        "Divide the scores by the square root of d_k, then take softmax over the keys."
    )
    assert np.allclose(fw.numpy(out), [[12.77]], atol=0.01), "Return weights @ values."


def test_attention_matches_the_library(impl, fw):
    q, k, v = normal(2, 3, 4, 6), normal(2, 3, 5, 6), normal(2, 3, 5, 7)
    q, k, v = fw.tensor(q), fw.tensor(k), fw.tensor(v)
    out, weights = impl.attention(q, k, v)
    assert tuple(weights.shape) == (2, 3, 4, 5), "weights: (..., queries, keys)"
    assert np.allclose(fw.numpy(out), fw.numpy(fw.library_core(q, k, v)), atol=1e-5), (
        "Different from the library. Which axis is softmax over, and what is d_k?"
    )


def test_mask_and_weights(impl, fw):
    q, k = normal(2, 2, 4, 6), normal(2, 2, 5, 6)
    mask = rng.random((2, 1, 1, 5)) < 0.6
    mask[..., 0] = True
    _, weights = impl.attention(
        fw.tensor(q), fw.tensor(k), fw.tensor(k), fw.tensor(mask)
    )
    w = fw.numpy(weights)
    allowed = np.broadcast_to(mask, w.shape)
    assert np.all(w[~allowed] == 0), "A blocked key got weight. True means: may look."
    assert np.allclose(w.sum(-1), 1, atol=1e-5), (
        "The weights of a query must add up to 1. Mask the scores, before softmax."
    )
    assert np.all(w[allowed] > 0), "An allowed key got no weight."


def test_causal_mask(impl, fw):
    got = fw.numpy(impl.causal_mask(5))
    assert got.shape == (5, 5) and got.dtype == bool, "A boolean table of (n, n)."
    assert np.array_equal(got, np.tril(np.ones((5, 5), bool))), (
        "True on the diagonal and below it: a position sees itself and the past."
    )


@pytest.mark.parametrize("width, heads", [(8, 2), (12, 3)])
def test_multi_head_matches_the_library(impl, fw, width, heads):
    x = normal(2, 5, width)
    got, theirs = fw.shared_attention(impl, x, x, width, heads)
    assert got.shape == theirs.shape, "The output has the shape of x."
    assert np.allclose(got, theirs, atol=1e-5), (
        "Different from the library with the same weights. Split into "
        "(batch, heads, time, head_width) with a reshape and a transpose."
    )


def test_cross_attention(impl, fw):
    got, theirs = fw.shared_attention(impl, normal(2, 3, 8), normal(2, 6, 8), 8, 2)
    assert np.allclose(got, theirs, atol=1e-5), (
        "With a context, queries come from x, keys and values from the context."
    )


def test_padding_cannot_leak(impl, fw):
    layer = impl.MultiHeadAttention(8, 2)
    x = normal(2, 5, 8)
    changed = x.copy()
    changed[:, 3:] += 10  # the last two tokens are padding
    mask = fw.tensor(np.array([True, True, True, False, False]).reshape(1, 1, 1, 5))
    before = fw.numpy(layer(fw.tensor(x), mask))
    after = fw.numpy(layer(fw.tensor(changed), mask))
    assert np.allclose(before[:, :3], after[:, :3], atol=1e-5), (
        "A padded token changed a real one. Pass the mask on to `attention`."
    )


def test_future_cannot_leak(impl, fw):
    block = impl.TransformerBlock(8, 2, 32)
    x = normal(2, 5, 8)
    later = x.copy()
    later[:, -1] *= -1  # not "+ 10": layer norm would remove a constant
    mask = impl.causal_mask(5)
    before = fw.numpy(block(fw.tensor(x), mask))
    after = fw.numpy(block(fw.tensor(later), mask))
    assert np.allclose(before[:, :-1], after[:, :-1], atol=1e-5), (
        "A later token changed an earlier output. Does the block pass the mask on?"
    )
    assert not np.allclose(before[:, -1], after[:, -1]), "The last output must move."


def test_block_matches_the_library(impl, fw):
    got, theirs = fw.shared_block(impl, normal(2, 5, 8), 8, 2, 32)
    assert np.allclose(got, theirs, atol=1e-5), (
        "Different from a pre-norm block with the same weights: "
        "x + attention(norm1(x)), then x + mlp(norm2(x)), with GELU in the MLP."
    )


def test_gradients_reach_every_parameter(impl, fw):
    norms = fw.gradient_norms(impl.TransformerBlock(8, 2, 32), normal(2, 5, 8))
    assert len(norms) >= 16 and min(norms) > 0, (
        "Some parameter gets no gradient: a layer is made and never used."
    )
