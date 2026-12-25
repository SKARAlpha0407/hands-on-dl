"""Attention and a transformer block in TensorFlow: your turn."""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def attention(q, k, v, mask=None):
    """Scaled dot-product attention.

    q: (..., queries, d_k), k: (..., keys, d_k), v: (..., keys, d_v).
    mask: boolean, broadcastable to (..., queries, keys). True means: may look.
    Scores are q times k transposed, divided by the square root of d_k. Blocked
    positions get no weight, and the weights of each query add up to 1.
    Returns (output, weights).
    """
    raise NotImplementedError("attention: score, scale, mask, softmax, average")


def causal_mask(n):
    """A boolean (n, n) table. True where position t may look at position s <= t."""
    raise NotImplementedError("causal_mask: True on and below the diagonal")


class MultiHeadAttention(layers.Layer):
    """Several lookups side by side.

    Project with to_q, to_k and to_v, split the width into `heads` equal parts,
    attend in every head, join the heads in order, and project with to_out.
    Queries come from x. Keys and values come from context, or from x when there
    is no context. `allowed` is the mask, passed on to `attention` (True: may look).
    It is not called mask, because Keras keeps that name for itself.
    """

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.to_q = layers.Dense(width)
        self.to_k = layers.Dense(width)
        self.to_v = layers.Dense(width)
        self.to_out = layers.Dense(width)

    def call(self, x, allowed=None, context=None):
        raise NotImplementedError(
            "MultiHeadAttention: project, split, attend, join, project"
        )


class TransformerBlock(layers.Layer):
    """A pre-norm block: each part reads a normalised copy and adds to x.

    x = x + attention(norm1(x))
    x = x + mlp(norm2(x))
    The MLP is a layer to mlp_width, GELU, and a layer back to width.
    """

    def __init__(self, width, heads, mlp_width):
        super().__init__()
        self.norm1 = layers.LayerNormalization(epsilon=1e-5)
        self.attention = MultiHeadAttention(width, heads)
        self.norm2 = layers.LayerNormalization(epsilon=1e-5)
        self.mlp = keras.Sequential(
            [layers.Dense(mlp_width, activation="gelu"), layers.Dense(width)]
        )

    def call(self, x, allowed=None):
        raise NotImplementedError(
            "TransformerBlock: two parts, each with a norm and a skip"
        )
