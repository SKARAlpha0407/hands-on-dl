"""Attention and a transformer block in TensorFlow: a solution."""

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
    d_k = tf.cast(tf.shape(q)[-1], q.dtype)
    scores = tf.matmul(q, k, transpose_b=True) / tf.sqrt(d_k)
    if mask is not None:
        scores = tf.where(mask, scores, float("-inf"))
    weights = tf.nn.softmax(scores, axis=-1)
    return tf.matmul(weights, v), weights


def causal_mask(n):
    """A boolean (n, n) table. True where position t may look at position s <= t."""
    return tf.linalg.band_part(tf.ones((n, n)), -1, 0) > 0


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

    def split(self, x):
        batch, time, width = x.shape
        x = tf.reshape(x, (batch, time, self.heads, width // self.heads))
        return tf.transpose(x, (0, 2, 1, 3))

    def call(self, x, allowed=None, context=None):
        context = x if context is None else context
        q = self.split(self.to_q(x))
        k = self.split(self.to_k(context))
        v = self.split(self.to_v(context))
        found, _ = attention(q, k, v, allowed)
        return self.to_out(tf.reshape(tf.transpose(found, (0, 2, 1, 3)), x.shape))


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
        x = x + self.attention(self.norm1(x), allowed)
        return x + self.mlp(self.norm2(x))
