"""Lesson 18: your GPT, your sampler (TensorFlow).

Token numbers are whole numbers from 0 to vocab - 1.
`config` is a dictionary such as
{"vocab": 40, "context": 32, "width": 64, "heads": 4, "blocks": 2}.
"""

import keras
import numpy as np
import tensorflow as tf
from keras import layers


def make_windows(ids, context):
    """Cut a 1-D array of token numbers into every possible window.

    Return (x, y), two integer arrays of shape (len(ids) - context, context).
    Row s of x is ids[s : s + context]. Row s of y is the same stretch one place later.
    """
    starts = range(len(ids) - context)
    x = np.stack([ids[s : s + context] for s in starts])
    y = np.stack([ids[s + 1 : s + context + 1] for s in starts])
    return x, y


class Block(layers.Layer):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1 = layers.LayerNormalization(epsilon=1e-5)
        self.attention = layers.MultiHeadAttention(heads, key_dim=width // heads)
        self.norm2 = layers.LayerNormalization(epsilon=1e-5)
        self.mlp = keras.Sequential(
            [layers.Dense(4 * width, activation="gelu"), layers.Dense(width)]
        )

    def call(self, h):
        q = self.norm1(h)
        h = h + self.attention(q, q, use_causal_mask=True)
        return h + self.mlp(self.norm2(h))


class TinyGPT(keras.Model):
    """Token and position embeddings, pre-norm blocks, a last layer norm, a last layer.

    Calling the model with token numbers of shape (batch, time) returns raw scores of
    shape (batch, time, vocab), for any time up to config["context"]. The output at a
    position may depend on that token and on earlier ones, never on later ones.
    Use config["blocks"] blocks, and keep config["context"] as `self.context`.
    """

    def __init__(self, config):
        super().__init__()
        width = config["width"]
        self.context = config["context"]
        small = keras.initializers.RandomNormal(stddev=0.02)
        self.tokens = layers.Embedding(
            config["vocab"], width, embeddings_initializer=small
        )
        self.positions = layers.Embedding(
            self.context, width, embeddings_initializer=small
        )
        heads = config["heads"]
        self.blocks = [Block(width, heads) for _ in range(config["blocks"])]
        self.norm = layers.LayerNormalization(epsilon=1e-5)
        self.out = layers.Dense(config["vocab"])

    def call(self, ids):
        h = self.tokens(ids) + self.positions(tf.range(tf.shape(ids)[1]))
        for block in self.blocks:
            h = block(h)
        return self.out(self.norm(h))


def generate(model, prompt, n, temperature, top_k, seed):
    """Add n tokens to the prompt, one at a time, and return the whole list.

    - `prompt` is a list of token numbers. The result has len(prompt) + n numbers.
    - The model sees at most the last `model.context` tokens.
    - Take the scores at the last position and divide them by `temperature` (> 0).
    - If top_k is not None, only the top_k highest scores may be drawn.
    - Draw from the softmax with np.random.default_rng(seed), so that the same seed
      gives the same result.
    """
    rng = np.random.default_rng(seed)
    tokens = list(prompt)
    for _ in range(n):
        window = np.array([tokens[-model.context :]])
        scores = model(tf.constant(window))[0, -1].numpy()
        scores = scores.astype("float64") / temperature
        if top_k is not None:
            scores[scores < np.sort(scores)[-top_k]] = -np.inf
        probs = np.exp(scores - scores.max())
        tokens.append(int(rng.choice(len(probs), p=probs / probs.sum())))
    return tokens
