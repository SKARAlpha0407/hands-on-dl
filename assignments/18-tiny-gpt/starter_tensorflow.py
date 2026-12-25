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
    raise NotImplementedError("stack every input window and its shifted target")


class TinyGPT(keras.Model):
    """Token and position embeddings, pre-norm blocks, a last layer norm, a last layer.

    Calling the model with token numbers of shape (batch, time) returns raw scores of
    shape (batch, time, vocab), for any time up to config["context"]. The output at a
    position may depend on that token and on earlier ones, never on later ones.
    Use config["blocks"] blocks, and keep config["context"] as `self.context`.
    """

    def __init__(self, config):
        super().__init__()
        raise NotImplementedError("create the embeddings, blocks, norm and last layer")


def generate(model, prompt, n, temperature, top_k, seed):
    """Add n tokens to the prompt, one at a time, and return the whole list.

    - `prompt` is a list of token numbers. The result has len(prompt) + n numbers.
    - The model sees at most the last `model.context` tokens.
    - Take the scores at the last position and divide them by `temperature` (> 0).
    - If top_k is not None, only the top_k highest scores may be drawn.
    - Draw from the softmax with np.random.default_rng(seed), so that the same seed
      gives the same result.
    """
    raise NotImplementedError("predict, pick, append, and repeat n times")
