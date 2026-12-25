"""Lesson 18: your GPT, your sampler (PyTorch).

Token numbers are whole numbers from 0 to vocab - 1.
`config` is a dictionary such as
{"vocab": 40, "context": 32, "width": 64, "heads": 4, "blocks": 2}.
"""

import numpy as np
import torch
from torch import nn


def make_windows(ids, context):
    """Cut a 1-D array of token numbers into every possible window.

    Return (x, y), two integer arrays of shape (len(ids) - context, context).
    Row s of x is ids[s : s + context]. Row s of y is the same stretch one place later.
    """
    starts = range(len(ids) - context)
    x = np.stack([ids[s : s + context] for s in starts])
    y = np.stack([ids[s + 1 : s + context + 1] for s in starts])
    return x, y


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, h):
        t = h.shape[1]
        later = torch.ones(t, t, dtype=torch.bool).triu(1)
        q = self.norm1(h)
        h = h + self.attention(q, q, q, attn_mask=later, need_weights=False)[0]
        return h + self.mlp(self.norm2(h))


class TinyGPT(nn.Module):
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
        self.tokens = nn.Embedding(config["vocab"], width)
        self.positions = nn.Embedding(self.context, width)
        for table in (self.tokens, self.positions):
            nn.init.normal_(table.weight, std=0.02)
        blocks = [Block(width, config["heads"]) for _ in range(config["blocks"])]
        self.blocks = nn.Sequential(*blocks)
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, config["vocab"])

    def forward(self, ids):
        h = self.tokens(ids) + self.positions(torch.arange(ids.shape[1]))
        return self.out(self.norm(self.blocks(h)))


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
        with torch.no_grad():
            scores = model(torch.from_numpy(window))[0, -1].numpy()
        scores = scores.astype("float64") / temperature
        if top_k is not None:
            scores[scores < np.sort(scores)[-top_k]] = -np.inf
        probs = np.exp(scores - scores.max())
        tokens.append(int(rng.choice(len(probs), p=probs / probs.sum())))
    return tokens
