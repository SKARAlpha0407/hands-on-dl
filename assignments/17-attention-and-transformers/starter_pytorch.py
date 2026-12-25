"""Attention and a transformer block in PyTorch: your turn."""

import torch
from torch import nn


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


class MultiHeadAttention(nn.Module):
    """Several lookups side by side.

    Project with to_q, to_k and to_v, split the width into `heads` equal parts,
    attend in every head, join the heads in order, and project with to_out.
    Queries come from x. Keys and values come from context, or from x when there
    is no context. `allowed` is the mask, passed on to `attention` (True: may look).
    """

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(width, width)
        self.to_k = nn.Linear(width, width)
        self.to_v = nn.Linear(width, width)
        self.to_out = nn.Linear(width, width)

    def forward(self, x, allowed=None, context=None):
        raise NotImplementedError(
            "MultiHeadAttention: project, split, attend, join, project"
        )


class TransformerBlock(nn.Module):
    """A pre-norm block: each part reads a normalised copy and adds to x.

    x = x + attention(norm1(x))
    x = x + mlp(norm2(x))
    The MLP is a layer to mlp_width, GELU, and a layer back to width.
    """

    def __init__(self, width, heads, mlp_width):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attention = MultiHeadAttention(width, heads)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, mlp_width), nn.GELU(), nn.Linear(mlp_width, width)
        )

    def forward(self, x, allowed=None):
        raise NotImplementedError(
            "TransformerBlock: two parts, each with a norm and a skip"
        )
