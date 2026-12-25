"""
title: Split into heads and join again
prompt: Finish `split_heads` and `join_heads`. The first turns (batch, time, width)
    into (batch, heads, time, head width), and the second undoes it.
hint: Reshape to (batch, time, heads, head width) first, then swap the two middle axes
    with `transpose(0, 2, 1, 3)`. To join, swap first and reshape second.
"""

# --- starter ---
import numpy as np


def split_heads(x, heads):
    batch, time, width = x.shape
    return x.reshape(batch, heads, time, width // heads)  # your code here: wrong order


def join_heads(x):
    batch, heads, time, head_width = x.shape
    return x.reshape(batch, time, heads * head_width)  # your code here


x = np.arange(12).reshape(1, 3, 4)  # 3 tokens of width 4
print("head 0 should hold the first two numbers of every token:")
print(split_heads(x, 2)[0, 0])


# --- solution ---
import numpy as np


def split_heads(x, heads):
    batch, time, width = x.shape
    return x.reshape(batch, time, heads, width // heads).transpose(0, 2, 1, 3)


def join_heads(x):
    batch, heads, time, head_width = x.shape
    return x.transpose(0, 2, 1, 3).reshape(batch, time, heads * head_width)


x = np.arange(12).reshape(1, 3, 4)  # 3 tokens of width 4
print("head 0 should hold the first two numbers of every token:")
print(split_heads(x, 2)[0, 0])


# --- tests ---
X = np.arange(2 * 5 * 6).reshape(2, 5, 6)


def test_shape():
    "The heads get an axis of their own, before time"
    got = split_heads(X, 3).shape
    assert got == (2, 3, 5, 2), f"Expected (2, 3, 5, 2), got {got}."


def test_each_head_keeps_the_tokens():
    "Every head sees every token, with its own slice of the numbers"
    got = split_heads(X, 3)
    assert np.array_equal(got[:, 1], X[:, :, 2:4]), (
        "The numbers of different tokens got mixed. A reshape alone does not move "
        "axes: reshape to (batch, time, heads, head width), then transpose."
    )


def test_join_undoes_split():
    "Joining gives back what was split"
    good = X.reshape(2, 5, 3, 2).transpose(0, 2, 1, 3)
    got = join_heads(good)
    assert got.shape == (2, 5, 6), "Join to (batch, time, width)."
    assert np.array_equal(got, X), "Swap the two middle axes before the reshape."
