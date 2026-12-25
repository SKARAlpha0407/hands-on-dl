"""
title: Inputs and targets
prompt: Finish `windows`. For each start it returns `context` tokens as input, and as
    the target the same stretch moved one place later. Return both as tables with one
    row for each start.
hint: The input is `ids[s : s + context]`. The target begins at `s + 1` and ends one
    place later too. `np.stack` turns a list of equal rows into a table.
"""

# --- starter ---
import numpy as np


def windows(ids, starts, context):
    x = np.stack([ids[s : s + context] for s in starts])
    y = x.copy()  # your code here: the target is the next character at every position
    return x, y


text = "Ada: 3 km"
ids = np.array([ord(c) for c in text])
x, y = windows(ids, [0], context=6)
print("input: ", "".join(map(chr, x[0])))
print("target:", "".join(map(chr, y[0])))


# --- solution ---
import numpy as np


def windows(ids, starts, context):
    x = np.stack([ids[s : s + context] for s in starts])
    y = np.stack([ids[s + 1 : s + context + 1] for s in starts])
    return x, y


text = "Ada: 3 km"
ids = np.array([ord(c) for c in text])
x, y = windows(ids, [0], context=6)
print("input: ", "".join(map(chr, x[0])))
print("target:", "".join(map(chr, y[0])))


# --- tests ---
def test_the_target_is_one_step_later():
    "The target at each position is the next token"
    x, y = windows(np.arange(10), [0], 4)
    assert y[0].tolist() != [0, 1, 2, 3], (
        "The target is the input itself, so the model would only copy. Start at s + 1."
    )
    assert y[0].tolist() == [1, 2, 3, 4], f"The target should be 1 2 3 4, not {y[0]}."


def test_the_input_stays():
    "The input begins at the start and has `context` tokens"
    x, _ = windows(np.arange(10), [2, 5], 3)
    assert x.tolist() == [[2, 3, 4], [5, 6, 7]], "The input is ids[s : s + context]."


def test_the_last_window_is_full():
    "The last possible window still has a full target"
    x, y = windows(np.arange(8), [3], 4)
    assert y.tolist() == [[4, 5, 6, 7]] and x.shape == y.shape, (
        "Input and target need the same length. The target uses one token beyond x."
    )
