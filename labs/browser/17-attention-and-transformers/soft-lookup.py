"""
title: A soft lookup
prompt: Finish `lookup`. Score the query against every key, divide by the square root
    of the key size, turn the scores into weights with softmax, and return the weighted
    average of the values together with the weights.
hint: The scores are `keys @ query`, one for each key. The key size is `len(query)`.
    Softmax is `np.exp(s) / np.exp(s).sum()`, and `weights @ values` averages.
"""

# --- starter ---
import numpy as np


def lookup(query, keys, values):
    """query (d,), keys (n, d), values (n,). Returns (output, weights)."""
    weights = np.ones(len(keys)) / len(keys)  # your code here: use the query
    return weights @ values, weights


query = np.array([2.0, 0.0])
keys = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
values = np.array([10.0, 20.0, 30.0])
output, weights = lookup(query, keys, values)
print("weights", weights.round(3), "output", round(float(output), 2))


# --- solution ---
import numpy as np


def lookup(query, keys, values):
    """query (d,), keys (n, d), values (n,). Returns (output, weights)."""
    scores = keys @ query / np.sqrt(len(query))
    weights = np.exp(scores) / np.exp(scores).sum()
    return weights @ values, weights


query = np.array([2.0, 0.0])
keys = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
values = np.array([10.0, 20.0, 30.0])
output, weights = lookup(query, keys, values)
print("weights", weights.round(3), "output", round(float(output), 2))


# --- tests ---
Q = np.array([2.0, 0.0])
K = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
V = np.array([10.0, 20.0, 30.0])


def test_weights_are_shares():
    "The weights add up to 1"
    _, w = lookup(Q, K, V)
    assert np.shape(w) == (3,), "Return one weight for each key."
    assert np.all(w >= 0) and np.isclose(w.sum(), 1), "Pass the scores through softmax."


def test_matching_key_wins():
    "The key that lines up with the query gets the most weight"
    _, w = lookup(Q, K, V)
    assert w[0] > w[1] > w[2], "Score each key as its dot product with the query."


def test_scaled_by_root_of_key_size():
    "The scores are divided by the square root of the key size"
    _, w = lookup(Q, K, V)
    assert not np.allclose(w, [0.867, 0.117, 0.016], atol=1e-3), (
        "The scores were not scaled. Divide them by np.sqrt(len(query))."
    )
    assert not np.allclose(w, [0.665, 0.245, 0.090], atol=1e-3), (
        "You divided by the key size. Divide by its square root."
    )
    assert np.allclose(w, [0.768, 0.187, 0.045], atol=1e-3), "Check the scores."


def test_output_is_the_weighted_average():
    "The output is the average of the values with those weights"
    out, _ = lookup(Q, K, V)
    assert np.isclose(out, 12.77, atol=0.01), "Return weights @ values."


def test_other_sizes():
    "It works for five keys of size four"
    keys = np.zeros((5, 4))
    keys[3] = [4.0, 4.0, 0.0, 0.0]
    out, w = lookup(np.array([4.0, 4.0, 0.0, 0.0]), keys, np.arange(5.0))
    assert w[3] > 0.99 and np.isclose(out, 3, atol=0.01), "Use len(query), not 2."
