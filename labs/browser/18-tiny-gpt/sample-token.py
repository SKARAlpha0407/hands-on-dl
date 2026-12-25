"""
title: Temperature and top-k
prompt: Finish `next_probs`. Divide the scores by the temperature. If `top_k` is given,
    keep only the k highest scores. Then return the softmax of what is left.
hint: The k-th best score is `np.sort(scores)[-top_k]`. Set every score below it to
    `-np.inf`, and softmax gives it the probability 0.
"""

# --- starter ---
import numpy as np


def next_probs(scores, temperature, top_k=None):
    # your code here: use the temperature and top_k
    exp = np.exp(scores - scores.max())
    return exp / exp.sum()


scores = np.array([2.0, 1.0, 0.0, -1.0])
for t in (0.5, 1.0, 2.0):
    print(t, np.round(next_probs(scores, t), 3))
print("top 2:", np.round(next_probs(scores, 1.0, top_k=2), 3))


# --- solution ---
import numpy as np


def next_probs(scores, temperature, top_k=None):
    scores = scores / temperature
    if top_k is not None:
        scores = np.where(scores < np.sort(scores)[-top_k], -np.inf, scores)
    exp = np.exp(scores - scores.max())
    return exp / exp.sum()


scores = np.array([2.0, 1.0, 0.0, -1.0])
for t in (0.5, 1.0, 2.0):
    print(t, np.round(next_probs(scores, t), 3))
print("top 2:", np.round(next_probs(scores, 1.0, top_k=2), 3))


# --- tests ---
SCORES = np.array([0.0, 2.0, -1.0, 1.0])


def softmax(z):
    return np.exp(z) / np.exp(z).sum()


def test_temperature_divides_the_scores():
    "The temperature divides the scores before softmax"
    cold = next_probs(SCORES, 0.5)
    assert np.allclose(cold, softmax(SCORES / 0.5)), (
        "Divide the scores by the temperature, then take softmax. Do not divide or "
        "multiply the probabilities."
    )


def test_top_k_removes_the_rest():
    "Tokens outside the top k get probability 0, and the rest add up to 1"
    p = next_probs(SCORES, 1.0, top_k=2)
    assert p[0] == 0 and p[2] == 0, f"Only two tokens may be left. You gave {p}."
    assert np.isclose(p.sum(), 1), "Take softmax after removing, so the sum is 1."
    assert np.allclose(p[[1, 3]], softmax(np.array([2.0, 1.0]))), "Check the kept two."


def test_very_low_temperature_takes_the_best():
    "Near temperature 0 the best token gets everything, without overflow"
    p = next_probs(SCORES, 0.001)
    assert np.isfinite(p).all() and np.isclose(p[1], 1), (
        "Subtract the largest score before np.exp, or it overflows."
    )


def test_without_top_k_all_stay():
    "Without top_k every token keeps some probability"
    assert (next_probs(SCORES, 1.0) > 0).all(), "Only cut when top_k is given."
