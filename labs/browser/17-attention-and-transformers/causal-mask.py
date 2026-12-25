"""
title: Hide the future
prompt: Finish `causal_attention`. Position `t` may look at positions 0 to `t` and at
    none after it. Then changing a later token cannot change an earlier output.
hint: `np.tril(np.ones((n, n), bool))` is True where looking is allowed. Set the other
    scores to `-np.inf` before the softmax, with `np.where`.
"""

# --- starter ---
import numpy as np


def softmax(scores):
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def causal_attention(x):
    """x (time, width) is query, key and value. Returns (outputs, weights)."""
    scores = x @ x.T / np.sqrt(x.shape[1])
    weights = softmax(scores)  # your code here: hide the future first
    return weights @ x, weights


x = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
later = x.copy()
later[2] = [5.0, -5.0]  # change the last token only
moved = causal_attention(later)[0][:2] - causal_attention(x)[0][:2]
print("earlier outputs moved by", np.abs(moved).max().round(3))


# --- solution ---
import numpy as np


def softmax(scores):
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def causal_attention(x):
    """x (time, width) is query, key and value. Returns (outputs, weights)."""
    scores = x @ x.T / np.sqrt(x.shape[1])
    allowed = np.tril(np.ones((len(x), len(x)), bool))
    weights = softmax(np.where(allowed, scores, -np.inf))
    return weights @ x, weights


x = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
later = x.copy()
later[2] = [5.0, -5.0]  # change the last token only
moved = causal_attention(later)[0][:2] - causal_attention(x)[0][:2]
print("earlier outputs moved by", np.abs(moved).max().round(3))


# --- tests ---
X = np.random.default_rng(1).standard_normal((5, 4))


def test_future_has_no_weight():
    "No weight goes to a later position"
    _, w = causal_attention(X)
    assert not np.allclose(np.triu(w, 0), np.diag(np.diag(w))) or np.allclose(
        np.triu(w, 1), 0
    ), "Some position still looks ahead. Block the scores above the diagonal."
    assert np.allclose(np.triu(w, 1), 0), (
        "Some position still looks ahead. Keep the lower triangle, np.tril."
    )


def test_each_row_adds_to_one():
    "The weights that remain still add up to 1"
    _, w = causal_attention(X)
    assert np.allclose(w.sum(axis=1), 1), (
        "Rows no longer add up to 1. Set scores to -np.inf before the softmax, "
        "do not set weights to 0 after it."
    )


def test_may_look_at_itself_and_the_past():
    "A position looks at itself and at everything before it"
    _, w = causal_attention(X)
    assert np.all(w[np.tril_indices(5)] > 0), "Keep the diagonal and all below it."


def test_later_token_changes_nothing_earlier():
    "A change at the end leaves the earlier outputs as they were"
    later = X.copy()
    later[-1] += 10
    before, after = causal_attention(X)[0], causal_attention(later)[0]
    assert np.allclose(before[:-1], after[:-1]), "The future still leaks."
    assert not np.allclose(before[-1], after[-1]), "The last output must see its token."
