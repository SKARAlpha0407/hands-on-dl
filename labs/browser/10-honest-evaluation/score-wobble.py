"""
title: How much does a score wobble?
prompt: A test set of 50 cases was answered right 40 times. Finish `formula`, which
    returns the standard error, and `resampled`, which draws `times` new test sets of
    the same size from `hits` with replacement and returns the spread of their
    accuracies.
hint: The formula is the square root of p(1 − p) / n. For the second,
    `rng.choice(hits, size=(times, len(hits)))` gives one new test set in each row.
"""

# --- starter ---
import numpy as np


def formula(hits):
    return 0.0  # your code here


def resampled(hits, times, seed):
    rng = np.random.default_rng(seed)
    return 0.0  # your code here


hits = np.array([1] * 40 + [0] * 10)
print(f"formula {formula(hits):.3f}, resampled {resampled(hits, 4000, 0):.3f}")


# --- solution ---
import numpy as np


def formula(hits):
    p = np.mean(hits)
    return float(np.sqrt(p * (1 - p) / len(hits)))


def resampled(hits, times, seed):
    rng = np.random.default_rng(seed)
    again = rng.choice(hits, size=(times, len(hits)))
    return float(again.mean(axis=1).std())


hits = np.array([1] * 40 + [0] * 10)
print(f"formula {formula(hits):.3f}, resampled {resampled(hits, 4000, 0):.3f}")


# --- tests ---
HITS = np.array([1] * 40 + [0] * 10)


def test_the_formula():
    "The formula for 40 of 50"
    got = formula(HITS)
    assert np.isclose(got, np.sqrt(0.8 * 0.2 / 50)), f"Expected 0.0566, got {got:.4f}."


def test_resampling_agrees():
    "Resampling gives about the same"
    got = resampled(HITS, 4000, 3)
    assert abs(got - 0.0566) < 0.006, f"Expected about 0.057, got {got:.4f}."


def test_more_cases_wobble_less():
    "Four times the cases, half the wobble"
    got = resampled(np.tile(HITS, 4), 4000, 3)
    assert abs(got - 0.0283) < 0.004, "Draw as many cases as `hits` holds."
