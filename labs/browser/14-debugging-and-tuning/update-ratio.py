"""
title: Frozen, fine or too fast
prompt: Finish `update_ratio`, which divides the length of one update, `rate * grad`,
    by the length of the weights. Then finish `verdict`: a ratio of exactly 0 is
    `"frozen"`, above 0.1 is `"unstable"`, and everything else is `"ok"`.
hint: `np.linalg.norm(W)` is the length of a whole table: square every entry, add,
    take the root.
"""

# --- starter ---
import numpy as np


def update_ratio(W, grad, rate):
    return 0.0  # your code here


def verdict(ratio):
    return "ok"  # your code here


rng = np.random.default_rng(14)
W = rng.normal(0, 0.2, (64, 32))
grad = rng.normal(0, 0.01, (64, 32))
for rate in (0.0, 0.1, 30.0):
    ratio = update_ratio(W, grad, rate)
    print(f"rate {rate:5}: ratio {ratio:.4f} -> {verdict(ratio)}")

# --- solution ---
import numpy as np


def update_ratio(W, grad, rate):
    return float(np.linalg.norm(rate * grad) / np.linalg.norm(W))


def verdict(ratio):
    if ratio == 0:
        return "frozen"
    return "unstable" if ratio > 0.1 else "ok"


rng = np.random.default_rng(14)
W = rng.normal(0, 0.2, (64, 32))
grad = rng.normal(0, 0.01, (64, 32))
for rate in (0.0, 0.1, 30.0):
    ratio = update_ratio(W, grad, rate)
    print(f"rate {rate:5}: ratio {ratio:.4f} -> {verdict(ratio)}")


# --- tests ---
def test_a_sum_by_hand():
    "Weights 3 and 4, gradient 6 and 8, rate 0.1: the ratio is 0.2"
    got = update_ratio(np.array([3.0, 4.0]), np.array([6.0, 8.0]), 0.1)
    assert abs(got - 0.2) < 1e-9, f"The lengths are 1 and 5, so 0.2, not {got:.4g}."


def test_signs_do_not_cancel():
    "Changes up and down both count"
    got = update_ratio(np.array([1.0, -1.0]), np.array([1.0, -1.0]), 0.5)
    assert abs(got - 0.5) < 1e-9, (
        "Use the length of each table, not its sum or mean: plus and minus cancel."
    )


def test_the_three_verdicts():
    "0 is frozen, 0.01 is ok, 2.5 is unstable"
    got = [verdict(0.0), verdict(0.01), verdict(2.5)]
    assert got == ["frozen", "ok", "unstable"], f"You returned {got}."
