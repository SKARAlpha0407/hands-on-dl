"""
title: One step of Adam
prompt: Finish `adam_step`. Keep a moving average `m` of the slopes and `v` of their
    squares, correct both for starting at 0, then divide. The count `t` is 1 at the
    first step.
hint: Update m and v first. Then work out m / (1 - beta1 ** t) and v / (1 - beta2 **
    t) in new names, so that the stored averages stay as they are.
"""

# --- starter ---
import numpy as np


def adam_step(w, gradient, m, v, t, rate=0.1, beta1=0.9, beta2=0.999, eps=1e-8):
    # your code here
    return w - rate * gradient, m, v


w, m, v = np.zeros(2), np.zeros(2), np.zeros(2)
for t, gradient in enumerate([np.array([30.0, -0.02]), np.array([10.0, -0.02])], 1):
    w, m, v = adam_step(w, gradient, m, v, t)
    print(f"step {t}: w = {np.round(w, 4)}")

# --- solution ---
import numpy as np


def adam_step(w, gradient, m, v, t, rate=0.1, beta1=0.9, beta2=0.999, eps=1e-8):
    m = beta1 * m + (1 - beta1) * gradient
    v = beta2 * v + (1 - beta2) * gradient**2
    m_fixed = m / (1 - beta1**t)
    v_fixed = v / (1 - beta2**t)
    return w - rate * m_fixed / (np.sqrt(v_fixed) + eps), m, v


w, m, v = np.zeros(2), np.zeros(2), np.zeros(2)
for t, gradient in enumerate([np.array([30.0, -0.02]), np.array([10.0, -0.02])], 1):
    w, m, v = adam_step(w, gradient, m, v, t)
    print(f"step {t}: w = {np.round(w, 4)}")


# --- tests ---
def walk(steps):
    w, m, v = np.zeros(2), np.zeros(2), np.zeros(2)
    for t, g in enumerate([[30.0, -0.02], [10.0, -0.02]][:steps], 1):
        w, m, v = adam_step(w, np.array(g), m, v, t)
    return w, m, v


def test_first_step_is_the_rate():
    "The first step moves each weight by the rate, whatever the size of its slope"
    w, m, _ = walk(1)
    assert not np.isclose(w[0], -3), "This is still plain descent: rate * gradient."
    assert not np.isclose(abs(w[0]), 0.3162, atol=1e-3), (
        "Without bias correction the step is 3 times too long. Divide m by 1 - "
        "beta1 ** t and v by 1 - beta2 ** t."
    )
    assert np.allclose(w, [-0.1, 0.1], atol=1e-6), f"Expected [-0.1, 0.1], got {w}."


def test_the_stored_averages_stay_uncorrected():
    "m after the first step is a tenth of the slope"
    _, m, v = walk(1)
    assert np.allclose(m, [3.0, -0.002]), (
        f"Stored m should be 0.1 * gradient, not {m}. Keep the corrected values "
        "in new names."
    )
    assert np.allclose(v, [0.9, 4e-7]), (
        f"Stored v should be 0.001 * gradient ** 2, not {v}."
    )


def test_second_step():
    "Two steps match the sum by hand"
    w, _, _ = walk(2)
    assert np.allclose(w, [-0.1871, 0.2], atol=1e-4), (
        f"Expected about [-0.1871, 0.2], got {w}."
    )
