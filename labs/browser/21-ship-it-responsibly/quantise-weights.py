"""
title: Eight bits for a weight
prompt: Finish `quantise`. Split the range from the smallest to the largest weight
    into 255
    equal steps, round every weight to the nearest step, and map it back.
hint: The step is (largest − smallest) ÷ 255. The step number of `w` is
    `np.round((w - low) / step)`, and the value it stands for is `low + step * number`.
"""

# --- starter ---
import numpy as np


def quantise(w):
    """Returns the rounded weights and the size of one step."""
    step = 1.0  # your code here
    back = w * 0  # your code here
    return back, step


w = np.array([-0.9, -0.2, 0.0, 0.35, 1.1])
back, step = quantise(w)
print("step:", round(float(step), 5))
print("back:", np.round(back, 4))

# --- solution ---
import numpy as np


def quantise(w):
    """Returns the rounded weights and the size of one step."""
    low = w.min()
    step = (w.max() - low) / 255
    number = np.round((w - low) / step)
    back = low + step * number
    return back, step


w = np.array([-0.9, -0.2, 0.0, 0.35, 1.1])
back, step = quantise(w)
print("step:", round(float(step), 5))
print("back:", np.round(back, 4))


# --- tests ---
def test_step_size():
    "255 steps lie between the smallest and the largest weight"
    w = np.array([0.0, 2.0, 5.1])
    step = quantise(w)[1]
    assert np.isclose(step, 0.02), (
        f"The step should be 5.1 / 255 = 0.02, not {step}. 256 values have 255 gaps."
    )


def test_a_value_between_two_steps():
    "0.033 is nearest to step 2, which is 0.04"
    back = quantise(np.array([0.0, 0.033, 5.1]))[0]
    assert np.isclose(back[1], 0.04), (
        f"0.033 should become 0.04, not {back[1]}. Round to the nearest "
        f"step, do not cut."
    )


def test_negative_weights():
    "Both ends stay where they are, also below zero"
    w = np.array([-3.0, -1.0, 2.0])
    back = quantise(w)[0]
    assert np.isclose(back[0], -3) and np.isclose(back[2], 2), (
        f"The ends should stay at -3 and 2, not {back[0]} and {back[2]}. "
        f"Count the steps from the smallest weight."
    )


def test_half_a_step():
    "No weight moves more than half a step"
    w = np.random.default_rng(1).normal(0, 1, 500)
    back, step = quantise(w)
    assert np.abs(back - w).max() <= step / 2 + 1e-9, (
        "A weight moved by more than half a step."
    )
    assert len(np.unique(back)) <= 256, "There should be at most 256 different values."
