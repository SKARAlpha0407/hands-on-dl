"""
title: Draw the schedule
prompt: Finish `warmup_cosine`. Steps count from 0. In the first `warmup` steps the
    rate is `peak * (step + 1) / (warmup + 1)`. After that it follows half a cosine
    wave from `peak` towards 0, which it would reach at `step == total`.
hint: Count how far the decay has come as a share: (step - warmup) / (total -
    warmup). The rate is peak * 0.5 * (1 + cos(pi * share)).
"""

# --- starter ---
import numpy as np


def warmup_cosine(step, total, warmup, peak):
    return peak  # your code here


for step in (0, 4, 10, 55, 99):
    print(f"step {step:2d}: rate {warmup_cosine(step, 100, 10, 0.2):.4f}")

# --- solution ---
import numpy as np


def warmup_cosine(step, total, warmup, peak):
    if step < warmup:
        return peak * (step + 1) / (warmup + 1)
    share = (step - warmup) / (total - warmup)
    return peak * 0.5 * (1 + np.cos(np.pi * share))


for step in (0, 4, 10, 55, 99):
    print(f"step {step:2d}: rate {warmup_cosine(step, 100, 10, 0.2):.4f}")


# --- tests ---
def test_warm_up_starts_small():
    "The first step uses an eleventh of the peak"
    rate = warmup_cosine(0, 100, 10, 0.2)
    assert not np.isclose(rate, 0.2), (
        "The rate is at its peak from the start. Add the warm-up."
    )
    assert rate > 0, "A rate of 0 wastes the first step. Use step + 1."
    assert np.isclose(rate, 0.2 / 11), f"Expected {0.2 / 11:.4f}, got {rate:.4f}."


def test_peak_after_the_warm_up():
    "At step == warmup the rate is the peak"
    assert np.isclose(warmup_cosine(10, 100, 10, 0.2), 0.2), (
        "The decay should start from the peak at step 10."
    )


def test_half_way_down():
    "Half way through the decay the rate is half the peak"
    rate = warmup_cosine(55, 100, 10, 0.2)
    assert np.isclose(rate, 0.1), (
        f"Expected 0.1, got {rate:.4f}. Count the share from the end of the warm-up."
    )


def test_it_ends_near_zero():
    "The last steps are tiny, and none is negative"
    rate = warmup_cosine(99, 100, 10, 0.2)
    assert 0 <= rate < 0.001, (
        f"At step 99 the rate should be close to 0, not {rate:.4f}."
    )
