"""
title: How long do people wait?
prompt: Finish `summary`. Drop the first `warmup` timings, then return the median and
    the
    95th percentile of the rest.
hint: Slice with `ms[warmup:]`, then use `np.median` and `np.percentile(..., 95)`.
"""

# --- starter ---
import numpy as np


def summary(ms, warmup):
    """Returns (median, p95) in milliseconds."""
    return 0.0, 0.0  # your code here


rng = np.random.default_rng(3)
ms = rng.normal(20, 2, 200)
ms[:10] += 400  # the first calls load the model
ms[50::12] += 60  # now and then the computer is busy
print(summary(ms, 10))
print("plain average:", round(float(ms.mean()), 1))

# --- solution ---
import numpy as np


def summary(ms, warmup):
    """Returns (median, p95) in milliseconds."""
    rest = ms[warmup:]
    return float(np.median(rest)), float(np.percentile(rest, 95))


rng = np.random.default_rng(3)
ms = rng.normal(20, 2, 200)
ms[:10] += 400  # the first calls load the model
ms[50::12] += 60  # now and then the computer is busy
print(summary(ms, 10))
print("plain average:", round(float(ms.mean()), 1))


# --- tests ---
def test_warmup_is_dropped():
    "The slow first calls do not count"
    ms = np.array([900.0, 900.0] + [10.0] * 20)
    median, p95 = summary(ms, 2)
    assert np.isclose(p95, 10), (
        f"After dropping 2 calls, every timing is 10 ms, but the 95th "
        f"percentile is {p95}."
    )
    assert np.isclose(median, 10), f"The median should be 10, not {median}."


def test_median_not_mean():
    "One very slow call moves the average, not the median"
    median = summary(np.array([1.0, 2.0, 3.0, 4.0, 1000.0]), 0)[0]
    assert np.isclose(median, 3), f"The median of 1, 2, 3, 4, 1000 is 3, not {median}."


def test_slowest_five_percent():
    "95 of 100 calls are at least this fast"
    p95 = summary(np.arange(1.0, 101.0), 0)[1]
    assert 95 <= p95 <= 96, (
        f"For the timings 1 to 100 the 95th percentile is about 95, not {p95}."
    )
