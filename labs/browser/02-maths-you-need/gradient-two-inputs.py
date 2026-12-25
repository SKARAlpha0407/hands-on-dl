"""
title: One gradient from two nudges
prompt: Finish `gradient`. Nudge `a` while `b` stays still, then nudge `b` while `a`
    stays still, and return the two slopes as one array.
hint: The slope for `a` needs `f(a + eps, b)` and `f(a - eps, b)`. Which two readings do
    you need for `b`?
"""

# --- starter ---
import numpy as np


def gradient(f, a, b, eps=1e-4):
    slope_a = (f(a + eps, b) - f(a - eps, b)) / (2 * eps)
    slope_b = 0.0  # your code here
    return np.array([slope_a, slope_b])


def bowl(a, b):
    return a**2 + a * b + 2 * b**2


print("at (2, 1):", gradient(bowl, 2.0, 1.0).round(4), "should be [5. 6.]")


# --- solution ---
import numpy as np


def gradient(f, a, b, eps=1e-4):
    slope_a = (f(a + eps, b) - f(a - eps, b)) / (2 * eps)
    slope_b = (f(a, b + eps) - f(a, b - eps)) / (2 * eps)
    return np.array([slope_a, slope_b])


def bowl(a, b):
    return a**2 + a * b + 2 * b**2


print("at (2, 1):", gradient(bowl, 2.0, 1.0).round(4), "should be [5. 6.]")


# --- tests ---
def test_the_bowl_at_two_and_one():
    "At (2, 1) the bowl has the gradient (5, 6)"
    slopes = gradient(bowl, 2.0, 1.0)
    assert slopes is not None, "The function returns nothing. Add a return line."
    assert np.shape(slopes) == (2,), f"Return 2 slopes, not shape {np.shape(slopes)}."
    assert np.isclose(slopes[0], 5), f"The slope for a is {slopes[0]:.4g}, not 5."
    assert slopes[1] != 0, "The slope for b is still 0. Nudge b and hold a still."
    assert not np.isclose(slopes[1], 11), (
        "11 is 5 + 6: you nudged both inputs at once. Hold a still while b moves."
    )
    assert not np.isclose(slopes[1], 5), "This is the slope for a again. Nudge b."
    assert np.isclose(slopes[1], 6), f"The slope for b is {slopes[1]:.4g}, not 6."


def test_an_input_that_does_nothing():
    "An input that the function ignores has a slope of 0"
    slopes = gradient(lambda a, b: 3 * a, 4.0, 7.0)
    assert np.allclose(slopes, [3, 0]), f"It should be [3, 0], but it is {slopes}."


def test_the_slope_for_b_depends_on_a():
    "For a * b, each slope is the value of the other input"
    slopes = gradient(lambda a, b: a * b, 3.0, 5.0)
    assert np.allclose(slopes, [5, 3]), f"It should be [5, 3], but it is {slopes}."


def test_the_lowest_point_is_flat():
    "At the lowest point of the bowl both slopes are 0"
    slopes = gradient(bowl, 0.0, 0.0)
    assert np.allclose(slopes, 0, atol=1e-6), f"Both should be 0, not {slopes}."
