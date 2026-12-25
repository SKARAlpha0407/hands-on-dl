"""
title: Measure a slope with two nudges
prompt: Finish `slope_by_nudge`. Nudge `x` up by `eps`, nudge it down by `eps`, and
    return the change in the output for each unit between those two places.
hint: The two places are `x + eps` and `x - eps`. How far apart are they? Divide the
    difference between the two outputs by that distance.
"""

# --- starter ---
import numpy as np


def slope_by_nudge(f, x, eps):
    up = f(x + eps)
    down = f(x)  # not right yet
    return 0.0  # your code here


def volume(side):
    return side**3


for eps in (1, 0.1, 0.01):
    slope = slope_by_nudge(volume, 2.0, eps)
    print(f"nudge {eps:<4}: slope {slope:.4f}, true slope 12")


# --- solution ---
import numpy as np


def slope_by_nudge(f, x, eps):
    up = f(x + eps)
    down = f(x - eps)
    return (up - down) / (2 * eps)


def volume(side):
    return side**3


for eps in (1, 0.1, 0.01):
    slope = slope_by_nudge(volume, 2.0, eps)
    print(f"nudge {eps:<4}: slope {slope:.4f}, true slope 12")


# --- tests ---
def test_a_square_at_three():
    "The area of a square with side 3 grows at a slope of 6"
    slope = slope_by_nudge(lambda x: x**2, 3.0, 0.1)
    assert slope is not None, "The function returns nothing. Add a return line."
    assert slope != 0, (
        "The slope is still 0. Return the change divided by the distance."
    )
    assert not np.isclose(slope, 6.1), (
        "This is 6.1, the slope of a nudge in one direction only. Let `down` be the "
        "output at `x - eps`."
    )
    assert not np.isclose(slope, 12), (
        "This is twice too large. The two places are 2 * eps apart, not eps."
    )
    assert not np.isclose(slope, 3.05), (
        "You divide by 2 * eps, but the two places are only eps apart. Move `down` too."
    )
    assert not np.isclose(slope, -6), "The sign is wrong. Take up minus down."
    assert np.isclose(slope, 6), f"The slope should be 6, but it is {slope:.4g}."


def test_it_can_be_negative():
    "Where the curve falls, the slope is negative"
    slope = slope_by_nudge(lambda x: 10 / x, 2.0, 0.001)
    assert np.isclose(slope, -2.5, atol=0.001), (
        f"10 / x falls at a slope of -2.5 when x is 2, but you found {slope:.4g}."
    )


def test_it_uses_the_nudge_you_ask_for():
    "A coarse nudge of 1 gives 13 for the cube, not 12"
    slope = slope_by_nudge(volume, 2.0, 1)
    assert np.isclose(slope, 13), (
        f"(27 - 1) / 2 = 13, but you found {slope:.4g}. Use `eps` and no other number."
    )


def test_exp_is_its_own_slope():
    "The slope of exp at 1 is exp(1), about 2.718"
    slope = slope_by_nudge(np.exp, 1.0, 1e-4)
    assert np.isclose(slope, np.e), f"It should be 2.7183, but it is {slope:.5g}."
