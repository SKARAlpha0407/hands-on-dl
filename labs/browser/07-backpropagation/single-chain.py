"""
title: Multiply back along the chain
prompt: The walk of 2 km again, with one weight in each layer. Three local slopes still
    hold 1.0. Fill them in, and multiply all four slopes to get the slope for `w1`.
hint: For a product, the slope for one factor is the other factor. ReLU has a slope of 1
    when `z1` is above 0, and a slope of 0 when it is not.
"""

# --- starter ---
import numpy as np


def slope_w1(w1, w2, x, y):
    z1 = w1 * x
    a1 = max(z1, 0.0)
    pred = w2 * a1
    grad_pred = 2 * (pred - y)  # done for you: the slope of the squared miss

    a1_to_pred = 1.0  # how far does pred move when a1 moves by 1?
    z1_to_a1 = 1.0  # and a1, when z1 moves by 1?
    w1_to_z1 = 1.0  # and z1, when w1 moves by 1?
    return grad_pred  # your code here: multiply all four


def loss(w1, w2, x, y):
    return (w2 * max(w1 * x, 0.0) - y) ** 2


for w1 in (5.0, -5.0):
    up, down = loss(w1 + 1e-5, 2.0, 2.0, 24.0), loss(w1 - 1e-5, 2.0, 2.0, 24.0)
    yours = slope_w1(w1, 2.0, 2.0, 24.0)
    print(f"w1 = {w1:g}: yours {yours:.2f}, by nudge {(up - down) / 2e-5:.2f}")


# --- solution ---
import numpy as np


def slope_w1(w1, w2, x, y):
    z1 = w1 * x
    a1 = max(z1, 0.0)
    pred = w2 * a1
    grad_pred = 2 * (pred - y)  # done for you: the slope of the squared miss

    a1_to_pred = w2  # how far does pred move when a1 moves by 1?
    z1_to_a1 = 1.0 if z1 > 0 else 0.0  # and a1, when z1 moves by 1?
    w1_to_z1 = x  # and z1, when w1 moves by 1?
    return grad_pred * a1_to_pred * z1_to_a1 * w1_to_z1


def loss(w1, w2, x, y):
    return (w2 * max(w1 * x, 0.0) - y) ** 2


for w1 in (5.0, -5.0):
    up, down = loss(w1 + 1e-5, 2.0, 2.0, 24.0), loss(w1 - 1e-5, 2.0, 2.0, 24.0)
    yours = slope_w1(w1, 2.0, 2.0, 24.0)
    print(f"w1 = {w1:g}: yours {yours:.2f}, by nudge {(up - down) / 2e-5:.2f}")


# --- tests ---
def test_the_walk_from_the_lesson():
    "With weights 5 and 2, the slope for w1 is -32"
    slope = slope_w1(5.0, 2.0, 2.0, 24.0)
    assert slope is not None, "The function returns nothing. Add a return line."
    assert not np.isclose(slope, -8), (
        "-8 is only the first slope, at the prediction. Carry it on through the three "
        "links: fill them in and multiply."
    )
    assert not np.isclose(slope, -16), (
        "-16 is a factor of 2 short. The 2 km of the walk and the weight w2 both count."
    )
    assert not np.isclose(slope, -80), "That is the slope for w2. Go on back to w1."
    assert np.isclose(slope, -32), f"It should be -32, but it is {slope:.4g}."


def test_each_link_uses_its_own_number():
    "It still works when the input and the second weight differ"
    slope = slope_w1(4.0, 3.0, 1.0, 10.0)  # pred 12, so the slope is 2 * 2 * 3 * 1
    assert not np.isclose(slope, 4), (
        "The link from a1 to pred is missing. Its slope is the other factor, w2."
    )
    assert np.isclose(slope, 12), f"It should be 2 x 2 x 3 x 1 = 12, not {slope:.4g}."


def test_a_unit_that_is_off_blocks_the_blame():
    "When z1 is negative, w1 gets a slope of 0"
    slope = slope_w1(-5.0, 2.0, 2.0, 24.0)
    assert np.isclose(slope, 0), (
        f"z1 is -10, so ReLU gives 0 and a nudge of w1 changes nothing. Your slope is "
        f"{slope:.4g}. Let `z1_to_a1` depend on the sign of z1."
    )
