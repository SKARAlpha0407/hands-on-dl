"""
title: Follow a nudge through two machines
prompt: A walk of 2 km took 24 minutes. The first machine turns the pace `w` into a
    prediction, and the second turns the prediction into a loss. Fill in the slope of
    each link, and let `slope_w` multiply them.
hint: The prediction grows by 2 when `w` grows by 1. For the square, the slope is 2
    times the miss, and the miss is the prediction minus 24.
"""

# --- starter ---
import numpy as np


def predict(w):
    return w * 2  # minutes for a walk of 2 km


def loss(pred):
    return (pred - 24) ** 2


def slope_w(w):
    pred = predict(w)
    first_link = 1.0  # the slope of predict, measured at w
    second_link = 1.0  # the slope of loss, measured at pred
    return first_link  # your code here: combine the two links


w, eps = 10.0, 1e-4
whole = (loss(predict(w + eps)) - loss(predict(w - eps))) / (2 * eps)
print(f"your slope {slope_w(w):.4f}, whole chain nudged {whole:.4f}")


# --- solution ---
import numpy as np


def predict(w):
    return w * 2  # minutes for a walk of 2 km


def loss(pred):
    return (pred - 24) ** 2


def slope_w(w):
    pred = predict(w)
    first_link = 2.0
    second_link = 2 * (pred - 24)
    return first_link * second_link


w, eps = 10.0, 1e-4
whole = (loss(predict(w + eps)) - loss(predict(w - eps))) / (2 * eps)
print(f"your slope {slope_w(w):.4f}, whole chain nudged {whole:.4f}")


# --- tests ---
def test_the_slope_at_ten():
    "At a pace of 10 the slope of the loss is -16"
    slope = slope_w(10.0)
    assert slope is not None, "The function returns nothing. Add a return line."
    assert not np.isclose(slope, 1), "Both links still hold 1. Work out their slopes."
    assert not np.isclose(slope, -8), (
        "-8 is the slope of the second link alone. Multiply it by the first one."
    )
    assert not np.isclose(slope, 2), "2 is the slope of the first link alone."
    assert not np.isclose(slope, -6), "You added the links. In a chain they multiply."
    assert not np.isclose(slope, -56), (
        "You worked out the second slope at w. It has to be measured at the prediction."
    )
    assert not np.isclose(slope, -14), (
        "You moved the prediction by a whole minute, and the loss bends on the way. "
        "Use the slope at the prediction itself: 2 times the miss."
    )
    assert not np.isclose(slope, 16), "The sign is wrong. The miss is pred - 24."
    assert np.isclose(slope, -16), f"It should be -16, but it is {slope:.4g}."


def test_it_matches_a_nudge_through_the_whole_chain():
    "At five other paces it agrees with a nudge from end to end"
    for w in (0.0, 6.0, 11.5, 14.0, 20.0):
        whole = (loss(predict(w + 1e-4)) - loss(predict(w - 1e-4))) / 2e-4
        assert np.isclose(slope_w(w), whole, atol=1e-4), (
            f"At w = {w:g} a nudge gives {whole:.4g}, and you give {slope_w(w):.4g}."
        )


def test_the_right_pace_is_flat():
    "At 12 minutes per km the prediction is right and the slope is 0"
    assert np.isclose(slope_w(12.0), 0), (
        f"Nothing is left to gain at w = 12, but your slope is {slope_w(12.0):.4g}."
    )
