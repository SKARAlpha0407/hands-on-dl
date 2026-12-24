"""
title: Take one step downhill
prompt: Finish `one_step`. Work out the slope of the loss for the weight and for the
    bias, then move each of them one step against its own slope.
hint: The slope for the weight is 2 times the average of `miss * km`. The slope for
    the bias is 2 times the average of `miss`. The new weight is the old weight minus
    `rate` times its slope.
"""

# --- starter ---
import numpy as np

# Three walks: 12 minutes for each km, plus a tea stop of 30 minutes.
km = np.array([1.0, 2.0, 3.0])
minutes = np.array([42.0, 54.0, 66.0])


def loss(w, b):
    return np.mean((w * km + b - minutes) ** 2)


def one_step(w, b, rate):
    miss = w * km + b - minutes  # below 0 means the guess was too low
    slope_w = 0.0  # your code here
    slope_b = 0.0  # your code here
    return w, b  # your code here


w, b = one_step(0.0, 0.0, rate=0.1)
print("before: w 0.0, b 0.0, loss", loss(0.0, 0.0))
print(f"after:  w {w:.1f}, b {b:.1f}, loss {loss(w, b):.1f}")


# --- solution ---
import numpy as np

# Three walks: 12 minutes for each km, plus a tea stop of 30 minutes.
km = np.array([1.0, 2.0, 3.0])
minutes = np.array([42.0, 54.0, 66.0])


def loss(w, b):
    return np.mean((w * km + b - minutes) ** 2)


def one_step(w, b, rate):
    miss = w * km + b - minutes  # below 0 means the guess was too low
    slope_w = 2 * np.mean(miss * km)
    slope_b = 2 * np.mean(miss)
    return w - rate * slope_w, b - rate * slope_b


w, b = one_step(0.0, 0.0, rate=0.1)
print("before: w 0.0, b 0.0, loss", loss(0.0, 0.0))
print(f"after:  w {w:.1f}, b {b:.1f}, loss {loss(w, b):.1f}")


# --- tests ---
def test_weight_moves_by_the_right_amount():
    "From 0, the weight moves up to 23.2"
    w, _ = one_step(0.0, 0.0, 0.1)
    assert w != 0, "The weight did not move. Return w minus rate times slope_w."
    assert w > 0, "The weight went down, which is uphill here. Subtract the slope."
    assert np.isclose(w, 23.2), f"The new weight should be 23.2, but it is {w:.4g}."


def test_bias_moves_by_the_right_amount():
    "From 0, the bias moves up to 10.8"
    _, b = one_step(0.0, 0.0, 0.1)
    assert b != 0, "The bias did not move. Return b minus rate times slope_b."
    assert b > 0, "The bias went down, which is uphill here. Subtract the slope."
    assert np.isclose(b, 10.8), f"The new bias should be 10.8, but it is {b:.4g}."


def test_loss_falls():
    "The step lowers the loss"
    before, after = loss(5.0, 5.0), loss(*one_step(5.0, 5.0, 0.05))
    assert after < before, f"The loss was {before:.1f} and is now {after:.1f}."


def test_no_step_at_the_lowest_point():
    "At the lowest point, where both slopes are 0, nothing moves"
    w, b = one_step(12.0, 30.0, 0.1)
    assert np.allclose([w, b], [12, 30]), f"It moved to w = {w:.4g}, b = {b:.4g}."


def test_a_larger_rate_gives_a_longer_step():
    "Twice the learning rate gives a step twice as long"
    short, long = one_step(0.0, 0.0, 0.01)[0], one_step(0.0, 0.0, 0.02)[0]
    assert short != 0, "The weight did not move, so there is no step to compare."
    assert np.isclose(long, 2 * short), "Multiply the slope by `rate`."
