"""
title: Give the walker some speed
prompt: Finish `momentum_step`. The new velocity keeps the share `beta` of the old
    one and adds the gradient. Then the weights move against the velocity. Run it,
    and try `beta` of 0.5 and 0.99.
hint: Two lines. First the new velocity from the old one, then the new weights from
    the new velocity.
"""

# --- starter ---
import numpy as np

# The valley of the lab: curvature 1 along it, 100 across it, turned by 30 degrees.
c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
turn = np.array([[c, -s], [s, c]])
valley = turn @ np.diag([1.0, 100.0]) @ turn.T
start = turn @ np.array([-10.0, 1.0])


def loss(w):
    return 0.5 * w @ valley @ w


def grad(w):
    return valley @ w


def steps_needed(rate, beta):
    """Steps until the loss is a thousandth of where it started."""
    w, velocity = start, np.zeros(2)
    for step in range(1, 1000):
        w, velocity = momentum_step(w, velocity, grad(w), rate, beta)
        if loss(w) <= loss(start) / 1000:
            return step
    return None


def momentum_step(w, velocity, gradient, rate, beta):
    # your code here
    return w - rate * gradient, velocity


print("plain descent:", steps_needed(rate=0.019, beta=0.0), "steps")
print("momentum 0.9: ", steps_needed(rate=0.02, beta=0.9), "steps")

# --- solution ---
import numpy as np

# The valley of the lab: curvature 1 along it, 100 across it, turned by 30 degrees.
c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
turn = np.array([[c, -s], [s, c]])
valley = turn @ np.diag([1.0, 100.0]) @ turn.T
start = turn @ np.array([-10.0, 1.0])


def loss(w):
    return 0.5 * w @ valley @ w


def grad(w):
    return valley @ w


def steps_needed(rate, beta):
    """Steps until the loss is a thousandth of where it started."""
    w, velocity = start, np.zeros(2)
    for step in range(1, 1000):
        w, velocity = momentum_step(w, velocity, grad(w), rate, beta)
        if loss(w) <= loss(start) / 1000:
            return step
    return None


def momentum_step(w, velocity, gradient, rate, beta):
    velocity = beta * velocity + gradient
    return w - rate * velocity, velocity


print("plain descent:", steps_needed(rate=0.019, beta=0.0), "steps")
print("momentum 0.9: ", steps_needed(rate=0.02, beta=0.9), "steps")


# --- tests ---
def test_one_step_by_hand():
    "From velocity 2 and slope 10, with beta 0.9, the velocity is 11.8"
    w, v = momentum_step(np.array([1.0]), np.array([2.0]), np.array([10.0]), 0.1, 0.9)
    assert not np.isclose(v[0], 2), (
        "The velocity never changed. Set it to beta * velocity + gradient."
    )
    assert np.isclose(v[0], 11.8), (
        f"The velocity should be 0.9 * 2 + 10 = 11.8, not {v[0]:.4g}."
    )
    assert np.isclose(w[0], -0.18), (
        f"w should be 1 - 0.1 * 11.8 = -0.18, not {w[0]:.4g}. Move with the new "
        "velocity."
    )


def test_beta_zero_is_plain_descent():
    "With beta 0 this is the step of lesson 4"
    w, _ = momentum_step(np.array([1.0]), np.array([5.0]), np.array([10.0]), 0.1, 0.0)
    assert np.isclose(w[0], 0), "With beta = 0 the old speed must be forgotten."


def test_far_fewer_steps():
    "Momentum needs a small part of the steps of plain descent"
    assert steps_needed(0.02, 0.9) == 14, (
        f"Momentum should need 14 steps, but needs {steps_needed(0.02, 0.9)}."
    )
