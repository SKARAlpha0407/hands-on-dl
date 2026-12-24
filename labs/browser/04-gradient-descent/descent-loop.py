"""
title: Walk all the way down
prompt: Finish `descend`. Start at a weight of 0, take `steps` steps, and collect the
    loss at the start and after every step. Then try a rate of 0.2, and one of 0.41.
hint: Inside the loop, do three things in this order. Work out the slope where you
    stand now, move `w` against it, and append the new loss to `losses`.
"""

# --- starter ---
import numpy as np

# Two walks without a stop. The best weight is 12 minutes per km.
km = np.array([1.0, 2.0])
minutes = np.array([12.0, 24.0])


def loss(w):
    return np.mean((w * km - minutes) ** 2)


def slope(w):
    return 2 * np.mean((w * km - minutes) * km)


def descend(rate, steps):
    w = 0.0
    losses = [loss(w)]
    # your code here: a loop that moves w and appends to losses
    return w, losses


w, losses = descend(rate=0.1, steps=10)
print("final weight:", round(w, 3))
print("losses:", " ".join(f"{value:.2f}" for value in losses))


# --- solution ---
import numpy as np

# Two walks without a stop. The best weight is 12 minutes per km.
km = np.array([1.0, 2.0])
minutes = np.array([12.0, 24.0])


def loss(w):
    return np.mean((w * km - minutes) ** 2)


def slope(w):
    return 2 * np.mean((w * km - minutes) * km)


def descend(rate, steps):
    w = 0.0
    losses = [loss(w)]
    for step in range(steps):
        w = w - rate * slope(w)
        losses.append(loss(w))
    return w, losses


w, losses = descend(rate=0.1, steps=10)
print("final weight:", round(w, 3))
print("losses:", " ".join(f"{value:.2f}" for value in losses))


# --- tests ---
def test_two_steps_match_the_sum_by_hand():
    "Two steps at rate 0.1 end at a weight of 9"
    w, _ = descend(0.1, 2)
    assert w != 0, "The weight is still 0. Add a loop that moves it."
    assert not np.isclose(w, 12), (
        "Both steps used the slope at w = 0. Work the slope out again inside the loop."
    )
    assert np.isclose(w, 9), f"After two steps w should be 9, but it is {w:.4g}."


def test_it_lands_near_the_best_weight():
    "Twenty steps at rate 0.1 land close to 12"
    w, _ = descend(0.1, 20)
    assert abs(w - 12) < 0.01, f"The walk ended at {w:.4g}."


def test_one_loss_for_every_stop():
    "The list holds the loss at the start and after every step"
    _, losses = descend(0.1, 5)
    assert len(losses) == 6, f"5 steps make 6 losses, but there are {len(losses)}."
    assert np.isclose(losses[-1], loss(descend(0.1, 5)[0])), (
        "The last loss does not belong to the final weight. Append after the move."
    )


def test_the_loss_keeps_falling():
    "At a workable rate the loss falls at every step"
    _, losses = descend(0.1, 8)
    assert len(losses) > 1, "There is only the loss at the start."
    assert all(np.diff(losses) < 0), "The loss went up at some step."


def test_too_large_a_rate_climbs():
    "At a rate of 0.41 the loss grows"
    _, losses = descend(0.41, 20)
    assert losses[-1] > losses[0], (
        "With this rate every step should land further away than the last one."
    )
