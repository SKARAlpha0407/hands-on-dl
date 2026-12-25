"""
title: Two paths, one value
prompt: The hidden value `a1` feeds two units, and this backward pass gives the wrong
    slope for `w1`. Press Run to see it. Then repair one line in `backward`.
hint: Follow `grad_a1` line by line. What does it hold after the second line, and what
    happened to the number from the first path?
"""

# --- starter ---
import numpy as np


def forward(w1, x, y):
    a1 = w1 * x  # one hidden value...
    first = 3.0 * a1  # ...that two units use
    second = -1.0 * a1
    pred = first + second
    return pred, (pred - y) ** 2


def backward(w1, x, y):
    pred, _ = forward(w1, x, y)
    grad_pred = 2 * (pred - y)

    grad_a1 = grad_pred * 3.0  # the path through the first unit
    grad_a1 = grad_pred * -1.0  # the path through the second unit

    return grad_a1 * x


w1, eps = 5.0, 1e-5
up, down = forward(w1 + eps, 2.0, 24.0)[1], forward(w1 - eps, 2.0, 24.0)[1]
print(f"backward pass: {backward(w1, 2.0, 24.0):.2f}")
print(f"by nudge:      {(up - down) / (2 * eps):.2f}")


# --- solution ---
import numpy as np


def forward(w1, x, y):
    a1 = w1 * x  # one hidden value...
    first = 3.0 * a1  # ...that two units use
    second = -1.0 * a1
    pred = first + second
    return pred, (pred - y) ** 2


def backward(w1, x, y):
    pred, _ = forward(w1, x, y)
    grad_pred = 2 * (pred - y)

    grad_a1 = grad_pred * 3.0  # the path through the first unit
    grad_a1 += grad_pred * -1.0  # the path through the second unit

    return grad_a1 * x


w1, eps = 5.0, 1e-5
up, down = forward(w1 + eps, 2.0, 24.0)[1], forward(w1 - eps, 2.0, 24.0)[1]
print(f"backward pass: {backward(w1, 2.0, 24.0):.2f}")
print(f"by nudge:      {(up - down) / (2 * eps):.2f}")


# --- tests ---
def test_both_paths_count():
    "With w1 = 5, the slope is -32"
    slope = backward(5.0, 2.0, 24.0)
    assert slope is not None, "The function returns nothing. Add a return line."
    assert not np.isclose(slope, 16), (
        "Only the second path is left: its line overwrites the first one. Add to "
        "`grad_a1` instead of replacing it."
    )
    assert not np.isclose(slope, -48), "Only the first path counts. Add the second one."
    assert not np.isclose(slope, 384), "You multiplied the paths. Paths that meet add."
    assert not np.isclose(slope, -64), (
        "The second path has a weight of -1, so its share has the opposite sign."
    )
    assert np.isclose(slope, -32), f"It should be -32, but it is {slope:.4g}."


def test_it_matches_a_nudge_elsewhere():
    "At four other settings it agrees with a nudge"
    for w1, x, y in (
        (1.0, 3.0, 5.0),
        (-2.0, 1.0, 4.0),
        (8.0, 0.5, 0.0),
        (6.0, 2.0, 24),
    ):
        up, down = forward(w1 + 1e-5, x, y)[1], forward(w1 - 1e-5, x, y)[1]
        nudged, slope = (up - down) / 2e-5, backward(w1, x, y)
        assert np.isclose(slope, nudged, atol=1e-4), (
            f"At w1 = {w1:g} a nudge gives {nudged:.4g}, and you give {slope:.4g}."
        )
