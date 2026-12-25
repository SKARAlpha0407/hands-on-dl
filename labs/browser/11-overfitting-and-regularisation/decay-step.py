"""
title: A step that shrinks
prompt: Add weight decay to a plain gradient step. The loss gets the extra term
    `decay / 2 * sum(w ** 2)`, whose slope is `decay * w`. Return the new weights and
    leave the old array as it was.
hint: Add `decay * w` to the gradient and then take the usual step, `w - rate * slope`.
"""

# --- starter ---
import numpy as np


def decay_step(w, grad, rate, decay):
    return w - rate * grad  # your code here: the penalty is missing


w = np.array([4.0, -2.0, 0.5])
grad = np.array([1.0, 0.0, -1.0])
print("new weights:", decay_step(w, grad, rate=0.1, decay=0.5))

# --- solution ---
import numpy as np


def decay_step(w, grad, rate, decay):
    return w - rate * (grad + decay * w)


w = np.array([4.0, -2.0, 0.5])
grad = np.array([1.0, 0.0, -1.0])
print("new weights:", decay_step(w, grad, rate=0.1, decay=0.5))


# --- tests ---
def test_no_gradient_still_shrinks():
    "With a gradient of 0, every weight shrinks by the same share"
    got = decay_step(np.array([4.0, -2.0]), np.zeros(2), 0.1, 0.5)
    assert not np.allclose(got, [4, -2]), "Nothing shrank. Add decay * w to the slope."
    assert not np.allclose(got, [2, -1]), "Shrunk by decay alone. The rate counts too."
    assert np.allclose(got, [3.8, -1.9]), f"Expected 3.8 and -1.9, got {got}."


def test_both_parts():
    "The gradient and the penalty act together"
    got = decay_step(np.array([4.0]), np.array([1.0]), 0.1, 0.5)
    assert np.allclose(got, [3.7]), f"Expected 4 - 0.1 * (1 + 0.5 * 4) = 3.7: {got}."


def test_no_decay_is_plain_descent():
    "With decay 0 it is the step you know"
    got = decay_step(np.array([4.0]), np.array([1.0]), 0.1, 0.0)
    assert np.allclose(got, [3.9]), f"Expected 3.9, got {got}."


def test_the_old_array_is_untouched():
    "The weights you were given stay as they were"
    w = np.array([4.0])
    decay_step(w, np.array([1.0]), 0.1, 0.5)
    assert w[0] == 4, "You changed w itself. Return a new array instead of using -=."
