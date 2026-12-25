"""
title: Write dropout
prompt: Finish `dropout`. In training, set each value to 0 with probability `rate`
    and divide the survivors by `1 - rate`, so that the average stays the same. In
    evaluation, return `x` unchanged.
hint: `rng.random(x.shape) >= rate` is True with probability `1 - rate`.
"""

# --- starter ---
import numpy as np


def dropout(x, rate, training, rng):
    keep = rng.random(x.shape) >= rate
    return x * keep  # your code here: scaling and evaluation mode


x = np.ones(10)
print("training:  ", dropout(x, 0.5, True, np.random.default_rng(1)))
print("evaluation:", dropout(x, 0.5, False, np.random.default_rng(1)))

# --- solution ---
import numpy as np


def dropout(x, rate, training, rng):
    if not training:
        return x
    keep = rng.random(x.shape) >= rate
    return x * keep / (1 - rate)


x = np.ones(10)
print("training:  ", dropout(x, 0.5, True, np.random.default_rng(1)))
print("evaluation:", dropout(x, 0.5, False, np.random.default_rng(1)))


# --- tests ---
def run(rate, training, seed=0):
    return dropout(np.ones((200, 100)), rate, training, np.random.default_rng(seed))


def test_evaluation_changes_nothing():
    "In evaluation mode the input comes back unchanged"
    assert np.allclose(run(0.5, False), 1), "With training=False, return x as it is."


def test_the_average_stays():
    "In training mode the average stays about the same"
    mean = run(0.2, True).mean()
    assert abs(mean - 1) < 0.02, (
        f"The average of ones became {mean:.2f}. Divide the survivors by 1 - rate."
    )


def test_the_right_share_is_dropped():
    "A rate of 0.2 sets about a fifth to 0"
    share = (run(0.2, True) == 0).mean()
    assert abs(share - 0.2) < 0.02, f"{share:.2f} of the values are 0, not 0.20."


def test_a_new_mask_each_time():
    "Two calls with one generator give two different masks"
    rng = np.random.default_rng(3)
    first = dropout(np.ones(100), 0.5, True, rng)
    second = dropout(np.ones(100), 0.5, True, rng)
    assert not np.array_equal(first, second), "Draw a new mask from rng on every call."
