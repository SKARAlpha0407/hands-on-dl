"""
title: Flag the odd one
prompt: Finish `alarm_level`, the error that only 5% of normal inputs exceed, and
    `flag`, which marks every input above that level.
hint: Use `np.percentile(errors, 95)`. The errors of one input are added up over its
    values, so sum the squared differences with `axis=1`.
"""

# --- starter ---
import numpy as np


def errors(inputs, rebuilt):
    return np.zeros(len(inputs))  # your code here: one number for each row


def alarm_level(normal_errors):
    return 0.0  # your code here


def flag(new_errors, level):
    return new_errors < level  # check this line


# A made-up rebuilder that knows only rows of about 0.2 in all four places.
rng = np.random.default_rng(19)
normal = 0.2 + 0.05 * rng.standard_normal((200, 4))
odd = normal[:5].copy()
odd[:, 2] = 1.0  # one value stuck at full brightness
usual = np.full(4, 0.2)

level = alarm_level(errors(normal, usual))
print("alarm level:", level)
print("flags on the odd rows:", flag(errors(odd, usual), level))


# --- solution ---
import numpy as np


def errors(inputs, rebuilt):
    return ((inputs - rebuilt) ** 2).sum(axis=1)


def alarm_level(normal_errors):
    return np.percentile(normal_errors, 95)


def flag(new_errors, level):
    return new_errors > level


# A made-up rebuilder that knows only rows of about 0.2 in all four places.
rng = np.random.default_rng(19)
normal = 0.2 + 0.05 * rng.standard_normal((200, 4))
odd = normal[:5].copy()
odd[:, 2] = 1.0  # one value stuck at full brightness
usual = np.full(4, 0.2)

level = alarm_level(errors(normal, usual))
print("alarm level:", level)
print("flags on the odd rows:", flag(errors(odd, usual), level))


# --- tests ---
def test_one_error_for_each_row():
    "Each row gets the sum of its squared differences"
    got = errors(np.array([[1.0, 2.0], [0.0, 0.0]]), np.zeros((2, 2)))
    assert np.shape(got) == (2,), "Return one number for each row: sum with axis=1."
    assert np.allclose(got, [5, 0]), f"Expected 5 and 0, got {got}. Square, then add."


def test_five_in_a_hundred_lie_above():
    "Only 5% of normal errors lie above the level"
    values = np.arange(1000.0)
    share = (values > alarm_level(values)).mean()
    assert np.isclose(share, 0.05, atol=0.002), (
        f"{share:.0%} lie above your level. Take the 95th percentile."
    )


def test_large_errors_are_flagged():
    "An error above the level is flagged, one below is not"
    got = flag(np.array([0.1, 9.0]), 1.0)
    assert list(got) == [False, True], "A large error is the warning: use >."
