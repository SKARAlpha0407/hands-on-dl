"""
title: Same inputs, same outputs
prompt: Finish `parity`. It gets the outputs of the old and the new model for the same
    inputs. Return three things: whether every difference is within `tol`, the largest
    difference, and the row where it is.
hint: `gap = np.abs(new - old)`, then `gap.max()` and `gap.argmax()`.
"""

# --- starter ---
import numpy as np


def parity(old, new, tol):
    """Returns (passed, worst, row)."""
    return True, 0.0, 0  # your code here


old = np.array([2.0, -1.0, 0.5, 1000.0])
new = np.array([2.000001, -1.0, 0.53, 1000.0001])
print(parity(old, new, 0.001))

# --- solution ---
import numpy as np


def parity(old, new, tol):
    """Returns (passed, worst, row)."""
    gap = np.abs(new - old)
    row = int(gap.argmax())
    worst = float(gap[row])
    return worst <= tol, worst, row


old = np.array([2.0, -1.0, 0.5, 1000.0])
new = np.array([2.000001, -1.0, 0.53, 1000.0001])
print(parity(old, new, 0.001))


# --- tests ---
def test_one_bad_row_fails():
    "One row out of many is enough to fail"
    old = np.zeros(1000)
    new = old.copy()
    new[7] = 0.5
    passed, worst, row = parity(old, new, 0.01)
    assert not passed, (
        "One row differs by 0.5, so this must fail. Do not average the differences."
    )
    assert np.isclose(worst, 0.5) and row == 7, (
        f"The worst difference is 0.5 in row 7, not {worst} in row {row}."
    )


def test_negative_differences_count():
    "A new output that is too low is just as wrong"
    passed, worst, row = parity(np.array([1.0, 1.0]), np.array([1.0, 0.0]), 0.1)
    assert not passed and np.isclose(worst, 1) and row == 1, (
        "The second output fell from 1 to 0. Take the absolute value of the difference."
    )


def test_rounding_passes():
    "Tiny rounding differences pass"
    old = np.array([0.3, 5.0])
    passed = parity(old, old + 1e-7, 1e-5)[0]
    assert passed, (
        "A difference of 0.0000001 is within 0.00001. Do not ask for exact equality."
    )
