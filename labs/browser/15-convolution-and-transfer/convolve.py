"""
title: Write the convolution
prompt: Finish `convolve` with two loops. At each position, multiply the patch by
    the filter cell for cell and add up. The output of the worked example is three
    rows of 3, 3 and 0.
hint: The output has `len(picture) - len(filt) + 1` rows. The patch is `picture[r :
    r + k, c : c + k]`.
"""

# --- starter ---
import numpy as np


def convolve(picture, filt):
    """Slide the square filter over the picture, one cell at a time, no padding."""
    k = len(filt)
    out = np.zeros((picture.shape[0] - k + 1, picture.shape[1] - k + 1))
    # your loops here
    return out


picture = np.array([[0, 0, 1, 1, 1]] * 5)
edge = np.array([[-1, 0, 1]] * 3)
print(convolve(picture, edge))

# --- solution ---
import numpy as np


def convolve(picture, filt):
    """Slide the square filter over the picture, one cell at a time, no padding."""
    k = len(filt)
    out = np.zeros((picture.shape[0] - k + 1, picture.shape[1] - k + 1))
    for row in range(out.shape[0]):
        for column in range(out.shape[1]):
            patch = picture[row : row + k, column : column + k]
            out[row, column] = np.sum(patch * filt)
    return out


picture = np.array([[0, 0, 1, 1, 1]] * 5)
edge = np.array([[-1, 0, 1]] * 3)
print(convolve(picture, edge))


# --- tests ---
def test_worked_example():
    "The vertical edge gives rows of 3, 3 and 0"
    out = convolve(picture, edge)
    assert np.any(out), "The output is all zeros. Fill it in the two loops."
    assert np.array_equal(out, [[3, 3, 0]] * 3), f"Expected rows 3 3 0, got {out}."


def test_the_filter_is_not_flipped():
    "Each filter cell meets the picture cell at the same place"
    spot = np.zeros((2, 2))
    spot[0, 0] = 1
    out = convolve(spot, np.array([[1, 2], [3, 4]]))
    assert out[0, 0] == 1, "Multiply the patch by the filter as it is, do not turn it."


def test_a_picture_that_is_not_square():
    "Rows and columns are counted separately"
    out = convolve(np.ones((4, 6)), np.ones((3, 3)))
    assert out.shape == (2, 4), f"A 4 by 6 picture gives 2 by 4, not {out.shape}."
    assert np.all(out == 9), "Nine ones add up to 9 at every position."
