"""
title: A direct way back
prompt: A network is a chain of 30 blocks and `slopes` holds the slope of each block's
    layers. Without skips the gradient at the start is the product of the slopes.
    A block with a skip outputs x + F(x), so its slope is 1 plus that of F. Finish both.
hint: `np.prod` multiplies all the entries of an array. For the skip version, add 1 to
    every slope before you multiply.
"""

# --- starter ---
import numpy as np


def gradient_plain(slopes):
    return 0.0  # your code here


def gradient_skip(slopes):
    return 0.0  # your code here


for slope in (0.01, 0.1, -0.1):
    slopes = np.full(30, slope)
    plain, skip = gradient_plain(slopes), gradient_skip(slopes)
    print(f"slope {slope:5.2f}: plain {plain:9.2e}   with skips {skip:9.2e}")

# --- solution ---
import numpy as np


def gradient_plain(slopes):
    return np.prod(slopes)


def gradient_skip(slopes):
    return np.prod(1 + np.asarray(slopes))


for slope in (0.01, 0.1, -0.1):
    slopes = np.full(30, slope)
    plain, skip = gradient_plain(slopes), gradient_skip(slopes)
    print(f"slope {slope:5.2f}: plain {plain:9.2e}   with skips {skip:9.2e}")


# --- tests ---
def test_the_chain_multiplies():
    "Three blocks with slopes 2, 3 and 4 give 24"
    g = gradient_plain(np.array([2.0, 3.0, 4.0]))
    assert not np.isclose(g, 9), "Slopes along one path are multiplied, not added."
    assert np.isclose(g, 24), f"2 × 3 × 4 is 24, not {g}."


def test_each_skip_adds_one_before_multiplying():
    "With skips the same three slopes give 3 × 4 × 5 = 60"
    g = gradient_skip(np.array([2.0, 3.0, 4.0]))
    assert not np.isclose(g, 25), "You added 1 to the product. Add 1 to every slope."
    assert np.isclose(g, 60), f"(1 + 2) × (1 + 3) × (1 + 4) is 60, not {g}."


def test_dead_layers_do_not_stop_the_gradient():
    "Layers with slope 0 pass nothing, but the skip passes everything"
    zero = np.zeros(30)
    assert np.isclose(gradient_skip(zero), 1), "30 factors of 1 + 0 give 1."
    assert np.isclose(gradient_plain(zero), 0), "30 factors of 0 give 0."
