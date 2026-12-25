"""
title: Keep the signal alive
prompt: Random data goes through 30 layers with ReLU, each 100 neurons wide. Finish
    `weight_scale` so that the signal that arrives is about as large as the one that
    went in. Run it first, and try 0.1 and 0.2 by hand.
hint: The variance of the weights should be 2 divided by the number of inputs. A scale
    is a standard deviation, so take the square root.
"""

# --- starter ---
import numpy as np


def weight_scale(n_in):
    """The standard deviation for the weights of a ReLU layer with n_in inputs."""
    return 0.05  # your code here


def size_after(scale, width=100, layers=30):
    """The typical size (root mean square) of what layer 30 hands on."""
    rng = np.random.default_rng(13)
    a = rng.standard_normal((500, width))
    for layer in range(layers):
        W = rng.standard_normal((width, width)) * scale
        a = np.maximum(a @ W, 0)
    return np.sqrt(np.mean(a**2))


print(f"size after 30 layers: {size_after(weight_scale(100)):.2e}")

# --- solution ---
import numpy as np


def weight_scale(n_in):
    """The standard deviation for the weights of a ReLU layer with n_in inputs."""
    return np.sqrt(2 / n_in)


def size_after(scale, width=100, layers=30):
    """The typical size (root mean square) of what layer 30 hands on."""
    rng = np.random.default_rng(13)
    a = rng.standard_normal((500, width))
    for layer in range(layers):
        W = rng.standard_normal((width, width)) * scale
        a = np.maximum(a @ W, 0)
    return np.sqrt(np.mean(a**2))


print(f"size after 30 layers: {size_after(weight_scale(100)):.2e}")


# --- tests ---
def test_a_layer_of_100_inputs():
    "100 inputs need a scale of about 0.141"
    s = weight_scale(100)
    assert not np.isclose(s, 0.02), "0.02 is the variance, 2 / 100. Take its root."
    assert not np.isclose(s, 0.1), (
        "That is 1 / root(n). ReLU needs a variance of 2 / n."
    )
    assert np.isclose(s, np.sqrt(2 / 100)), f"Expected about 0.141, not {s}."


def test_it_follows_the_number_of_inputs():
    "400 inputs need half the scale of 100 inputs"
    assert np.isclose(weight_scale(400), np.sqrt(2 / 400)), "Use n_in in the rule."


def test_the_signal_arrives():
    "After 30 layers the size is between 0.1 and 10"
    for width in (50, 200):
        size = size_after(weight_scale(width), width)
        assert 0.1 < size < 10, f"With {width} neurons the signal ends at {size:.1e}."
