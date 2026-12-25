"""
title: An optimiser of your own
prompt: Finish `SGD`. Its `step` moves every parameter against its gradient, and
    `zero_grad` forgets the gradients. Change the arrays in place, because the model
    holds the same arrays.
hint: To change an array in place, write `p.value -= ...`. A line that starts with
    `p.value = ...` makes a new array, and the model keeps the old one. In `zero_grad`,
    set `p.grad` to None. In `step`, skip a parameter whose gradient is None.
"""

# --- starter ---
import numpy as np


class Parameter:
    """An array of weights with a place for its gradient, like in PyTorch."""

    def __init__(self, value):
        self.value = np.array(value, dtype=float)
        self.grad = None


class SGD:
    def __init__(self, params, rate):
        self.params = list(params)
        self.rate = rate

    def step(self):
        pass  # your code here

    def zero_grad(self):
        pass  # your code here


# The two walks of lesson 4, with a weight of 0. The slope there is -60.
w = Parameter([0.0])
optimiser = SGD([w], rate=0.1)
w.grad = np.array([-60.0])
optimiser.step()
print("weight after one step:", w.value, "(it should be 6)")
optimiser.zero_grad()
print("gradient after clearing:", w.grad)


# --- solution ---
import numpy as np


class Parameter:
    """An array of weights with a place for its gradient, like in PyTorch."""

    def __init__(self, value):
        self.value = np.array(value, dtype=float)
        self.grad = None


class SGD:
    def __init__(self, params, rate):
        self.params = list(params)
        self.rate = rate

    def step(self):
        for p in self.params:
            if p.grad is not None:
                p.value -= self.rate * p.grad

    def zero_grad(self):
        for p in self.params:
            p.grad = None


# The two walks of lesson 4, with a weight of 0. The slope there is -60.
w = Parameter([0.0])
optimiser = SGD([w], rate=0.1)
w.grad = np.array([-60.0])
optimiser.step()
print("weight after one step:", w.value, "(it should be 6)")
optimiser.zero_grad()
print("gradient after clearing:", w.grad)


# --- tests ---
def pair():
    W, b = Parameter([[1.0, 2.0], [3.0, 4.0]]), Parameter([5.0, 6.0])
    W.grad, b.grad = np.full((2, 2), 10.0), np.array([-10.0, 20.0])
    return W, b


def test_step_moves_every_parameter():
    "One step moves every parameter against its gradient"
    W, b = pair()
    SGD([W, b], rate=0.1).step()
    assert not np.allclose(W.value, [[1, 2], [3, 4]]), (
        "Nothing moved. In `step`, go through self.params and change each value."
    )
    assert not np.allclose(W.value, [[2, 3], [4, 5]]), (
        "The weights went uphill. Subtract rate times gradient."
    )
    assert np.allclose(W.value, [[0, 1], [2, 3]]), "Subtract rate times gradient."
    assert np.allclose(b.value, [6, 4]), "The first one moved, but not the second."


def test_step_changes_the_same_array():
    "The model sees the change, because the array is the same one"
    W, b = pair()
    held_by_the_model = W.value
    SGD([W, b], rate=0.1).step()
    assert np.allclose(held_by_the_model, [[0, 1], [2, 3]]), (
        "The model still holds the old numbers. Write `p.value -= ...`, which changes "
        "the array in place."
    )


def test_zero_grad_forgets():
    "After zero_grad, no gradient is left"
    W, b = pair()
    SGD([W, b], rate=0.1).zero_grad()
    left = [p.grad is not None and np.any(p.grad != 0) for p in (W, b)]
    assert not any(left), "Old gradients are still there. Clear every p.grad."


def test_step_keeps_the_gradient():
    "A step does not clear anything by itself"
    W, b = pair()
    SGD([W, b], rate=0.1).step()
    assert W.grad is not None and np.allclose(W.grad, 10), (
        "The gradient changed during `step`. Leave the clearing to `zero_grad`."
    )


def test_step_without_a_gradient():
    "A parameter without a gradient stays where it is"
    W, b = pair()
    b.grad = None
    try:
        SGD([W, b], rate=0.1).step()
    except TypeError:
        raise AssertionError("Skip a parameter whose gradient is None.") from None
    assert np.allclose(b.value, [5, 6]), "It had no gradient, and it moved anyway."
