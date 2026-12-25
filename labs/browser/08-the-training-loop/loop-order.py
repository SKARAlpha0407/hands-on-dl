"""
title: Find the missing line
prompt: This loop trains on the two walks of lesson 4, and the best weight is 12. Run
    it. The weight shoots past 12 and does not settle. One line is missing. Put it where
    it belongs.
hint: As in PyTorch, `backward` adds to `model.grad`. Print `model.grad` after each call
    and compare it with the table in lesson 4, where the slopes were -60 and -30. Then
    call `model.zero_grad()` once in every step, before `backward`.
"""

# --- starter ---
import numpy as np


class Model:
    """Time is w times distance. It keeps its gradient, as a PyTorch model does."""

    def __init__(self):
        self.w = 0.0
        self.grad = 0.0

    def predict(self, km):
        return self.w * km

    def backward(self, km, miss):
        self.grad += 2 * np.mean(miss * km)  # adds to what is already there

    def zero_grad(self):
        self.grad = 0.0


def train(model, km, minutes, rate, steps):
    path = [model.w]
    for step in range(steps):
        pred = model.predict(km)
        miss = pred - minutes
        model.backward(km, miss)
        model.w = model.w - rate * model.grad
        path.append(model.w)
    return path


km = np.array([1.0, 2.0])
minutes = np.array([12.0, 24.0])
path = train(Model(), km, minutes, rate=0.1, steps=8)
print("weights:", " ".join(f"{w:.2f}" for w in path))


# --- solution ---
import numpy as np


class Model:
    """Time is w times distance. It keeps its gradient, as a PyTorch model does."""

    def __init__(self):
        self.w = 0.0
        self.grad = 0.0

    def predict(self, km):
        return self.w * km

    def backward(self, km, miss):
        self.grad += 2 * np.mean(miss * km)  # adds to what is already there

    def zero_grad(self):
        self.grad = 0.0


def train(model, km, minutes, rate, steps):
    path = [model.w]
    for step in range(steps):
        model.zero_grad()
        pred = model.predict(km)
        miss = pred - minutes
        model.backward(km, miss)
        model.w = model.w - rate * model.grad
        path.append(model.w)
    return path


km = np.array([1.0, 2.0])
minutes = np.array([12.0, 24.0])
path = train(Model(), km, minutes, rate=0.1, steps=8)
print("weights:", " ".join(f"{w:.2f}" for w in path))


# --- tests ---
def walk(steps, model=None):
    km, minutes = np.array([1.0, 2.0]), np.array([12.0, 24.0])
    return train(model or Model(), km, minutes, rate=0.1, steps=steps)


def test_the_weight_moves():
    "The first step still goes from 0 to 6"
    path = walk(1)
    assert path[-1] != 0, (
        "The weight never moves. You clear the gradient after `backward` and before "
        "the update, so there is nothing left to step with."
    )
    assert np.isclose(path[-1], 6), f"The first step should end at 6, not {path[-1]}."


def test_the_second_step_uses_a_fresh_slope():
    "The second step ends at 9, as in the table of lesson 4"
    path = walk(2)
    assert not np.isclose(path[-1], 15), (
        "The second step used -60 - 30 = -90, the old slope and the new one together. "
        "Clear the gradient in every step."
    )
    assert np.isclose(path[-1], 9), f"Two steps should end at 9, not {path[-1]}."


def test_it_settles():
    "After 30 steps the weight has settled at 12"
    w = walk(30)[-1]
    assert np.isclose(w, 12, atol=1e-3), f"The weight should be 12, but it is {w:.2f}."


def test_a_gradient_left_by_somebody_else():
    "An old gradient from before the loop does no harm"
    model = Model()
    model.grad = 500.0  # left behind by an earlier experiment
    path = walk(1, model)
    assert np.isclose(path[-1], 6), (
        "The loop started with an old gradient. Clear at the top of the step, before "
        "`backward`, and not only at the end."
    )
