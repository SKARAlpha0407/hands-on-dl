"""
title: Predict for every walk at once
prompt: Finish `predict`. Each row of `X` is a walk with two features, the distance and
    the climb. Use one matrix product, and no loop. Then add a fourth walk to `X`.
hint: `X @ w` multiplies each feature by its own weight and adds up the results, one
    number for each row. After that, add `b`.
"""

# --- starter ---
import numpy as np


def predict(X, w, b):
    return np.zeros(len(X))  # your code here


X = np.array(
    [
        [1.0, 0.0],  # 1 km on flat ground
        [2.0, 3.0],  # 2 km, and 300 m up
        [3.0, 1.0],  # 3 km, and 100 m up
    ]
)
w = np.array([12.0, 10.0])  # minutes for each km, minutes for each 100 m of climb
b = 30.0  # minutes for tea
print("shapes:", X.shape, w.shape)
print("minutes:", predict(X, w, b))


# --- solution ---
import numpy as np


def predict(X, w, b):
    return X @ w + b


X = np.array(
    [
        [1.0, 0.0],  # 1 km on flat ground
        [2.0, 3.0],  # 2 km, and 300 m up
        [3.0, 1.0],  # 3 km, and 100 m up
    ]
)
w = np.array([12.0, 10.0])  # minutes for each km, minutes for each 100 m of climb
b = 30.0  # minutes for tea
print("shapes:", X.shape, w.shape)
print("minutes:", predict(X, w, b))


# --- tests ---
WALKS = np.array([[1.0, 0.0], [2.0, 3.0], [3.0, 1.0]])
WEIGHTS = np.array([12.0, 10.0])


def test_one_number_for_each_walk():
    "Three walks give three predictions, with shape (3,)"
    pred = predict(WALKS, WEIGHTS, 30.0)
    assert np.shape(pred) != (3, 2), (
        "You have a number for every feature. `*` multiplies them one by one, while "
        "`@` also adds them up for each walk."
    )
    assert np.shape(pred) == (3,), f"The shape should be (3,), not {np.shape(pred)}."


def test_the_numbers_by_hand():
    "2 km and 300 m up take 24 + 30 + 30 = 84 minutes"
    pred = predict(WALKS, WEIGHTS, 30.0)
    assert np.any(pred), "Every prediction is still 0. Replace `np.zeros(len(X))`."
    assert not np.allclose(pred, [12, 54, 46]), (
        "The tea is missing. Add `b` after the matrix product."
    )
    assert np.allclose(pred, [42, 84, 76]), f"It should be 42, 84, 76, not {pred}."


def test_other_numbers_of_features():
    "It also works for five walks with four features"
    X = np.arange(20.0).reshape(5, 4)
    pred = predict(X, np.array([1.0, 0.0, -1.0, 2.0]), 0.5)
    assert np.allclose(pred, X[:, 0] - X[:, 2] + 2 * X[:, 3] + 0.5), (
        "This is wrong for four features. Let the matrix product use all of them."
    )


def test_without_any_features():
    "With all weights at 0, everybody gets the bias"
    pred = predict(WALKS, np.zeros(2), 30.0)
    assert np.allclose(pred, 30), f"Everybody should get 30, not {pred}."
