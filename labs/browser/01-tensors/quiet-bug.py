"""
title: Find the quiet bug
prompt: These predictions are perfect, so the error should be 0. Print the shapes in
    `mean_squared_error` and find out why it is not. Repair `predict`. Then make
    `mean_squared_error` raise a `ValueError` when the two shapes differ.
hint: Two lists of 3 numbers should give 3 misses. Here `pred` has shape (3, 1), so
    there are 9. Let `predict` multiply by `w` itself, which has shape (2,). For the
    guard, compare `pred.shape` with `target.shape` before you subtract.
"""

# --- starter ---
import numpy as np

# Three walks: distance in km and climb in hundreds of metres.
X = np.array([[1.0, 0.0], [2.0, 1.0], [3.0, 4.0]])
w = np.array([12.0, 10.0])  # minutes for each km, and for each 100 m of climb
minutes = np.array([12.0, 34.0, 76.0])


def predict(X, w):
    return X @ w.reshape(-1, 1)


def mean_squared_error(pred, target):
    return np.mean((pred - target) ** 2)


pred = predict(X, w)
print("predictions:", pred.ravel(), "true minutes:", minutes)
print("error:", round(float(mean_squared_error(pred, minutes)), 1))


# --- solution ---
import numpy as np

# Three walks: distance in km and climb in hundreds of metres.
X = np.array([[1.0, 0.0], [2.0, 1.0], [3.0, 4.0]])
w = np.array([12.0, 10.0])  # minutes for each km, and for each 100 m of climb
minutes = np.array([12.0, 34.0, 76.0])


def predict(X, w):
    return X @ w


def mean_squared_error(pred, target):
    if pred.shape != target.shape:
        raise ValueError(f"shapes differ: {pred.shape} and {target.shape}")
    return np.mean((pred - target) ** 2)


pred = predict(X, w)
print("predictions:", pred.ravel(), "true minutes:", minutes)
print("error:", round(float(mean_squared_error(pred, minutes)), 1))


# --- tests ---
def test_predict_gives_one_number_for_each_walk():
    "Three walks give predictions of shape (3,)"
    shape = np.shape(predict(X, w))
    assert shape == (3,), f"The shape should be (3,), like `minutes`, not {shape}."


def test_perfect_prediction_has_no_error():
    "A perfect prediction has an error of 0"
    pred = np.asarray(predict(X, w))
    assert pred.shape == minutes.shape, "Repair `predict` first."
    error = mean_squared_error(pred, minutes)
    assert np.isclose(error, 0), f"The error should be 0, but it is {error:.1f}."


def test_a_real_miss_still_counts():
    "Misses of 3, 0 and -3 give an error of (9 + 0 + 9) / 3 = 6"
    error = mean_squared_error(minutes + np.array([3.0, 0.0, -3.0]), minutes)
    assert np.isclose(error, 6), f"The error should be 6, but it is {error:.4g}."


def test_different_shapes_are_refused():
    "Shapes (3, 1) and (3,) raise a ValueError"
    try:
        error = mean_squared_error(minutes.reshape(3, 1), minutes)
    except ValueError:
        return
    raise AssertionError(
        f"It returned {error:.1f} without a word. Compare the two shapes, and raise a "
        "ValueError when they differ."
    )
