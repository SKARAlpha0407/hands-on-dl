"""
title: Across the row or down the column
prompt: Each row of `A` is one example and each column one feature. Finish both
    functions. Each takes a mean and a variance, subtracts the mean, and divides by
    the root of variance plus `eps`. They differ only in the axis.
hint: In NumPy, `axis=0` runs down the rows and gives one number for each column.
    `keepdims=True` keeps the shape ready for the subtraction.
"""

# --- starter ---
import numpy as np


def batch_norm(A, eps=1e-5):
    return A  # your code here: one mean and variance for each column


def layer_norm(A, eps=1e-5):
    return A  # your code here: one mean and variance for each row


A = np.array([[1.0, 10.0, 100.0], [3.0, 30.0, 500.0]])
print("batch norm")
print(np.round(batch_norm(A), 2))
print("layer norm")
print(np.round(layer_norm(A), 2))

# --- solution ---
import numpy as np


def batch_norm(A, eps=1e-5):
    return (A - A.mean(axis=0)) / np.sqrt(A.var(axis=0) + eps)


def layer_norm(A, eps=1e-5):
    mean = A.mean(axis=1, keepdims=True)
    return (A - mean) / np.sqrt(A.var(axis=1, keepdims=True) + eps)


A = np.array([[1.0, 10.0, 100.0], [3.0, 30.0, 500.0]])
print("batch norm")
print(np.round(batch_norm(A), 2))
print("layer norm")
print(np.round(layer_norm(A), 2))


# --- tests ---
def data():
    return np.array([[1.0, 2.0, 6.0, 7.0], [3.0, 8.0, 4.0, 1.0], [9.0, 5.0, 2.0, 0.0]])


def test_batch_norm_works_down_columns():
    "Every column ends with mean 0 and spread 1"
    out = batch_norm(data())
    assert np.allclose(out.mean(axis=0), 0), "Take the mean down each column (axis=0)."
    assert np.allclose(out.std(axis=0), 1, atol=1e-3), (
        "Divide by the root of var + eps."
    )


def test_layer_norm_works_along_rows():
    "Every row ends with mean 0 and spread 1"
    out = layer_norm(data())
    assert out.shape == (3, 4), "Keep the shape. Did you forget keepdims=True?"
    assert np.allclose(out.mean(axis=1), 0), "Take the mean along each row (axis=1)."
    assert np.allclose(out.std(axis=1), 1, atol=1e-3), (
        "Divide by the root of var + eps."
    )


def test_one_row_does_not_need_the_others():
    "Layer norm gives a row the same result alone"
    alone = layer_norm(data()[:1])
    assert np.allclose(alone, layer_norm(data())[:1]), "A row may only use itself."
    assert not np.allclose(alone, data()[:1]), "Finish layer_norm first."


def test_eps_sits_inside_the_root():
    "A column that never changes gives 0, and eps is added to the variance"
    out = batch_norm(np.array([[5.0, 0.0], [5.0, 2.0]]), eps=3.0)
    assert np.allclose(out, [[0, -0.5], [0, 0.5]]), "Divide by sqrt(var + eps)."
