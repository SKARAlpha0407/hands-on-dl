"""
title: A lookup is a matrix product
prompt: Finish `one_hot` and `lookup_by_matrix`. Each token number becomes a row of
    zeros with a single 1, and that table times the embedding table has to give the
    same rows as `table[ids]`. Then finish `gradient_rows`, which adds up the gradient
    for each row of the table, when `grad[i]` is the gradient that arrived at position
    `i`.
hint: `np.eye(size)[ids]` picks rows of the identity matrix. For the gradients, a
    token that occurs twice collects both, so go backward with `one_hot(ids, size).T @
    grad`.
"""

# --- starter ---
import numpy as np


def one_hot(ids, size):
    return np.zeros((len(ids), size))  # your code here


def lookup_by_matrix(ids, table):
    return np.zeros((len(ids), table.shape[1]))  # your code here


def gradient_rows(ids, grad, size):
    return np.zeros((size, grad.shape[1]))  # your code here


table = np.array([[0.0, 0.0], [0.5, -1.0], [2.0, 1.0], [-1.0, 3.0]])
ids = np.array([2, 1, 2])
print("table[ids]:", table[ids].tolist())
print("by matrix: ", lookup_by_matrix(ids, table).tolist())


# --- solution ---
import numpy as np


def one_hot(ids, size):
    return np.eye(size)[ids]


def lookup_by_matrix(ids, table):
    return one_hot(ids, len(table)) @ table


def gradient_rows(ids, grad, size):
    return one_hot(ids, size).T @ grad


table = np.array([[0.0, 0.0], [0.5, -1.0], [2.0, 1.0], [-1.0, 3.0]])
ids = np.array([2, 1, 2])
print("table[ids]:", table[ids].tolist())
print("by matrix: ", lookup_by_matrix(ids, table).tolist())


# --- tests ---
def test_one_hot():
    "Each row has a single 1 in the right column"
    got = one_hot(np.array([2, 0]), 3)
    assert np.array_equal(got, [[0, 0, 1], [1, 0, 0]]), (
        f"Row i needs its 1 in column ids[i]. Got {got.tolist()}."
    )


def test_same_as_indexing():
    "The product gives the same rows as table[ids]"
    t = np.arange(10.0).reshape(5, 2)
    got = lookup_by_matrix(np.array([4, 1, 4]), t)
    assert np.allclose(got, t[[4, 1, 4]]), (
        "Multiply one-hot (tokens, size) by the embedding table (size, width)."
    )


def test_repeated_tokens_add_up():
    "A token that occurs twice collects both gradients"
    grad = np.array([[1.0], [10.0], [100.0]])
    got = gradient_rows(np.array([2, 0, 2]), grad, 4)
    assert np.allclose(got, [[10], [0], [101], [0]]), (
        "Row 2 was used twice, so it gets 1 + 100. Unused rows get 0. "
        f"Got {got.ravel().tolist()}."
    )
