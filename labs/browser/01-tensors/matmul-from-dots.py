"""
title: A matrix product out of dot products
prompt: Finish `dot` with a loop over the pairs. Then finish `matrix_product`, which
    fills each cell with the dot product of one row of A and one column of B. Do not
    use `@` or `np.dot`.
hint: Row i of A is `A[i]`, and column j of B is `B[:, j]`. The cell in row i and
    column j of the result is their dot product.
"""

# --- starter ---
import numpy as np

# Four tiny pictures of three pixels, and two sets of three multipliers.
X = np.array([[2.0, 0.0, 3.0], [1.0, 4.0, 1.0], [5.0, 0.0, 0.0], [0.0, 2.0, 2.0]])
W = np.array([[1.0, 1.0], [1.0, 0.0], [1.0, -1.0]])


def dot(a, b):
    total = 0.0
    # your code here: multiply pair by pair and add up
    return total


def matrix_product(A, B):
    result = np.zeros((A.shape[0], B.shape[1]))
    # your code here: one dot product for each cell
    return result


print("first row of X with second column of W:", dot(X[0], W[:, 1]))
print(matrix_product(X, W))


# --- solution ---
import numpy as np

# Four tiny pictures of three pixels, and two sets of three multipliers.
X = np.array([[2.0, 0.0, 3.0], [1.0, 4.0, 1.0], [5.0, 0.0, 0.0], [0.0, 2.0, 2.0]])
W = np.array([[1.0, 1.0], [1.0, 0.0], [1.0, -1.0]])


def dot(a, b):
    total = 0.0
    for a_value, b_value in zip(a, b):
        total += a_value * b_value
    return total


def matrix_product(A, B):
    result = np.zeros((A.shape[0], B.shape[1]))
    for i in range(A.shape[0]):
        for j in range(B.shape[1]):
            result[i, j] = dot(A[i], B[:, j])
    return result


print("first row of X with second column of W:", dot(X[0], W[:, 1]))
print(matrix_product(X, W))


# --- tests ---
def test_dot_by_hand():
    "(2, 0, 3) and (1, 0, -1) give 2 + 0 - 3 = -1"
    value = dot(np.array([2.0, 0.0, 3.0]), np.array([1.0, 0.0, -1.0]))
    assert np.ndim(value) == 0, "A dot product is one number, not a list."
    assert value != 0, "It is still 0. Add a loop that adds up the products."
    assert value != -3, "Only the last pair was counted. Use += to add up."
    assert np.isclose(value, -1), f"It should be -1, but it is {value:.4g}."


def test_dot_with_other_lengths():
    "It works for lists of any length"
    a, b = np.arange(1.0, 8.0), np.arange(7.0, 0.0, -1.0)
    assert np.isclose(dot(a, b), 84), f"It should be 84, but it is {dot(a, b):.4g}."


def test_product_matches_numpy():
    "The result matches NumPy's own X @ W"
    result = np.asarray(matrix_product(X, W))
    assert result.shape == (4, 2), f"The shape should be (4, 2), not {result.shape}."
    assert not np.allclose(result, 0), "Every cell is still 0. Fill them in a loop."
    assert np.allclose(result, X @ W), f"Row 0 should be {(X @ W)[0]}, not {result[0]}."


def test_order_matters():
    "It works when both tables are square, where a mix-up raises no error"
    A, B = np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[0.0, 1.0], [5.0, 0.0]])
    result = matrix_product(A, B)
    assert not np.allclose(result, A @ B.T), (
        "This uses the rows of B. Take its columns: B[:, j]."
    )
    assert np.allclose(result, A @ B), "Pair the rows of A with the columns of B."
