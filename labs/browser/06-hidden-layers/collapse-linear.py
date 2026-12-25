"""
title: Melt two layers into one
prompt: Finish `collapse`, so that a single layer with `W` and `b` gives the same scores
    as two dense layers with nothing between them. The example has weights of shape
    `(2, 3)` and `(3, 2)`. Which shape does `W` need?
hint: Write out `(X @ W1 + b1) @ W2 + b2` and multiply the brackets away. The part that
    X meets is the new `W`. What is left over is the new `b`, and `b1` is in there too.
"""

# --- starter ---
import numpy as np

W1 = np.array([[1.0, 2.0, 0.0], [0.0, -1.0, 3.0]])
b1 = np.array([1.0, 0.0, -2.0])
W2 = np.array([[2.0, 0.0], [1.0, 1.0], [0.0, -1.0]])
b2 = np.array([5.0, 0.0])


def collapse(W1, b1, W2, b2):
    W = np.zeros((W1.shape[0], W2.shape[1]))  # your code here
    b = np.zeros(W2.shape[1])  # your code here
    return W, b


X = np.array([[1.0, 1.0], [0.0, 2.0]])
W, b = collapse(W1, b1, W2, b2)
print("two layers:", ((X @ W1 + b1) @ W2 + b2).tolist())
print("one layer: ", (X @ W + b).tolist())


# --- solution ---
import numpy as np

W1 = np.array([[1.0, 2.0, 0.0], [0.0, -1.0, 3.0]])
b1 = np.array([1.0, 0.0, -2.0])
W2 = np.array([[2.0, 0.0], [1.0, 1.0], [0.0, -1.0]])
b2 = np.array([5.0, 0.0])


def collapse(W1, b1, W2, b2):
    W = W1 @ W2
    b = b1 @ W2 + b2
    return W, b


X = np.array([[1.0, 1.0], [0.0, 2.0]])
W, b = collapse(W1, b1, W2, b2)
print("two layers:", ((X @ W1 + b1) @ W2 + b2).tolist())
print("one layer: ", (X @ W + b).tolist())


# --- tests ---
def random_pair(seed, d=4, units=6, K=3):
    rng = np.random.default_rng(seed)
    pair = (
        rng.normal(size=(d, units)),
        rng.normal(size=units),
        rng.normal(size=(units, K)),
        rng.normal(size=K),
    )
    return rng.normal(size=(20, d)), pair


def test_the_weights_have_the_right_shape():
    "W goes straight from the inputs to the scores"
    _, pair = random_pair(0)
    W, b = collapse(*pair)
    assert np.shape(W) == (4, 3), (
        f"4 inputs and 3 scores need W of shape (4, 3), not {np.shape(W)}."
    )
    assert np.shape(b) == (3,), f"b holds one number per score, not {np.shape(b)}."


def test_the_weights_are_the_product():
    "Without any bias, one layer matches two"
    X, (W1, b1, W2, b2) = random_pair(1)
    W, _ = collapse(W1, b1 * 0, W2, b2 * 0)
    assert np.any(W), "W is still all zeros. Combine W1 and W2 into one table."
    assert np.allclose(X @ W, X @ W1 @ W2), (
        "The weights are off. X meets W1 first and W2 second, so keep that order."
    )


def test_the_first_bias_passes_through_the_second_layer():
    "With the biases, one layer still matches two"
    _, (W1, b1, W2, b2) = random_pair(2)
    _, b = collapse(W1, b1, W2, b2)
    assert not np.allclose(b, b2), (
        "Only b2 is in there. The first bias still has to go through the second layer."
    )
    assert np.allclose(b, b1 @ W2 + b2), (
        "The bias is off. b1 comes out of the first layer, so W2 multiplies it too."
    )


def test_the_same_scores_for_any_input():
    "The scores agree for 20 random rows"
    X, (W1, b1, W2, b2) = random_pair(3)
    W, b = collapse(W1, b1, W2, b2)
    assert np.allclose(X @ W + b, (X @ W1 + b1) @ W2 + b2), (
        "One layer and two layers disagree."
    )
