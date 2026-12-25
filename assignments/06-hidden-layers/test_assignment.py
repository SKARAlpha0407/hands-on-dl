"""Tests for "An MLP from raw matrices". They work for PyTorch and for TensorFlow."""

import ast
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_moons

# Our own answer scores 0.96 to 0.97. No straight line gets above 0.88 on these points.
PASS_MARK = 0.93


@pytest.fixture(scope="module")
def tensor(request):
    """Turns numbers into a tensor of the chosen framework: float32, or int64."""
    if request.config.getoption("framework") == "pytorch":
        import torch

        return lambda a: torch.tensor(
            np.asarray(a),
            dtype=torch.int64 if np.asarray(a).dtype.kind == "i" else torch.float32,
        )
    import tensorflow as tf

    return lambda a: tf.constant(
        np.asarray(a), tf.int64 if np.asarray(a).dtype.kind == "i" else tf.float32
    )


def numbers(value):
    """The numbers in a tensor or a variable of either framework, as an array."""
    return np.asarray(value.detach() if hasattr(value, "detach") else value)


def plain(params):
    return [(numbers(W), numbers(b)) for W, b in params]


# --- count_params --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sizes", "right"),
    [([2, 2], 6), ([2, 16, 2], 82), ([2, 16, 16, 16, 2], 626), ([64, 32, 10], 2410)],
)
def test_count_params(impl, sizes, right):
    # [2, 16, 2] by hand: 2 * 16 + 16 = 48, then 16 * 2 + 2 = 34, and 48 + 34 = 82.
    found = impl.count_params(sizes)
    weights = sum(a * b for a, b in zip(sizes[:-1], sizes[1:]))
    assert found != weights, f"{weights} are the weights. Every unit has a bias too."
    assert found == right, f"{sizes} has {right} parameters, not {found}."


# --- init_params ---------------------------------------------------------------------


def test_one_pair_for_each_layer(impl):
    params = plain(impl.init_params([2, 16, 8, 3], seed=0))
    shapes = [(W.shape, b.shape) for W, b in params]
    right = [((2, 16), (16,)), ((16, 8), (8,)), ((8, 3), (3,))]
    assert shapes == right, f"[2, 16, 8, 3] needs the shapes {right}, not {shapes}."


def test_the_start_is_small_and_random(impl):
    [(W, b)] = plain(impl.init_params([200, 100], seed=0))
    assert not np.allclose(W, W[:, :1]), (
        "All units start with the same weights, so training can never tell them apart."
    )
    assert abs(W.mean()) < 0.02, f"The weights average {W.mean():.2f}, but should be 0."
    assert 0.45 < W.std() < 0.55, f"Their spread is {W.std():.2f}, and SPREAD is 0.5."
    assert np.all(b == 0), "The biases should start at 0."


def test_every_layer_draws_its_own_numbers(impl):
    first, second = plain(impl.init_params([5, 5, 5], seed=0))
    assert not np.allclose(first[0], second[0]), (
        "Two layers hold the same numbers. Make one generator, before the loop."
    )


def test_the_seed_decides_the_start(impl):
    def start(seed):
        return plain(impl.init_params([3, 4, 2], seed))[0][0]

    assert np.array_equal(start(3), start(3)), "The same seed gave other numbers."
    assert not np.allclose(start(3), start(4)), "Two seeds gave the same numbers."


# --- forward -------------------------------------------------------------------------


def test_forward_matches_the_sum_by_hand(impl, tensor):
    # Two units: z1 = (1 - 3, 3 - 1) = (-2, 2), so a1 = (0, 2). The scores are
    # 0 * 1 + 2 * 1 + 1 = 3 and 0 * 0 + 2 * (-2) + 0 = -4.
    W1, b1 = tensor([[1.0, -1.0], [-1.0, 1.0]]), tensor([0.0, 0.0])
    W2, b2 = tensor([[1.0, 0.0], [1.0, -2.0]]), tensor([1.0, 0.0])
    scores = numbers(impl.forward([(W1, b1), (W2, b2)], tensor([[1.0, 3.0]])))
    assert scores.shape == (1, 2), f"One row and two scores, not {scores.shape}."
    assert not np.allclose(scores, [[3, 0]]), (
        "The second score should be negative. Leave the ReLU out after the last layer."
    )
    assert not np.allclose(scores, [[1, -4]]), (
        "The hidden values are still negative somewhere. Put a ReLU after layer one."
    )
    assert np.allclose(scores, [[3, -4]]), f"The scores are {scores[0]}, not [3, -4]."


@pytest.mark.parametrize("sizes", [[4, 3], [4, 6, 3], [4, 6, 5, 7, 3]])
def test_forward_matches_a_reference(impl, tensor, sizes):
    rng = np.random.default_rng(len(sizes))
    layers = [
        (rng.normal(size=(inputs, units)), rng.normal(size=units))
        for inputs, units in zip(sizes[:-1], sizes[1:])
    ]
    X = rng.normal(size=(20, 4))
    right = X
    for number, (W, b) in enumerate(layers, start=1):
        right = right @ W + b
        if number < len(layers):
            right = np.maximum(0, right)
    params = [(tensor(W), tensor(b)) for W, b in layers]
    scores = numbers(impl.forward(params, tensor(X)))
    assert np.allclose(scores, right, atol=1e-4), (
        f"With the sizes {sizes} the scores are off. Every layer adds its bias, and a "
        "ReLU follows every layer but the last."
    )


# --- collapse ------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1000, 2000])
def test_one_layer_replaces_the_pair(impl, tensor, seed):
    rng = np.random.default_rng(seed)
    W1, b1 = rng.normal(size=(4, 6)), rng.normal(size=6)
    W2, b2 = rng.normal(size=(6, 3)), rng.normal(size=3)
    X = rng.normal(size=(50, 4))
    W, b = map(numbers, impl.collapse(*map(tensor, (W1, b1, W2, b2))))
    assert W.shape == (4, 3), f"4 inputs and 3 scores need (4, 3), not {W.shape}."
    assert b.shape == (3,), f"b should have the shape (3,), not {b.shape}."
    assert np.allclose(W, W1 @ W2, atol=1e-4), "W is off. X meets W1 first, then W2."
    assert not np.allclose(b, b2, atol=1e-4), "b1 got lost on the way."
    assert np.allclose(X @ W + b, (X @ W1 + b1) @ W2 + b2, atol=1e-4), (
        "The biases are off. b1 has to go through the second layer as well."
    )


# --- train_moons ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def moons():
    """500 points for training, and 1,000 that the network never sees."""
    X, y = make_moons(1500, noise=0.2, random_state=0)
    return X[:500], y[:500], X[500:], y[500:]


@pytest.mark.parametrize("seed", [0, 1000, 2000])
def test_it_beats_every_straight_line(impl, tensor, moons, seed):
    X, y, X_held, y_held = moons
    params = impl.train_moons(tensor(X), tensor(y), seed)
    scores = numbers(impl.forward(params, tensor(X_held)))
    assert scores.shape == (1000, 2), f"Two scores for each point, not {scores.shape}."
    accuracy = np.mean(scores.argmax(axis=1) == y_held)
    assert accuracy >= PASS_MARK, (
        f"The held-out accuracy is {accuracy:.3f}, and the pass mark is {PASS_MARK}. "
        "The best straight line stops at 0.87. Try more hidden units, more steps or "
        "another rate, and look at the loss on the way."
    )


def test_training_repeats_with_the_same_seed(impl, tensor, moons):
    X, y, *_ = moons

    def first_weights(seed):
        return plain(impl.train_moons(tensor(X), tensor(y), seed))[0][0]

    one, again, other = first_weights(7), first_weights(7), first_weights(8)
    assert np.allclose(one, again, atol=1e-3), "The same seed gave another network."
    assert not np.allclose(one, other, atol=1e-3), "The seed is not used at all."


def test_nothing_ready_made(impl):
    code = ast.walk(ast.parse(Path(impl.__file__).read_text(encoding="utf-8")))
    words = {word for node in code for word in names_in(node)}
    ready = {"optim", "optimizers", "layers", "Linear", "linear", "Dense", "Sequential"}
    found = ", ".join(sorted(words & ready))
    assert not found, f"Build it from raw matrices, without {found}."


def names_in(node):
    """Every name an import or an attribute mentions: torch.optim gives "optim"."""
    if isinstance(node, ast.Attribute):
        return [node.attr]
    if isinstance(node, ast.Import | ast.ImportFrom):
        paths = [getattr(node, "module", None) or "", *(a.name for a in node.names)]
        return [word for path in paths for word in path.split(".")]
    return []
