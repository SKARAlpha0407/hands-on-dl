"""Tests for "A small tensor toolkit". They work for PyTorch and for TensorFlow."""

import ast
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def tensor(request):
    """Turns NumPy arrays into tensors of the chosen framework. The type stays."""
    if request.config.getoption("framework") == "pytorch":
        import torch

        return lambda values, dtype="float32": torch.tensor(np.array(values, dtype))
    import tensorflow as tf

    return lambda values, dtype="float32": tf.constant(np.array(values, dtype))


def check(result, expected, what):
    """The same shape, float32, and the same values as the slow NumPy reference."""
    found, expected = np.asarray(result), np.asarray(expected)
    assert found.shape == expected.shape, (
        f"{what} should have shape {expected.shape}, but it has {found.shape}."
    )
    assert found.dtype == np.float32, f"{what} should be float32, not {found.dtype}."
    assert np.isfinite(found).all(), f"{what} holds nan or inf."
    assert np.allclose(found, expected, rtol=1e-4, atol=1e-4), (
        f"{what} has wrong values. It starts with {found.ravel()[:4]}, and it should "
        f"start with {expected.ravel()[:4]}."
    )


# --- batch_images --------------------------------------------------------------------


def numbered_images(n, height, width):
    """The value names its place: 235 is image 2, row 3, column 5."""
    image, row, column = np.indices((n, height, width))
    return 100 * image + 10 * row + column


def check_batches(impl, tensor, images, size, sizes, dtype="float32"):
    batches = impl.batch_images(tensor(images, dtype), size)
    found = [len(batch) for batch in batches]
    assert found == sizes, (
        f"{len(images)} images in batches of {size} make batches of {sizes}, "
        f"not {found}."
    )
    start = 0
    for batch in batches:
        expected = [image.ravel() for image in images[start : start + len(batch)]]
        check(batch, np.array(expected), f"The batch that starts with image {start}")
        start += len(batch)


def test_images_become_rows(impl, tensor):
    check_batches(impl, tensor, numbered_images(6, 8, 8), size=3, sizes=[3, 3])


def test_the_last_batch_may_be_shorter(impl, tensor):
    check_batches(impl, tensor, numbered_images(10, 8, 8), size=4, sizes=[4, 4, 2])


def test_a_batch_of_one_keeps_its_batch_axis(impl, tensor):
    # One image of 8 x 8 is a table of shape (1, 64), not a list of 64 numbers.
    check_batches(impl, tensor, numbered_images(1, 8, 8), size=32, sizes=[1])


def test_images_of_another_size_and_type(impl, tensor):
    images = numbered_images(2, 5, 7)
    check_batches(impl, tensor, images, size=2, sizes=[2], dtype="uint8")


# --- rescale_columns -----------------------------------------------------------------


def slow_rescale(x):
    result = np.zeros(x.shape)
    for j in range(x.shape[1]):
        low, high = min(x[:, j]), max(x[:, j])
        for i in range(x.shape[0]):
            result[i, j] = (x[i, j] - low) / (high - low) if high > low else 0
    return result


def test_rescale_by_hand(impl, tensor):
    # Column 0 runs from 10 to 30, so 15 becomes (15 - 10) / (30 - 10) = 0.25.
    x = tensor([[10.0, -1.0], [15.0, 1.0], [30.0, 0.0]])
    check(impl.rescale_columns(x), [[0, 0], [0.25, 1], [1, 0.5]], "The table")


def test_rescale_matches_the_slow_version(impl, tensor):
    x = np.random.default_rng(1).normal(size=(40, 5)) * [1, 10, 0.01, 1000, 3] + 7
    check(impl.rescale_columns(tensor(x, "float64")), slow_rescale(x), "The table")


def test_a_constant_column_becomes_zero(impl, tensor):
    x = tensor([[5.0, 1.0], [5.0, 2.0], [5.0, 3.0]])
    found = np.asarray(impl.rescale_columns(x))
    assert not np.isnan(found).any(), (
        "Column 0 is constant, so its range is 0, and 0 / 0 gives nan. Divide by "
        "something else there."
    )
    check(found, [[0, 0], [0, 0.5], [0, 1]], "The table")


def test_rescale_leaves_its_input_alone(impl, tensor):
    x = tensor([[1.0, 4.0], [3.0, 8.0]])
    impl.rescale_columns(x)
    assert np.allclose(np.asarray(x), [[1, 4], [3, 8]]), (
        "Your function changed x. Work on a new tensor instead of using -= or /=."
    )


# --- pairwise_sq_dists ---------------------------------------------------------------


def slow_distances(a, b):
    result = np.zeros((len(a), len(b)))
    for i in range(len(a)):
        for j in range(len(b)):
            result[i, j] = sum((x - y) ** 2 for x, y in zip(a[i], b[j], strict=True))
    return result


def test_distances_by_hand(impl, tensor):
    # From (0, 0) to (3, 4): 3 squared + 4 squared = 25.
    a, b = tensor([[0.0, 0.0], [1.0, 1.0]]), tensor([[3.0, 4.0], [1.0, 0.0]])
    check(impl.pairwise_sq_dists(a, b), [[25, 1], [13, 1]], "The table of distances")


@pytest.mark.parametrize("n, m, d", [(7, 5, 3), (4, 4, 4), (1, 6, 2), (6, 1, 2)])
def test_distances_match_the_slow_version(impl, tensor, n, m, d):
    rng = np.random.default_rng(100 * n + m)
    a, b = rng.normal(size=(n, d)), rng.normal(size=(m, d))
    found = impl.pairwise_sq_dists(tensor(a, "float64"), tensor(b, "float64"))
    check(found, slow_distances(a, b), f"The table for {n} and {m} rows")


# --- safe_squared_error --------------------------------------------------------------


def test_error_by_hand(impl, tensor):
    # The misses are 1, 0 and -3, so the error is (1 + 0 + 9) / 3.
    pred, target = tensor([3.0, 5.0, 4.0]), tensor([2.0, 5.0, 7.0])
    check(impl.safe_squared_error(pred, target), 10 / 3, "The error")


def test_a_perfect_prediction_has_no_error(impl, tensor):
    table = tensor(np.arange(12.0).reshape(4, 3))
    check(impl.safe_squared_error(table, table), 0, "The error of a perfect prediction")


@pytest.mark.parametrize(
    "one, other",
    [((5, 1), (5,)), ((5,), (5, 1)), ((1,), (5,)), ((), (5,)), ((4,), (5,))],
)
def test_different_shapes_raise_a_value_error(impl, tensor, one, other):
    try:
        error = impl.safe_squared_error(tensor(np.ones(one)), tensor(np.ones(other)))
    except ValueError as problem:
        message = str(problem)
        assert all(str(size) in message for size in one + other), (
            f"Name both shapes in the message, {one} and {other}. It says: {message}"
        )
        return
    except NotImplementedError:
        raise
    except Exception as problem:
        pytest.fail(
            f"Shapes {one} and {other} gave a {type(problem).__name__}. Compare the "
            "shapes yourself, before you subtract."
        )
    pytest.fail(
        f"Shapes {one} and {other} gave the error {float(error):.3g}, and no exception."
    )


def test_whole_numbers_without_a_sign(impl, tensor):
    # Stored as uint8, 250 - 255 wraps around to 251 instead of giving -5.
    pred, target = tensor([250, 10], "uint8"), tensor([255, 10], "uint8")
    check(impl.safe_squared_error(pred, target), 12.5, "The error for uint8 input")


# --- the rule about loops ------------------------------------------------------------


def test_no_loop_over_rows(impl):
    loops = (ast.For, ast.While, ast.ListComp, ast.GeneratorExp, ast.SetComp)
    code = ast.parse(Path(impl.__file__).read_text(encoding="utf-8"))
    assert callable(impl.rescale_columns)
    for part in code.body:
        if getattr(part, "name", "") == "batch_images":
            continue  # a loop over the batches is fine there
        lines = [node.lineno for node in ast.walk(part) if isinstance(node, loops)]
        assert not lines, f"Line {lines[0]} holds a loop. Use tensor operations."
