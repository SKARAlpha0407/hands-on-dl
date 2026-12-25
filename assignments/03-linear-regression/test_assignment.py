"""Tests for "Best line, two ways". They work for PyTorch and for TensorFlow."""

import ast
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import load_diabetes


@pytest.fixture(scope="module")
def framework(request):
    return request.config.getoption("framework")


@pytest.fixture(scope="module")
def tensor(framework):
    """Turns a NumPy array into a float32 tensor of the chosen framework."""
    if framework == "pytorch":
        import torch

        return lambda array: torch.tensor(np.asarray(array), dtype=torch.float32)
    import tensorflow as tf

    return lambda array: tf.constant(np.asarray(array), dtype=tf.float32)


@pytest.fixture(scope="module")
def rows():
    """200 made-up rows with three features, on purpose not centred around 0."""
    rng = np.random.default_rng(0)
    X = rng.normal([1, -2, 5], [1, 2, 0.5], size=(200, 3))
    y = X @ [3.0, -1.5, 0.5] + 7.0 + rng.normal(0, 0.5, size=200)
    return X, y


def framework_slopes(framework, X, y, w, b):
    """The slopes that the framework works out by itself, from our own loss."""
    X, y, w, b = (np.asarray(part, dtype=np.float32) for part in (X, y, w, b))
    if framework == "pytorch":
        import torch

        X, y = torch.tensor(X), torch.tensor(y)
        w, b = torch.tensor(w, requires_grad=True), torch.tensor(b, requires_grad=True)
        ((X @ w + b - y) ** 2).mean().backward()
        return w.grad.numpy(), b.grad.numpy()
    import tensorflow as tf

    w, b = tf.Variable(w), tf.Variable(b)
    with tf.GradientTape() as tape:
        loss = tf.reduce_mean((tf.linalg.matvec(X, w) + b - y) ** 2)
    return [slope.numpy() for slope in tape.gradient(loss, [w, b])]


def loss_of(X, y, w, b):
    return float(np.mean((X @ np.asarray(w) + np.asarray(b) - y) ** 2))


def reference_fit(X, y):
    columns = np.column_stack([X, np.ones(len(X))])
    answer = np.linalg.lstsq(columns, y)[0]
    return answer[:-1], answer[-1]


# --- predict and mse -----------------------------------------------------------------


def test_predict_one_number_for_each_row(impl, tensor):
    X, w = tensor([[1.0, 0.0], [2.0, 3.0], [3.0, 1.0]]), tensor([12.0, 10.0])
    pred = np.asarray(impl.predict(X, w, 30.0))
    assert pred.shape == (3,), f"3 rows need shape (3,), not {pred.shape}."
    assert not np.allclose(pred, [12, 54, 46]), "The bias is missing."
    # The second row: 12 * 2 + 10 * 3 + 30 = 84.
    assert np.allclose(pred, [42, 84, 76]), f"It should be 42, 84, 76, not {pred}."


def test_mse_matches_the_sum_by_hand(impl, tensor):
    # Misses of -12 and -24, so (144 + 576) / 2 = 360.
    loss = np.asarray(impl.mse(tensor([0.0, 0.0]), tensor([12.0, 24.0])))
    assert loss.shape == (), (
        f"The loss is one number, but yours has shape {loss.shape}."
    )
    assert np.isclose(loss, 360), f"It should be 360, but it is {float(loss):.4g}."


def test_mse_with_three_walks(impl, tensor):
    # Misses of 2, -1 and -3, so (4 + 1 + 9) / 3 = 4.67.
    pred, y = tensor([44.0, 49.0, 67.0]), tensor([42.0, 50.0, 70.0])
    loss = float(np.asarray(impl.mse(pred, y)))
    assert not np.isclose(loss, 7), "Divide by the number of rows, and not always by 2."
    assert np.isclose(loss, 14 / 3), f"It should be 4.67, but it is {loss:.4g}."


# --- mse_grad ------------------------------------------------------------------------


def test_slopes_match_the_sum_by_hand(impl, tensor):
    # Predictions of 0, so the misses are -12 and -24, and their average is -18.
    # slope_w = 2 * (-12 * 1 - 24 * 2) / 2 = -60, slope_b = 2 * -18 = -36.
    X, y = tensor([[1.0], [2.0]]), tensor([12.0, 24.0])
    slope_w, slope_b = map(np.asarray, impl.mse_grad(X, y, tensor([0.0]), tensor(0.0)))
    assert slope_w.shape == (1,), f"slope_w needs the shape of w, not {slope_w.shape}."
    assert slope_b.shape == (), "slope_b should be a single number."
    found = [float(slope_w[0]), float(slope_b)]
    assert not np.allclose(found, [60, 36]), (
        "The signs are flipped. A miss is the prediction minus the target."
    )
    assert not np.allclose(found, [-30, -18]), "The 2 from the square is missing."
    assert not np.allclose(found, [-120, -72]), "Divide by the number of rows."
    assert np.allclose(found, [-60, -36]), f"It should be -60 and -36, not {found}."


@pytest.mark.parametrize("seed", [0, 1000, 2000])
def test_slopes_match_the_framework(impl, tensor, framework, rows, seed):
    X, y = rows
    w, b = np.random.default_rng(seed).normal(0, 3, size=(2, 3))
    b = b[0]
    found = impl.mse_grad(tensor(X), tensor(y), tensor(w), tensor(b))
    slope_w, slope_b = map(np.asarray, found)
    right_w, right_b = framework_slopes(framework, X, y, w, b)
    assert slope_w.shape == (3,), f"slope_w needs shape (3,), not {slope_w.shape}."
    assert np.allclose(slope_w, right_w, rtol=1e-3, atol=1e-3), (
        f"slope_w is {slope_w}, and the framework finds {right_w}."
    )
    assert np.allclose(slope_b, right_b, rtol=1e-3, atol=1e-3), (
        f"slope_b is {float(slope_b):.4g}, and the framework finds {right_b:.4g}."
    )


def test_the_slopes_are_your_own(impl):
    code = ast.walk(ast.parse(Path(impl.__file__).read_text(encoding="utf-8")))
    words = {word for node in code for word in names_in(node)}
    used = words & {
        "autograd",
        "backward",
        "ForwardAccumulator",
        "grad",
        "grad_and_value",
        "GradientTape",
        "gradients",
        "jacfwd",
        "jacrev",
        "jvp",
        "vjp",
    }
    assert not used, f"Work the slopes out yourself, without {', '.join(sorted(used))}."


def names_in(node):
    """Every name an import or an attribute mentions: torch.func.grad gives "grad"."""
    if isinstance(node, ast.Attribute):
        return [node.attr]
    if isinstance(node, ast.Import | ast.ImportFrom):
        paths = [getattr(node, "module", None) or "", *(a.name for a in node.names)]
        return [word for path in paths for word in path.split(".")]
    return []


# --- fit_least_squares ---------------------------------------------------------------


def test_fit_recovers_known_weights(impl, tensor, rows):
    X, y = rows
    w, b = map(np.asarray, impl.fit_least_squares(tensor(X), tensor(y)))
    assert w.shape == (3,), f"w needs one weight for each feature, not {w.shape}."
    assert b.shape == (), "b should be a single number."
    assert np.allclose(w, [3, -1.5, 0.5], atol=0.3), (
        f"w is {w.round(2)}, but the rows were made with 3, -1.5 and 0.5. "
        "Does your fit include a bias, and is it the last number of the answer?"
    )
    assert np.allclose(b, 7, atol=1.5), f"b is {float(b):.2f}, but it was made with 7."


def test_fit_agrees_with_a_reference(impl, tensor, rows):
    X, y = rows
    w, b = map(np.asarray, impl.fit_least_squares(tensor(X), tensor(y)))
    right_w, right_b = reference_fit(X, y)
    assert np.allclose(w, right_w, atol=0.01), f"w is {w}, NumPy finds {right_w}."
    assert np.allclose(b, right_b, atol=0.05), f"b is {b}, NumPy finds {right_b}."


def test_the_ground_is_flat_at_the_answer(impl, tensor, rows):
    X, y = tensor(rows[0]), tensor(rows[1])
    w, b = impl.fit_least_squares(X, y)
    slope_w, slope_b = map(np.asarray, impl.mse_grad(X, y, w, b))
    steepest = max(np.abs(slope_w).max(), np.abs(slope_b))
    assert steepest < 0.01, (
        f"At the lowest point every slope is 0, but one of yours is {steepest:.3g}. "
        "Either the slopes or the fit are wrong."
    )


def test_the_line_beats_the_mean_on_real_patients(impl, tensor):
    X, y = load_diabetes(return_X_y=True, scaled=False)
    w, b = impl.fit_least_squares(tensor(X), tensor(y))
    loss, best = loss_of(X, y, w, b), loss_of(X, y, *reference_fit(X, y))
    assert loss < np.var(y), (
        f"Your loss is {loss:.0f}. Telling everybody the mean gives {np.var(y):.0f}."
    )
    assert loss < 1.01 * best, (
        f"Your loss is {loss:.0f}, and {best:.0f} is possible. These columns have very "
        "different sizes. If you solve the equations yourself, use float64 for them."
    )
