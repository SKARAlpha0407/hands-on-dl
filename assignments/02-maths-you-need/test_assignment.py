"""Tests for "A gradient checker you will reuse", for PyTorch and for TensorFlow."""

from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(scope="module")
def fw(request):
    """The few operations the tests need, in the chosen framework."""
    if request.config.getoption("framework") == "pytorch":
        import torch

        return SimpleNamespace(
            tensor=lambda values: torch.tensor(np.asarray(values, dtype=np.float64)),
            sum=torch.sum,
            exp=torch.exp,
            log=torch.log,
            is_tensor=torch.is_tensor,
        )
    import tensorflow as tf

    return SimpleNamespace(
        tensor=lambda values: tf.constant(np.asarray(values, dtype=np.float64)),
        sum=tf.reduce_sum,
        exp=tf.exp,
        log=tf.math.log,
        is_tensor=tf.is_tensor,
    )


def functions(fw):
    """Pairs of a function and its exact gradient. The inputs have to be positive."""
    return {
        "x^3 - 2x": (lambda x: fw.sum(x**3 - 2 * x), lambda x: 3 * x**2 - 2),
        "exp(x)": (lambda x: fw.sum(fw.exp(x)), lambda x: fw.exp(x)),
        "ln(x)": (lambda x: fw.sum(fw.log(x)), lambda x: 1 / x),
        "x^2 ln(x)": (
            lambda x: fw.sum(x**2 * fw.log(x)),
            lambda x: 2 * x * fw.log(x) + x,
        ),
        "(sum of x)^2": (lambda x: fw.sum(x) ** 2, lambda x: 2 * fw.sum(x) + 0 * x),
    }


def points(shape, seed=0):
    return np.random.default_rng(seed).uniform(0.5, 2, size=shape)


# --- numerical_grad ------------------------------------------------------------------


def test_a_sum_of_squares_by_hand(impl, fw):
    # f = 1 + 4 + 9. For the middle entry: (2.1^2 - 1.9^2) / 0.2 = 0.8 / 0.2 = 4.
    x = fw.tensor([1.0, 2.0, 3.0])
    slopes = np.asarray(impl.numerical_grad(lambda x: fw.sum(x**2), x, 0.1))
    assert not np.allclose(slopes, [2.1, 4.1, 6.1]), (
        "You nudge in one direction only. Take one reading above and one below."
    )
    assert not np.allclose(slopes, [4, 8, 12]), (
        "These slopes are twice too large. The two readings are 2 * eps apart."
    )
    assert np.allclose(slopes, [2, 4, 6]), f"It should be [2, 4, 6], not {slopes}."


@pytest.mark.parametrize("shape", [(), (1,), (4,), (2, 3), (2, 3, 2)])
def test_any_shape(impl, fw, shape):
    values = points(shape)
    weights = np.arange(1.0, values.size + 1).reshape(shape)  # every slope differs
    slopes = impl.numerical_grad(
        lambda x: fw.sum(fw.tensor(weights) * x**2), fw.tensor(values), 1e-5
    )
    assert fw.is_tensor(slopes), "Return a tensor of your framework."
    found = np.asarray(slopes)
    assert found.shape == shape, f"x has shape {shape}, your answer {found.shape}."
    assert found.dtype == np.float64, f"x is float64, your answer is {found.dtype}."
    assert np.allclose(found, 2 * weights * values), (
        "Some slopes are wrong, or stand in the wrong place."
    )


def test_it_uses_the_size_of_nudge_you_ask_for(impl, fw):
    # A nudge of 1 around 2 gives (27 - 1) / 2 = 13 for the cube.
    slope = np.asarray(impl.numerical_grad(lambda x: x**3, fw.tensor(2.0), 1.0))
    assert np.isclose(slope, 13), f"With eps = 1 it should be 13, not {slope:.4g}."


def test_the_input_is_left_alone(impl, fw):
    values = points((2, 3))
    x = fw.tensor(values)
    impl.numerical_grad(lambda x: fw.sum(x**2), x, 0.1)
    assert np.array_equal(np.asarray(x), values), (
        "x changed. Nudge a copy, or the next call starts from another place."
    )


# --- framework_grad ------------------------------------------------------------------


@pytest.mark.parametrize("name", ["x^3 - 2x", "exp(x)", "ln(x)", "x^2 ln(x)"])
def test_the_framework_matches_the_rules(impl, fw, name):
    f, rule = functions(fw)[name]
    values = points((3, 2))
    expected = np.asarray(rule(fw.tensor(values)))
    found = impl.framework_grad(f, fw.tensor(values))
    assert found is not None, "The result is None. Did the framework watch x?"
    assert np.allclose(np.asarray(found), expected, rtol=1e-12, atol=1e-12), (
        f"The slopes of {name} do not match the rule to 12 digits. Nudges are not that "
        "exact, so let the framework work out the slopes."
    )


def test_calling_twice_changes_nothing(impl, fw):
    x = fw.tensor([1.0, 2.0])
    first = np.asarray(impl.framework_grad(lambda x: fw.sum(x**2), x)).copy()
    second = np.asarray(impl.framework_grad(lambda x: fw.sum(x**2), x)).copy()
    assert np.allclose(first, [2, 4]), f"It should be [2, 4], but it is {first}."
    assert np.allclose(second, first), (
        f"The second call gives {second}. PyTorch adds new slopes to the old ones in "
        "`.grad`, so work on a fresh copy."
    )
    assert not getattr(x, "requires_grad", False), (
        "The caller's x now asks for gradients. Work on a copy."
    )


# --- check_grad ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["x^3 - 2x", "exp(x)", "ln(x)", "x^2 ln(x)", "(sum of x)^2"]
)
def test_correct_gradients_pass(impl, fw, name):
    f, rule = functions(fw)[name]
    error = impl.check_grad(f, rule, fw.tensor(points((3, 4))))
    assert isinstance(error, float), f"Return a Python number, not {type(error)}."
    assert 0 <= error < 1e-6, f"{name} is correct, but the error is {error:.1e}."


def test_a_wrong_gradient_is_flagged(impl, fw):
    # The rule for x^3 is 3x^2. This one forgot the 3, so 2 out of 3 parts are missing.
    x = fw.tensor(points((3, 4)))
    error = impl.check_grad(lambda x: fw.sum(x**3), lambda x: x**2, x)
    assert np.isclose(error, 2 / 3, atol=1e-4), (
        f"x^2 is only a third of 3x^2. The error should be 0.667, not {error:.3g}."
    )


def test_a_wrong_sign_is_flagged(impl, fw):
    x = fw.tensor(points((5,)))
    error = impl.check_grad(lambda x: fw.sum(x**2), lambda x: -2 * x, x)
    assert np.isclose(error, 2, atol=1e-4), (
        f"Opposite signs give an error of 2, not {error:.3g}. Subtract the slopes "
        "before you take their size."
    )


def test_one_bad_slope_among_a_thousand(impl, fw):
    wrong = np.ones(1000)
    wrong[617] = 1.1
    x = fw.tensor(points((1000,)))
    error = impl.check_grad(
        lambda x: fw.sum(x**2), lambda x: 2 * x * fw.tensor(wrong), x
    )
    assert np.isclose(error, 0.1 / 1.1, atol=1e-4), (
        f"One slope is 10% too large, but you report {error:.2g}. Return the largest "
        "error, not the average."
    )


def test_a_small_slope_counts_as_much_as_a_large_one(impl, fw):
    # The slopes are 1000 and 0.001. The gradient below doubles the small one.
    x = fw.tensor([1.0, 1.0])
    sizes, claim = fw.tensor([1000.0, 0.001]), fw.tensor([1000.0, 0.002])
    error = impl.check_grad(lambda x: fw.sum(sizes * x), lambda x: claim, x)
    assert np.isclose(error, 0.5, atol=1e-3), (
        f"0.002 against 0.001 is an error of 0.5, not {error:.2g}. Divide each entry "
        "by its own size, not by the size of the whole gradient."
    )


def test_a_slope_of_zero_is_not_a_problem(impl, fw):
    x = fw.tensor([0.0, 1.0, 0.0])
    error = impl.check_grad(lambda x: fw.sum(x**2), lambda x: 2 * x, x)
    assert np.isfinite(error), f"0 divided by 0 gave {error}. Use FLOOR."
    assert error < 1e-4, f"The gradient is correct, but the error is {error:.1e}."


def test_two_tiny_slopes_are_measured_against_the_floor(impl, fw):
    # The slope is 0.0000002 and the claim is 0. FLOOR is larger than both sizes, so
    # the error is 0.0000002 / 0.000001 = 0.2.
    x = fw.tensor([1.0, 1.0])
    error = impl.check_grad(lambda x: fw.sum(2e-7 * x), lambda x: 0 * x, x)
    assert np.isclose(error, 0.2, atol=1e-3), (
        f"The error should be 0.2, not {error:.2g}. When both slopes are smaller than "
        "FLOOR, divide by FLOOR, or rounding noise will look like a mistake."
    )


def test_a_wrong_shape_is_an_error(impl, fw):
    x = fw.tensor([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        impl.check_grad(lambda x: fw.sum(x**2), lambda x: 2 * x[:, None], x)
        pytest.fail(
            "The gradient has shape (3, 1) and x has shape (3,). Broadcasting hides "
            "this mistake, so compare the shapes first and raise a ValueError."
        )


def test_it_compares_with_nudges(impl, fw, monkeypatch):
    written, sizes = impl.numerical_grad, []

    def watched(f, x, eps):
        sizes.append(eps)
        return written(f, x, eps)

    monkeypatch.setattr(impl, "numerical_grad", watched)
    f, rule = functions(fw)["exp(x)"]
    impl.check_grad(f, rule, fw.tensor([1.0, 2.0]))
    assert sizes == [impl.EPS], (
        "check_grad should call numerical_grad once, with EPS. A framework cannot be "
        "the judge of its own slopes."
    )
