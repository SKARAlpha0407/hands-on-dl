"""
title: Choose the wiggle
prompt: A polynomial of a higher degree can bend more often. Finish `choose` so that it
    returns the degree with the smallest validation error. Read the table first. Which
    column would mislead you?
hint: `mse(degree, x_valid, y_valid)` is the validation error of one degree. Python's
    `min(degrees, key=...)` returns the item with the smallest key.
"""

# --- starter ---
import numpy as np

rng = np.random.default_rng(11)


def make(n):
    x = np.linspace(-1, 1, n)
    return x, np.sin(3 * x) + rng.normal(0, 0.25, n)  # made up: a wave plus noise


x_train, y_train = make(12)
x_valid, y_valid = make(40)


def mse(degree, x, y):
    """Fit on the training points, then measure the error on x and y."""
    curve = np.polynomial.Polynomial.fit(x_train, y_train, degree)
    return float(np.mean((curve(x) - y) ** 2))


def choose(degrees):
    return degrees[-1]  # your code here


degrees = list(range(1, 12))
print("degree  training  validation")
for degree in degrees:
    train_error = mse(degree, x_train, y_train)
    valid_error = mse(degree, x_valid, y_valid)
    print(f"{degree:6d} {train_error:9.3f} {valid_error:11.3f}")
print("chosen degree:", choose(degrees))

# --- solution ---
import numpy as np

rng = np.random.default_rng(11)


def make(n):
    x = np.linspace(-1, 1, n)
    return x, np.sin(3 * x) + rng.normal(0, 0.25, n)  # made up: a wave plus noise


x_train, y_train = make(12)
x_valid, y_valid = make(40)


def mse(degree, x, y):
    """Fit on the training points, then measure the error on x and y."""
    curve = np.polynomial.Polynomial.fit(x_train, y_train, degree)
    return float(np.mean((curve(x) - y) ** 2))


def choose(degrees):
    return min(degrees, key=lambda d: mse(d, x_valid, y_valid))


degrees = list(range(1, 12))
print("degree  training  validation")
for degree in degrees:
    train_error = mse(degree, x_train, y_train)
    valid_error = mse(degree, x_valid, y_valid)
    print(f"{degree:6d} {train_error:9.3f} {valid_error:11.3f}")
print("chosen degree:", choose(degrees))


# --- tests ---
def best(degrees):
    return min(degrees, key=lambda d: mse(d, x_valid, y_valid))


def test_not_the_training_error():
    "The choice is not the degree that fits the training points best"
    got = choose(list(range(1, 12)))
    assert got != 11, (
        "Degree 11 passes through all 12 training points, noise included. Judge each "
        "degree on x_valid and y_valid."
    )


def test_smallest_validation_error():
    "The degree with the smallest validation error wins"
    got = choose(list(range(1, 12)))
    want = best(range(1, 12))
    assert got == want, f"Degree {want} has a smaller validation error than {got}."


def test_it_looks_at_what_it_is_given():
    "Only the degrees in the list are considered"
    got = choose([1, 2])
    assert got == best([1, 2]), "Choose from the list you are given, here 1 and 2."
