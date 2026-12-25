"""
title: The pull towards the centre
prompt: Finish `kl_to_normal`. One cloud has a mean and a log-variance for each code
    number. Add up `0.5 * (mean² + exp(logvar) − 1 − logvar)` over the code numbers.
    Then find the cloud that gives 0.
hint: The variance is `np.exp(logvar)`, not `logvar`. Use `np.sum` at the end.
"""

# --- starter ---
import numpy as np


def kl_to_normal(mean, logvar):
    return 1.0  # your code here


print("centre, spread 1:", kl_to_normal(np.array([0.0, 0.0]), np.array([0.0, 0.0])))
print("moved to (1, 0): ", kl_to_normal(np.array([1.0, 0.0]), np.array([0.0, 0.0])))


# --- solution ---
import numpy as np


def kl_to_normal(mean, logvar):
    return 0.5 * np.sum(mean**2 + np.exp(logvar) - 1 - logvar)


print("centre, spread 1:", kl_to_normal(np.array([0.0, 0.0]), np.array([0.0, 0.0])))
print("moved to (1, 0): ", kl_to_normal(np.array([1.0, 0.0]), np.array([0.0, 0.0])))


# --- tests ---
def close(mean, logvar, want, why):
    got = kl_to_normal(np.array(mean, float), np.array(logvar, float))
    assert np.shape(got) == (), "Return one number: add up over the code numbers."
    assert np.isclose(got, want, atol=1e-3), (
        f"{why} Expected {want:.3f}, got {got:.3f}."
    )


def test_zero_at_the_normal():
    "A cloud at the centre with spread 1 gives 0"
    close([0, 0], [0, 0], 0.0, "Subtract 1 and the log-variance inside the sum.")


def test_moving_away_costs():
    "A mean of 1 costs 0.5"
    close([1, 0], [0, 0], 0.5, "Square the mean and take half of the sum.")


def test_wide_clouds_cost():
    "A spread of 2 costs about 0.807"
    close([0], [np.log(4)], 0.807, "The variance is exp(logvar).")


def test_narrow_clouds_cost():
    "A spread of 0.1 costs about 1.808"
    close([0], [np.log(0.01)], 1.808, "A narrow cloud pays through minus logvar.")


def test_negative_means_cost_too():
    "A mean of -2 costs 2"
    close([-2], [0], 2.0, "The mean is squared, so its sign does not matter.")
