"""
title: Move the chance aside
prompt: Finish `reparameterise` so that it turns noise into a draw with the given mean
    and log-variance. Then finish `slope_for_mean` for the loss `(z − target)²`.
hint: The spread is `np.exp(0.5 * logvar)`. A nudge to the mean moves z by the same
    amount, so the slope for the mean equals the slope for z.
"""

# --- starter ---
import numpy as np


def reparameterise(mean, logvar, noise):
    return noise  # your code here


def slope_for_mean(mean, logvar, noise, target):
    return 0.0  # your code here


print("z:", reparameterise(1.0, np.log(4.0), 0.5))
print("slope:", slope_for_mean(1.0, np.log(4.0), 0.5, 3.0))


# --- solution ---
import numpy as np


def reparameterise(mean, logvar, noise):
    return mean + np.exp(0.5 * logvar) * noise


def slope_for_mean(mean, logvar, noise, target):
    return 2 * (reparameterise(mean, logvar, noise) - target)


print("z:", reparameterise(1.0, np.log(4.0), 0.5))
print("slope:", slope_for_mean(1.0, np.log(4.0), 0.5, 3.0))


# --- tests ---
def test_the_worked_draw():
    "Mean 1, spread 2 and noise 0.5 give 2"
    z = reparameterise(1.0, np.log(4.0), 0.5)
    assert np.isclose(z, 2.0), (
        f"Expected 2, got {z:.3f}. The spread is exp(0.5 * logvar), times the noise."
    )


def test_many_draws_have_the_right_mean_and_spread():
    "Many draws have mean 3 and spread 0.5"
    noise = np.random.default_rng(0).standard_normal(100_000)
    z = reparameterise(3.0, np.log(0.25), noise)
    assert abs(np.mean(z) - 3) < 0.02, "Add the mean to the scaled noise."
    assert abs(np.std(z) - 0.5) < 0.02, "Scale the noise by the spread, not variance."


def test_slope_matches_a_nudge():
    "The slope agrees with a nudge of the mean"

    def loss(mean):
        return (reparameterise(mean, -1.0, 0.8) - 4.0) ** 2

    nudged = (loss(1.5 + 1e-5) - loss(1.5 - 1e-5)) / 2e-5
    got = slope_for_mean(1.5, -1.0, 0.8, 4.0)
    assert np.isclose(got, nudged, atol=1e-4), (
        f"A nudge says {nudged:.3f}, you say {got:.3f}. Use 2 * (z - target)."
    )
