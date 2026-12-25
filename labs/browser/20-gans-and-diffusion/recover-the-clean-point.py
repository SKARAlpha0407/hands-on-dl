"""
title: Undo the noise
prompt: A noisy value was made as `sqrt(keep) * x0 + sqrt(1 - keep) * noise`. You
    are told `keep` and the noise. Finish `recover`, which returns `x0`. A diffusion
    model has to guess the noise, and that is the only hard part.
hint: Take away the noise part first, then divide by `np.sqrt(keep)`.
"""

# --- starter ---
import numpy as np


def recover(noisy, keep, noise):
    return noisy - noise  # your code here


noisy = np.array([2.5])
print(recover(noisy, 0.64, np.array([1.5])))


# --- solution ---
import numpy as np


def recover(noisy, keep, noise):
    return (noisy - np.sqrt(1 - keep) * noise) / np.sqrt(keep)


noisy = np.array([2.5])
print(recover(noisy, 0.64, np.array([1.5])))


# --- tests ---
def test_by_hand():
    "2.5 with keep 0.64 and noise 1.5 comes from 2"
    out = recover(np.array([2.5]), 0.64, np.array([1.5]))
    assert np.allclose(out, 2.0), f"(2.5 - 0.6 x 1.5) / 0.8 = 2, but you return {out}."


def test_round_trip():
    "Noising and then recovering gives back the point"
    rng = np.random.default_rng(1)
    x0, noise = rng.normal(size=(5, 2)), rng.normal(size=(5, 2))
    noisy = np.sqrt(0.1) * x0 + np.sqrt(0.9) * noise
    assert np.allclose(recover(noisy, 0.1, noise), x0), (
        "Subtract sqrt(1 - keep) * noise first, then divide by sqrt(keep)."
    )
