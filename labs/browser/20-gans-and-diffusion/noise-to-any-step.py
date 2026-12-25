"""
title: Jump to any noise level
prompt: `betas[t]` is the noise added at level `t`, counted from 0. Finish `jump`,
    which goes from the clean `x0` straight to level `t` with one draw of noise. All
    levels from 0 to `t` count, so `t` itself is one of them.
hint: Multiply `1 - betas[0]` up to `1 - betas[t]` with `np.prod(1 - betas[:t +
    1])`. Call that `keep`. The answer is `np.sqrt(keep) * x0 + np.sqrt(1 - keep) *
    noise`.
"""

# --- starter ---
import numpy as np


def jump(x0, betas, t, noise):
    return x0  # your code here


betas = np.full(50, 0.02)
x0 = np.full(10_000, 2.0)
noise = np.random.default_rng(20).standard_normal(10_000)
noisy = jump(x0, betas, 49, noise)
print(f"mean {noisy.mean():.3f}  spread {noisy.std():.3f}")


# --- solution ---
import numpy as np


def jump(x0, betas, t, noise):
    keep = np.prod(1 - betas[: t + 1])
    return np.sqrt(keep) * x0 + np.sqrt(1 - keep) * noise


betas = np.full(50, 0.02)
x0 = np.full(10_000, 2.0)
noise = np.random.default_rng(20).standard_normal(10_000)
noisy = jump(x0, betas, 49, noise)
print(f"mean {noisy.mean():.3f}  spread {noisy.std():.3f}")


# --- tests ---
def test_one_level():
    "One level with beta 0.36 keeps 0.8 of the point and adds 0.6 of the noise"
    out = jump(np.array([2.0]), np.array([0.36]), 0, np.array([1.0]))
    assert not np.allclose(out, 2.0), (
        "Level 0 already adds noise. Use betas[: t + 1], which includes level t."
    )
    assert not np.allclose(out, 0.64 * 2 + 0.36), (
        "Take square roots: variances add up, spreads do not."
    )
    assert np.allclose(out, 2.2), f"Expected 0.8 x 2 + 0.6 x 1 = 2.2, not {out}."


def test_two_levels():
    "Two levels multiply what is kept"
    out = jump(np.array([1.0]), np.array([0.2, 0.2, 0.9]), 1, np.array([0.0]))
    assert np.allclose(out, 0.8), (
        "keep is (1 - 0.2) x (1 - 0.2) = 0.64 at level 1, and its root is 0.8."
    )
