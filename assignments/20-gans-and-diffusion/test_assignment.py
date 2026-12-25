"""Tests for "A small diffusion model". They work for PyTorch and for TensorFlow."""

from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(scope="module")
def tools(request):
    """Tensors of the chosen framework, and reading them back."""
    if request.config.getoption("framework") == "pytorch":
        import torch

        return SimpleNamespace(
            tensor=lambda a: torch.from_numpy(np.asarray(a)),
            numpy=lambda t: t.detach().numpy(),
        )
    import tensorflow as tf

    return SimpleNamespace(
        tensor=lambda a: tf.constant(np.asarray(a)), numpy=lambda t: t.numpy()
    )


def floats(a):
    return np.asarray(a, dtype="float32")


def test_schedule_ends(impl):
    beta, keep = impl.make_schedule(100)
    assert len(beta) == len(keep) == 100, "Both arrays have one entry per level."
    assert np.isclose(beta[0], 0.0001) and np.isclose(beta[-1], 0.1), "Wrong ends."
    assert np.allclose(np.diff(beta), np.diff(beta)[0]), "beta grows in equal steps."
    assert np.isclose(keep[0], 0.9999), "keep[0] is 1 - beta[0]."
    assert keep[-1] < 0.01, "At the last level almost nothing is left."


def test_schedule_other_length(impl):
    beta, keep = impl.make_schedule(3)
    assert np.allclose(beta, [0.0001, 0.05005, 0.1]), "Use `steps`, not 100."
    assert np.allclose(keep, np.cumprod(1 - np.array(beta))), "keep is a product."


def test_no_noise_at_level_zero(impl, tools):
    x = floats([[2.0, -1.0], [0.5, 3.0]])
    out = impl.add_noise(
        tools.tensor(x), tools.tensor([0, 0]), tools.tensor(np.zeros_like(x))
    )
    assert np.allclose(tools.numpy(out), x, atol=1e-3), "Level 0 barely changes x."


def test_each_row_has_its_own_level(impl, tools):
    keep = impl.make_schedule()[1]
    x, noise = floats(np.ones((3, 2))), floats(np.full((3, 2), 2.0))
    out = impl.add_noise(
        tools.tensor(x), tools.tensor([0, 49, 99]), tools.tensor(noise)
    )
    # by hand, for one entry: sqrt(keep) * 1 + sqrt(1 - keep) * 2
    want = (np.sqrt(keep) + 2 * np.sqrt(1 - keep))[[0, 49, 99]]
    assert np.allclose(tools.numpy(out), want[:, None], atol=1e-4), (
        "Each row uses keep at its own t, with square roots of keep and 1 - keep."
    )


def test_mean_and_spread(impl, tools):
    keep = impl.make_schedule()[1][49]
    noise = floats(np.random.default_rng(0).standard_normal((100_000, 2)))
    x = floats(np.full((100_000, 2), 2.0))
    t = np.full(100_000, 49)
    out = tools.numpy(
        impl.add_noise(tools.tensor(x), tools.tensor(t), tools.tensor(noise))
    )
    assert abs(out.mean() - 2 * np.sqrt(keep)) < 0.02, "The mean shrinks to sqrt(keep)."
    assert abs(out.std() - np.sqrt(1 - keep)) < 0.02, "The spread is sqrt(1 - keep)."


def test_loss_compares_the_guess_with_the_noise(impl, tools):
    x, noise = floats(np.ones((4, 2))), floats(np.full((4, 2), 3.0))
    t = tools.tensor([50] * 4)
    seen = []

    def silent(noisy, level):
        seen.append(tools.numpy(noisy))
        return noisy * 0

    loss = impl.denoising_loss(silent, tools.tensor(x), t, tools.tensor(noise))
    # by hand: the guess is 0 and every noise entry is 3, so the mean square is 9
    assert np.isclose(float(loss), 9.0), "Mean of (guess - noise) squared, all entries."
    keep = impl.make_schedule()[1][50]
    want = np.sqrt(keep) + 3 * np.sqrt(1 - keep)
    assert np.allclose(seen[0], want, atol=1e-4), "Give the model the noisy points."


def oracle(impl, tools, centre):
    """The perfect denoiser when every clean point is `centre`."""
    keep = impl.make_schedule()[1]

    def model(x, t):
        k = keep[tools.numpy(t)].reshape(-1, 1)
        noise = (tools.numpy(x) - np.sqrt(k) * centre) / np.sqrt(1 - k)
        return tools.tensor(floats(noise))

    return model


def test_perfect_model_lands_on_the_point(impl, tools):
    centre = floats([1.5, -0.5])
    out = impl.sample(oracle(impl, tools, centre), 500, seed=3)
    assert out.shape == (500, 2), "Return n rows of 2."
    assert np.allclose(out.mean(axis=0), centre, atol=0.01), "Check the update rule."
    assert out.std(axis=0).max() < 0.002, "Add no fresh noise at level 0."


def test_fresh_noise_is_added_on_the_way(impl, tools):
    beta = impl.make_schedule()[0]
    var = 1.0
    for t in range(99, -1, -1):
        var = var / (1 - beta[t]) + (beta[t] if t > 0 else 0)
    out = impl.sample(lambda x, t: x * 0, 4000, seed=1)
    assert abs(out.std() / np.sqrt(var) - 1) < 0.05, (
        "Start from normal noise, and add sqrt(beta[t]) * fresh noise at each level "
        "above 0."
    )


def test_seed_decides(impl):
    def flat(x, t):
        return x * 0

    a, b = impl.sample(flat, 20, seed=5), impl.sample(flat, 20, seed=5)
    assert np.array_equal(a, b), "The same seed must give the same points."
    assert not np.allclose(a, impl.sample(flat, 20, seed=6)), "Use the seed."


def test_coverage_by_hand(impl):
    centres = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
    # 200 points: 100 on island 0, 2 on island 1 (1%), 1 near island 2, 97 at sea
    points = np.concatenate(
        [
            np.tile([0.1, 0.0], (100, 1)),
            np.tile([5.0, 0.2], (2, 1)),
            [[10.0, 0.0]],
            np.tile([7.5, 0.0], (97, 1)),
        ]
    )
    n = impl.mode_coverage(points, centres)
    assert n == 2, f"Islands 0 and 1 are reached, island 2 is not. You counted {n}."


def test_coverage_radius(impl):
    centres = np.array([[0.0, 0.0]])
    assert impl.mode_coverage(np.full((10, 2), 0.2), centres) == 0, "0.28 is too far."
    assert impl.mode_coverage(np.full((10, 2), 0.17), centres) == 1, "0.24 counts."


def test_training_reaches_the_islands(impl):
    model = impl.train(seed=0)
    points = impl.sample(model, 1000, seed=0)
    n = impl.mode_coverage(points, impl.CENTRES)
    assert n >= 5, f"A trained model should reach at least 5 of 6 islands, not {n}."
