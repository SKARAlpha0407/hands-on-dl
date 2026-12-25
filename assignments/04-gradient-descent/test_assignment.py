"""Tests for "Descent from scratch". They work for PyTorch and for TensorFlow."""

import ast
import math
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import load_diabetes


@pytest.fixture(scope="module")
def tensor(request):
    """Turns a NumPy array into a float32 tensor of the chosen framework."""
    if request.config.getoption("framework") == "pytorch":
        import torch

        return lambda array: torch.tensor(array, dtype=torch.float32)
    import tensorflow as tf

    return lambda array: tf.constant(array, dtype=tf.float32)


@pytest.fixture(scope="module")
def patients():
    """The ten columns of load_diabetes, scaled to mean 0 and spread 1."""
    X, y = load_diabetes(return_X_y=True, scaled=False)
    return (X - X.mean(axis=0)) / X.std(axis=0), y


def loss_of(X, y, w, b):
    return float(np.mean((X @ np.asarray(w) + np.asarray(b) - y) ** 2))


def least_squares_loss(X, y):
    columns = np.column_stack([X, np.ones(len(X))])
    answer = np.linalg.lstsq(columns, y)[0]
    return float(np.mean((columns @ answer - y) ** 2))


# --- minibatches ---------------------------------------------------------------------


def parts_of(impl, tensor, rows, size, seed):
    """Row i holds the numbers i and 10i, and its target is 100i."""
    i = np.arange(rows)
    X, y = tensor(np.column_stack([i, 10 * i])), tensor(100 * i)
    parts = list(impl.minibatches(X, y, size, seed))
    return [np.asarray(x) for x, _ in parts], [np.asarray(t) for _, t in parts]


def test_every_row_once_with_a_short_last_batch(impl, tensor):
    X_parts, _ = parts_of(impl, tensor, rows=10, size=4, seed=0)
    sizes = [len(part) for part in X_parts]
    assert sizes == [4, 4, 2], f"10 rows in batches of 4 make 4, 4 and 2, not {sizes}."
    seen = sorted(int(row) for part in X_parts for row in part[:, 0])
    assert seen == list(range(10)), f"Every row should come once, but you gave {seen}."


def test_targets_stay_with_their_rows(impl, tensor):
    X_parts, y_parts = parts_of(impl, tensor, rows=50, size=8, seed=1)
    rows, targets = np.concatenate(X_parts), np.concatenate(y_parts)
    assert np.allclose(rows[:, 1], 10 * rows[:, 0]), "The columns were mixed up."
    assert np.allclose(targets, 100 * rows[:, 0]), (
        "Some rows arrived with the target of another row. Use one order for X and y."
    )


def test_the_seed_decides_the_order(impl, tensor):
    def order(seed):
        return np.concatenate(parts_of(impl, tensor, 50, 8, seed)[1]).tolist()

    assert order(3) == order(3), "The same seed should give the same order."
    assert order(3) != order(4), "Another seed should give another order."
    assert order(3) != sorted(order(3)), "The rows are still in their old order."


# --- train ---------------------------------------------------------------------------


def test_two_steps_match_the_sum_by_hand(impl, tensor):
    # Two equal rows, one in each batch, so the order cannot matter. The first miss is
    # -10, so both slopes are -20 and both steps are 2. The next miss is -6.
    X, y = tensor([[1.0], [1.0]]), tensor([10.0, 10.0])
    w, b, *_ = impl.train(X, y, 0.1, 1, epochs=1, seed=0)
    found = [float(np.asarray(w)[0]), float(b)]
    assert np.allclose(found, 3.2), (
        f"w and b should both be 3.2, but they are {found[0]:.3g} and {found[1]:.3g}. "
        "A slope is 2 times an average over the rows of its own batch."
    )


def test_the_loss_falls(impl, tensor, patients):
    X, y = patients
    w, b, losses, _ = impl.train(tensor(X), tensor(y), 0.01, 64, epochs=5, seed=0)
    assert len(losses) == 6, (
        f"5 epochs give 6 losses, counting the one at the start, not {len(losses)}."
    )
    assert math.isclose(losses[0], np.mean(y**2), rel_tol=1e-3), (
        "The first loss should be the one at w = 0 and b = 0, before any step."
    )
    assert losses[-1] < losses[0] / 2, (
        f"It went from {losses[0]:.0f} to {losses[-1]:.0f}."
    )
    assert np.asarray(w).shape == (10,), "w should hold one weight for each column."
    assert np.asarray(b).shape == (), "b should be a single number."


def test_it_comes_within_one_percent_of_least_squares(impl, tensor, patients):
    X, y = patients
    w, b, *_ = impl.train(tensor(X), tensor(y), 0.01, 64, epochs=300, seed=0)
    loss, best = loss_of(X, y, w, b), least_squares_loss(X, y)
    assert loss < 1.01 * best, (
        f"The loss is {loss:.0f}, and the best possible one is {best:.0f}. "
        "Divide each slope by the size of its own batch, and return the best weights."
    )


def test_it_recovers_known_weights(impl, tensor):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 2))
    y = X @ [3.0, -2.0] + 5.0 + rng.normal(0, 0.1, size=500)
    w, b, _, status = impl.train(tensor(X), tensor(y), 0.05, 50, epochs=200, seed=0)
    assert np.allclose(np.asarray(w), [3, -2], atol=0.05), f"w is {np.asarray(w)}."
    assert np.allclose(np.asarray(b), 5, atol=0.05), f"b is {float(b):.3f}, not 5."
    assert status == "converged", f'It stopped improving, so not "{status}".'


def test_too_large_a_rate_is_reported(impl, tensor, patients):
    X, y = patients
    w, b, losses, status = impl.train(tensor(X), tensor(y), 1.0, 64, epochs=50, seed=0)
    assert status == "diverged", f'The loss grew, but the status is "{status}".'
    assert len(losses) < 51, "Stop as soon as the loss is higher than at the start."
    assert loss_of(X, y, w, b) <= losses[0] * 1.001, (
        "These weights are worse than the ones at the start. Return the best ones."
    )


def test_a_run_that_explodes_returns_usable_weights(impl, tensor):
    X, y = load_diabetes(return_X_y=True, scaled=False)
    w, b, _, status = impl.train(tensor(X), tensor(y), 1.0, 16, epochs=5, seed=0)
    assert status == "diverged", f'The loss became inf or nan, not "{status}".'
    assert np.isfinite(np.asarray(w)).all() and np.isfinite(float(b)), (
        "The weights hold inf or nan. Return the best ones you saw, not the last ones."
    )


@pytest.mark.parametrize("epochs", [8, 60])
def test_the_weights_belong_to_the_lowest_loss(impl, tensor, patients, epochs):
    # One batch holds all 442 rows, so the order cannot matter. The rate is a little too
    # large: the loss falls for five epochs and then climbs, until the epochs run out or
    # the run stops.
    X, y = patients
    w, b, losses, _ = impl.train(tensor(X), tensor(y), 0.25, 442, epochs, seed=0)
    loss, best = loss_of(X, y, w, b), min(losses)
    assert math.isclose(loss, best, rel_tol=1e-3), (
        f"Your weights give a loss of {loss:.0f}, but the lowest one in `losses` is "
        f"{best:.0f}. Keep the best weights, and return them for every status."
    )


def by_the_rules(losses):
    """When a run with these losses should stop, and why, by the rules for `status`."""
    for epoch in range(1, len(losses)):
        seen = losses[: epoch + 1]
        if not math.isfinite(seen[-1]) or seen[-1] > seen[0]:
            return epoch, "diverged"
        if epoch >= 10 and min(seen[-10:]) > min(seen[:-10]) * (1 - 0.0001):
            return epoch, "converged"
    return 60, "running"


@pytest.mark.parametrize(
    ("lr", "size"), [(0.25, 442), (0.28, 442), (0.2, 64), (0.03, 16), (0.002, 442)]
)
def test_the_status_follows_the_rules(impl, tensor, patients, lr, size):
    X, y = patients
    *_, losses, status = impl.train(tensor(X), tensor(y), lr, size, epochs=60, seed=0)
    epoch, right = by_the_rules(losses)
    assert (len(losses) - 1, status) == (epoch, right), (
        f'You stopped after {len(losses) - 1} of 60 epochs with "{status}". By the '
        f'rules above `train`, these losses give "{right}" after epoch {epoch}. '
        "Compare the best of whole groups of PATIENCE epochs, and compare the newest "
        "loss with the one at the start."
    )


def test_running_out_of_epochs_is_not_convergence(impl, tensor, patients):
    X, y = patients
    *_, status = impl.train(tensor(X), tensor(y), 0.0001, 64, epochs=12, seed=0)
    assert status == "running", (
        f'The loss is still falling after 12 epochs, but the status is "{status}".'
    )


def test_every_epoch_gets_a_new_order(impl, tensor, patients, monkeypatch):
    X, y = patients
    written, seeds = impl.minibatches, []

    def watched(X, y, size, seed):
        seeds.append(seed)
        return written(X, y, size, seed)

    monkeypatch.setattr(impl, "minibatches", watched)
    impl.train(tensor(X), tensor(y), 0.01, 64, epochs=4, seed=7)
    assert len(seeds) == 4, f"4 epochs call minibatches 4 times, not {len(seeds)}."
    assert len(set(seeds)) == 4, "Every epoch used the same seed, so the same order."


def test_no_built_in_optimiser(impl):
    code = ast.walk(ast.parse(Path(impl.__file__).read_text(encoding="utf-8")))
    words = {word for node in code for word in names_in(node)}
    assert not words & {"optim", "optimizers"}, "Write the update rule yourself."


def names_in(node):
    """Every name an import or an attribute mentions: torch.optim gives "optim"."""
    if isinstance(node, ast.Attribute):
        return [node.attr]
    if isinstance(node, ast.Import | ast.ImportFrom):
        paths = [getattr(node, "module", None) or "", *(a.name for a in node.names)]
        return [word for path in paths for word in path.split(".")]
    return []
