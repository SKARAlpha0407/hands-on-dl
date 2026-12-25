"""Tests for "A softmax classifier by hand". They work for PyTorch and TensorFlow."""

import ast
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.datasets import load_wine


@pytest.fixture(scope="module")
def tools(request):
    """The chosen framework: how to make its tensors, and what it answers itself."""
    if request.config.getoption("framework") == "pytorch":
        import torch

        def reference(z, y):
            z = torch.tensor(z, dtype=torch.float32, requires_grad=True)
            loss = torch.nn.functional.cross_entropy(z, torch.tensor(y))
            loss.backward()
            return z.detach().log_softmax(dim=1).numpy(), loss.item(), z.grad.numpy()

        return SimpleNamespace(
            floats=lambda a: torch.tensor(np.asarray(a), dtype=torch.float32),
            labels=lambda a: torch.tensor(np.asarray(a), dtype=torch.int64),
            reference=reference,
        )
    import keras
    import tensorflow as tf

    def reference(z, y):
        z = tf.constant(z, dtype=tf.float32)
        loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        with tf.GradientTape() as tape:
            tape.watch(z)
            loss = loss_fn(tf.constant(y), z)
        slope = tape.gradient(loss, z)
        return tf.nn.log_softmax(z).numpy(), float(loss), np.asarray(slope)

    return SimpleNamespace(
        floats=lambda a: tf.constant(np.asarray(a), dtype=tf.float32),
        labels=lambda a: tf.constant(np.asarray(a), dtype=tf.int64),
        reference=reference,
    )


@pytest.fixture(scope="module")
def batch():
    """Seven rows of four scores, with a class number for each row."""
    rng = np.random.default_rng(5)
    return rng.normal(0, 3, size=(7, 4)), np.array([0, 3, 1, 2, 2, 0, 3])


@pytest.fixture(scope="module")
def wine():
    """178 wines from three grapes, 13 measurements, scaled with the training rows."""
    X, y = load_wine(return_X_y=True)
    order = np.random.default_rng(5).permutation(len(y))
    train, held = order[:124], order[124:]
    mean, spread = X[train].mean(axis=0), X[train].std(axis=0)
    X = (X - mean) / spread
    return X[train], y[train], X[held], y[held]


# Scores of plus and minus 1,000. The first row is sure and right, the second is sure
# and wrong, and the third cannot decide. Its highest score is not that of the table.
HUGE = [[1000.0, -1000.0], [1000.0, -1000.0], [-1000.0, -1000.0]]
HUGE_LABELS = [0, 1, 0]

# --- log_softmax ---------------------------------------------------------------------


def test_log_softmax_of_the_flower_in_the_lesson(impl, tools):
    # exp of 1, 3, 2 is 2.718, 20.086, 7.389, and the total is 30.193. The logarithm of
    # that is 3.408, so the answer is 1 - 3.408, 3 - 3.408 and 2 - 3.408.
    found = np.asarray(impl.log_softmax(tools.floats([[1.0, 3.0, 2.0]])))
    assert np.allclose(found, [[-2.408, -0.408, -1.408]], atol=0.001), (
        f"It should be -2.408, -0.408, -1.408, but you return {np.round(found, 3)}."
    )


def test_log_softmax_matches_the_framework(impl, tools, batch):
    found = np.asarray(impl.log_softmax(tools.floats(batch[0])))
    expected, _, _ = tools.reference(*batch)
    assert found.shape == (7, 4), (
        f"7 rows of 4 scores should stay (7, 4): {found.shape}"
    )
    assert np.allclose(np.exp(found).sum(axis=1), 1, atol=1e-5), (
        "After exp, every row should add up to 1. Work along each row, not each column."
    )
    assert np.allclose(found, expected, atol=1e-5), "It differs from the framework's."


def test_log_softmax_survives_huge_scores(impl, tools):
    found = np.asarray(impl.log_softmax(tools.floats(HUGE)))
    assert np.isfinite(found).all(), (
        f"Scores of 1,000 give {found.tolist()}. Take the highest score of each row "
        "away before exp, and never take the logarithm of a finished probability."
    )
    expected = [[0, -2000], [0, -2000], [-math.log(2)] * 2]
    assert np.allclose(found, expected, atol=1e-3), (
        f"It should be {np.round(expected, 3).tolist()}, not {found.tolist()}."
    )


# --- cross_entropy -------------------------------------------------------------------


def test_cross_entropy_matches_the_framework(impl, tools, batch):
    z, y = batch
    loss = np.asarray(impl.cross_entropy(tools.floats(z), tools.labels(y)))
    assert loss.shape == (), "Return one number, the average over the rows."
    assert loss > 0, "A loss below 0 means that the minus sign is missing."
    _, expected, _ = tools.reference(z, y)
    assert np.isclose(loss, expected, atol=1e-5), (
        f"It should be {expected:.5f}, but it is {loss:.5f}. Pick the true class in "
        "each row, then take the average over the rows."
    )


@pytest.mark.parametrize("classes", [2, 3, 10])
def test_no_idea_costs_ln_k(impl, tools, classes):
    z, y = tools.floats(np.zeros((classes, classes))), tools.labels(np.arange(classes))
    loss = float(impl.cross_entropy(z, y))
    assert math.isclose(loss, math.log(classes), abs_tol=1e-5), (
        f"{classes} equal scores should cost ln({classes}) = {math.log(classes):.4f}, "
        f"not {loss:.4f}."
    )


def test_cross_entropy_survives_huge_scores(impl, tools):
    loss = float(impl.cross_entropy(tools.floats(HUGE), tools.labels(HUGE_LABELS)))
    # The three rows cost 0, 2000 and ln(2).
    expected = (0 + 2000 + math.log(2)) / 3
    assert math.isclose(loss, expected, rel_tol=1e-5), (
        f"It should be {expected:.2f}, but it is {loss:.2f}. Use your log_softmax, "
        "and do not cut off large costs."
    )


# --- grad_wrt_logits -----------------------------------------------------------------


def test_slope_of_the_flower_in_the_lesson(impl, tools):
    # The probabilities are 0.090, 0.665, 0.245, and the truth is the last class.
    z, y = tools.floats([[1.0, 3.0, 2.0]]), tools.labels([2])
    slope = np.asarray(impl.grad_wrt_logits(z, y))
    assert not np.allclose(slope, [[-0.090, -0.665, 0.755]], atol=0.001), (
        "The sign is wrong. It is prediction minus target, not target minus prediction."
    )
    assert np.allclose(slope, [[0.090, 0.665, -0.755]], atol=0.001), (
        f"It should be 0.090, 0.665, -0.755, but you return {np.round(slope, 3)}."
    )


def test_slopes_match_the_framework(impl, tools, batch):
    z, y = batch
    slope = np.asarray(impl.grad_wrt_logits(tools.floats(z), tools.labels(y)))
    _, _, expected = tools.reference(z, y)
    assert slope.shape == expected.shape, "There is one slope for every score."
    assert not np.allclose(slope, 7 * expected, atol=1e-5), (
        "Every slope is 7 times too large, and there are 7 rows. The loss is an "
        "average, so divide by the number of rows."
    )
    assert np.allclose(slope, expected, atol=1e-5), "They differ from the framework's."


def test_slopes_survive_huge_scores(impl, tools):
    slope = impl.grad_wrt_logits(tools.floats(HUGE), tools.labels(HUGE_LABELS))
    expected = np.array([[0, 0], [1, -1], [-0.5, 0.5]]) / 3
    assert np.allclose(np.asarray(slope), expected, atol=1e-5), (
        f"They should be {np.round(expected, 3).tolist()}, not "
        f"{np.asarray(slope).tolist()}."
    )


# --- train_classifier ----------------------------------------------------------------


def test_one_step_matches_the_sum_by_hand(impl, tools):
    # Two equal rows with input 1 and class 1, so there is one batch and one step. Both
    # classes start at p = 0.5, so the slopes are 0.5 and -0.5, and the rate is 1.
    X, y = tools.floats([[1.0], [1.0]]), tools.labels([1, 1])
    W, b, *_ = impl.train_classifier(X, y, classes=2, lr=1.0, epochs=1, seed=0)
    for name, found in (("W", np.asarray(W).ravel()), ("b", np.asarray(b).ravel())):
        assert np.allclose(found, [-0.5, 0.5], atol=1e-5), (
            f"{name} should hold -0.5 and 0.5, but it holds {np.round(found, 3)}. "
            "Divide by the number of rows once, and not twice."
        )


def test_a_short_last_batch_counts_its_own_rows(impl, tools):
    # 17 equal rows make a batch of 16 and one of 1. Each batch has equal rows, so its
    # size must not matter, and two steps follow: p is 0.5, then sigmoid(-2) = 0.119.
    X, y = tools.floats(np.ones((17, 1))), tools.labels(np.ones(17, dtype=int))
    W, *_ = impl.train_classifier(X, y, classes=2, lr=1.0, epochs=1, seed=0)
    found = np.asarray(W).ravel()
    assert np.allclose(found, [-0.619, 0.619], atol=0.001), (
        f"W should hold -0.619 and 0.619, not {np.round(found, 3)}. Cut the 17 rows "
        "into 16 and 1, use both, and average each batch over its own rows."
    )


def test_the_run_starts_at_ln_k_and_improves(impl, tools, wine):
    X, y = tools.floats(wine[0]), tools.labels(wine[1])
    W, b, losses = impl.train_classifier(X, y, classes=3, lr=0.1, epochs=5, seed=0)
    assert np.asarray(W).shape == (13, 3), "W should have shape (inputs, classes)."
    assert np.asarray(b).shape == (3,), "b should hold one number for each class."
    assert len(losses) == 6, (
        f"5 epochs give 6 losses, counting the one at the start, not {len(losses)}."
    )
    assert math.isclose(losses[0], math.log(3), abs_tol=1e-4), (
        f"With zero weights the loss is ln(3) = 1.0986, but yours is {losses[0]:.4f}."
    )
    assert losses[-1] < 0.3, f"After 5 epochs it should be below 0.3: {losses[-1]:.3f}."
    _, last, _ = tools.reference(wine[0] @ np.asarray(W) + np.asarray(b), wine[1])
    assert math.isclose(losses[-1], last, abs_tol=1e-3), (
        "The last loss should be the one of the weights you return, over all rows."
    )


def test_the_seed_decides_the_order(impl, tools, wine):
    X, y = tools.floats(wine[0]), tools.labels(wine[1])

    def weights(seed):
        return np.asarray(impl.train_classifier(X, y, 3, 0.1, 2, seed)[0])

    first, second = weights(3), weights(3)
    assert np.array_equal(first, second), "The same seed should give the same weights."
    assert not np.allclose(first, weights(4), atol=1e-6), (
        "Another seed changes nothing. Shuffle the rows before every epoch."
    )


def test_every_epoch_gets_a_new_order(impl, tools, wine, monkeypatch):
    written, seen = impl.grad_wrt_logits, []

    def watched(z, y):
        seen.append(np.asarray(y).tolist())
        return written(z, y)

    monkeypatch.setattr(impl, "grad_wrt_logits", watched)
    X, y = tools.floats(wine[0]), tools.labels(wine[1])
    impl.train_classifier(X, y, classes=3, lr=0.1, epochs=2, seed=0)
    assert len(seen) == 16, (
        f"124 rows in batches of 16 make 8 steps in each epoch, so grad_wrt_logits is "
        f"called 16 times in two epochs, not {len(seen)} times."
    )
    assert seen[:8] != seen[8:], "Both epochs used the same order. Shuffle in each one."


def test_it_recognises_held_out_wines(impl, tools, wine):
    X_train, y_train, X_held, y_held = wine
    W, b, _ = impl.train_classifier(
        tools.floats(X_train),
        tools.labels(y_train),
        classes=3,
        lr=0.1,
        epochs=30,
        seed=0,
    )
    answers = (X_held @ np.asarray(W) + np.asarray(b)).argmax(axis=1)
    score = float(np.mean(answers == y_held))
    assert score >= 0.9, f"{score:.2f} of the held-out wines are right. Aim for 0.90."


# --- your own work -------------------------------------------------------------------

BUILT_IN = {
    *("softmax", "log_softmax", "cross_entropy", "CrossEntropyLoss", "NLLLoss"),
    *("SparseCategoricalCrossentropy", "CategoricalCrossentropy", "nll_loss"),
    *("sparse_softmax_cross_entropy_with_logits", "softmax_cross_entropy_with_logits"),
    *("sparse_categorical_crossentropy", "categorical_crossentropy"),
    *("optim", "optimizers", "autograd", "backward", "GradientTape"),
}


def test_no_built_in_loss_or_slope(impl):
    code = ast.walk(ast.parse(Path(impl.__file__).read_text(encoding="utf-8")))
    used = sorted({word for node in code for word in names_in(node)} & BUILT_IN)
    assert not used, f"Write this yourself: your file uses {', '.join(used)}."


def names_in(node):
    """Every name an import or an attribute mentions: torch.optim gives "optim"."""
    if isinstance(node, ast.Attribute):
        return [node.attr]
    if isinstance(node, ast.Import | ast.ImportFrom):
        paths = [getattr(node, "module", None) or "", *(a.name for a in node.names)]
        return [word for path in paths for word in path.split(".")]
    return []
