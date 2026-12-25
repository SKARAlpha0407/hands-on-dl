"""Tests for "Change one thing and measure it". They work for PyTorch and for Keras."""

import numpy as np
import pytest


@pytest.fixture(scope="module")
def scores_of():
    """Gives the 10 scores for each row, as a NumPy array."""

    def run(model, X):
        X = np.asarray(X, dtype="float32")
        if hasattr(model, "predict"):  # a Keras model
            return model.predict(X, verbose=0)
        import torch

        with torch.inference_mode():
            return model(torch.from_numpy(X)).numpy()

    return run


# --- build_model ---------------------------------------------------------------------


def test_ten_scores_for_each_picture(impl, scores_of):
    scores = scores_of(impl.build_model(16), np.zeros((5, 64)))
    assert scores.shape == (5, 10), (
        f"5 pictures should give 5 rows of 10 scores, not {scores.shape}."
    )


def test_hidden_sets_the_size_of_the_hidden_layer(impl):
    # 64 weights and a bias for each hidden unit, then 10 outputs that each have
    # `hidden` weights and a bias. For 7 units: 65 x 7 + 10 x 8 = 535.
    count = count_numbers(impl.build_model(7))
    assert count == 535, (
        f"With 7 hidden units the model should hold 65 x 7 + 10 x 8 = 535 numbers, "
        f"but it holds {count}. Use `hidden` for the size of the one hidden layer."
    )


def count_numbers(model):
    if hasattr(model, "count_params"):
        return model.count_params()
    return sum(numbers.numel() for numbers in model.parameters())


def test_there_is_a_relu_and_no_softmax(impl, scores_of):
    model = impl.build_model(32)
    X = np.random.default_rng(0).uniform(-1, 1, size=(8, 64))
    nothing = scores_of(model, np.zeros((1, 64)))
    bends = scores_of(model, X) + scores_of(model, -X) - 2 * nothing
    assert np.abs(bends).max() > 1e-3, (
        "The model is one straight line from input to output. Put a ReLU after the "
        "hidden layer."
    )
    sums = scores_of(model, X).sum(axis=1)
    assert not np.allclose(sums, 1, atol=1e-3), (
        "The outputs add up to 1. Return raw scores: the loss does the rest."
    )


# --- majority_baseline ---------------------------------------------------------------


def test_baseline_by_hand(impl):
    # 3 is the most common training label. Two of the five test labels are a 3: 2 / 5.
    found = impl.majority_baseline(np.array([3, 3, 3, 8, 1]), np.array([8, 3, 8, 8, 3]))
    assert not np.isclose(found, 0.6), (
        "0.6 is what you get from the most common test label. Count `train_labels`."
    )
    assert np.isclose(found, 0.4), f"2 of the 5 are right, so 0.4, not {found}."


def test_baseline_on_the_digits(impl):
    _, y_train, _, y_held = impl.load_data()
    found = impl.majority_baseline(y_train, y_held)
    assert np.isclose(found, 46 / 540), (
        f"The lesson's baseline is 0.085, and yours is {found:.3f}."
    )


# --- train_and_score -----------------------------------------------------------------


def test_it_beats_the_baseline_by_far(impl):
    score = impl.train_and_score(hidden=32, epochs=20, seed=0)
    _, y_train, _, y_held = impl.load_data()
    baseline = impl.majority_baseline(y_train, y_held)
    assert 0 <= score <= 1, f"Return a share between 0 and 1, not {score}."
    assert score > baseline + 0.8, (
        f"The model scores {score:.3f}, and the baseline is {baseline:.3f}. After 20 "
        "epochs it should be at least 0.8 above."
    )


def test_the_same_seed_gives_the_same_score(impl):
    # After one epoch, scores with different random numbers are far apart. After many
    # epochs they are close, and a missing seed could go unnoticed. The runs in between,
    # with other seeds, find a seed that is set too late, after the model was built.
    scores = []
    for other in (1, 2, 3, 4):
        impl.train_and_score(hidden=32, epochs=1, seed=other)
        scores.append(impl.train_and_score(hidden=32, epochs=1, seed=0))
    assert max(scores) - min(scores) < 0.005, (
        f"Four runs with seed 0 gave {', '.join(f'{score:.3f}' for score in scores)}. "
        "Set the seed before you build the model, because the model starts with random "
        "numbers."
    )


def test_seed_epochs_and_hidden_all_matter(impl):
    def short(hidden=32, epochs=1, seed=0):
        return impl.train_and_score(hidden, epochs, seed)

    first = short()
    assert len({first, short(seed=1000), short(seed=2000)}) > 1, (
        "Three seeds gave the same score. Use `seed`, not a fixed number."
    )
    assert short(epochs=8) > first + 0.1, (
        "8 epochs should score far higher than 1. Is `epochs` used?"
    )
    assert short(hidden=1, epochs=8) < 0.6, (
        "One hidden unit cannot do this well. Is `hidden` passed on to build_model?"
    )


def test_the_score_comes_from_held_out_pictures(impl, monkeypatch):
    # Every held-out label is moved up by one, so an honest model is wrong nearly
    # always. A high score means that it was trained or scored on the wrong pictures.
    X_train, y_train, X_held, y_held = impl.load_data()
    moved = (y_held + 1) % 10
    monkeypatch.setattr(impl, "load_data", lambda: (X_train, y_train, X_held, moved))
    score = impl.train_and_score(hidden=32, epochs=10, seed=0)
    assert score < 0.08, (
        f"We gave the held-out pictures wrong labels, but you report {score:.3f}. "
        "Train on X_train and y_train only, and score on X_held and y_held only."
    )


def test_every_epoch_mixes_the_pictures(impl, monkeypatch):
    # We hand you the training pictures sorted: every 0 first, then every 1, and so on.
    # Mixed again in each epoch, they teach as well as before. In this order, they do
    # not: the last batches hold only 9s, and the model forgets the other digits.
    X_train, y_train, X_held, y_held = impl.load_data()
    order = np.argsort(y_train, kind="stable")
    in_order = (X_train[order], y_train[order], X_held, y_held)
    monkeypatch.setattr(impl, "load_data", lambda: in_order)
    score = impl.train_and_score(hidden=32, epochs=10, seed=0)
    assert score > 0.75, (
        f"With sorted training pictures you score only {score:.3f}. Shuffle them in "
        "every epoch."
    )
