import numpy as np
import pytest
from sklearn.datasets import load_digits

digits = load_digits()
X_ALL = digits.data.astype("float32") / 16
Y_ALL = digits.target.astype("int64")
REFERENCE = np.stack([X_ALL[1000:][Y_ALL[1000:] == k][:10].mean(0) for k in range(10)])
SEEDS = (0, 1000, 2000)


def setup(impl, seed, fault="healthy"):
    """A model, a batch of 32 digits and a config, with at most one planted fault."""
    rng = np.random.default_rng(seed)
    rows = rng.permutation(1000)[:32]
    X, y = X_ALL[rows], Y_ALL[rows]
    W1 = rng.normal(0, 0.2, (64, 32)).astype("float32")
    W2 = rng.normal(0, 0.2, (32, 10)).astype("float32")
    config = {"rate": 0.1, "classes": 10, "reference": REFERENCE}
    if fault == "wrong-labels":
        y = np.roll(y, 1)
    if fault == "unscaled-inputs":
        X = X * 16
    if fault == "rate-too-high":
        config["rate"] = 30.0
    model = impl.build_model(
        W1, W2, softmax=fault == "output-softmax", freeze=fault == "frozen-layer"
    )
    return model, (X, y), config


def unchanged(impl, model, before):
    return all(np.array_equal(a, b) for a, b in zip(before, impl.get_weights(model)))


@pytest.mark.parametrize("seed", SEEDS)
def test_first_loss(impl, seed):
    model, batch, _ = setup(impl, seed)
    assert impl.check_first_loss(model, batch, 10), "A healthy start is near ln(10)."
    model, batch, _ = setup(impl, seed, "unscaled-inputs")
    assert not impl.check_first_loss(model, batch, 10), "A loss above 6 is not healthy."


def test_first_loss_uses_the_number_of_classes(impl):
    # Weights of 0 give every class the same score: the loss is ln(1000) = 6.9.
    zero = impl.build_model(
        np.zeros((64, 8), "float32"), np.zeros((8, 1000), "float32")
    )
    batch = (X_ALL[:8], Y_ALL[:8])
    assert impl.check_first_loss(zero, batch, 1000), "Expect ln(classes), here 6.9."
    assert not impl.check_first_loss(zero, batch, 10), "6.9 is far from ln(10) = 2.3."


def test_can_overfit(impl):
    model, batch, _ = setup(impl, 0)
    before = impl.get_weights(model)
    assert impl.can_overfit(model, batch), "A healthy model learns 32 digits by heart."
    assert unchanged(impl, model, before), "Train a copy, not the model itself."
    model, batch, _ = setup(impl, 0, "output-softmax")
    assert not impl.can_overfit(model, batch), (
        "With a softmax too many, the loss on ten classes cannot go below 1.46."
    )


def test_wrong_labels_can_still_be_learned(impl):
    model, batch, _ = setup(impl, 1000, "wrong-labels")
    assert impl.can_overfit(model, batch), "600 steps are enough to memorise 32 rows."


@pytest.mark.parametrize("rate", [0.1, 0.5])
def test_update_ratios(impl, rate):
    # One row, zero output weights: the scores are 0 and every p is 0.5. The hidden
    # table does not move. The output table holds [1, 1] in its gradient pattern.
    model = impl.build_model(np.ones((1, 1), "float32"), np.ones((1, 2), "float32"))
    batch = (np.ones((1, 1), "float32"), np.array([0]))
    before = impl.get_weights(model)
    got = impl.update_ratios(model, batch, rate)
    assert len(got) == 2, "One number for each table of weights, not for the biases."
    # p = (0.5, 0.5), so the change is rate * (0.5, -0.5) and the table is (1, 1).
    assert got[0] == pytest.approx(0, abs=1e-6)
    assert got[1] == pytest.approx(rate / 2, rel=1e-4), "Length of change / weights."
    assert unchanged(impl, model, before), "Take the step on a copy."


def test_frozen_table_gives_zero(impl):
    model, batch, _ = setup(impl, 0, "frozen-layer")
    ratios = impl.update_ratios(model, batch)
    assert ratios[0] == 0 and ratios[1] > 0, f"Layer 1 is frozen, but you got {ratios}."


def test_dead_unit_share(impl):
    # Unit 1 fires for row 1 only, unit 2 never, unit 3 always: one of three is dead.
    W1 = np.array([[1, -1, 1], [-1, -1, 1]], "float32")
    model = impl.build_model(W1, np.ones((3, 2), "float32"))
    X = np.array([[1, 0], [0, 1]], "float32")
    got = impl.dead_unit_share(model, (X, np.array([0, 1])))
    assert got == pytest.approx(1 / 3), (
        "A dead unit gives 0 for every row. Do not count single zeros."
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_no_false_alarm(impl, seed):
    model, batch, config = setup(impl, seed)
    before = impl.get_weights(model)
    got = impl.diagnose(model, batch, config)
    assert got == "healthy", f"Nothing is broken here, but you said {got!r}."
    assert unchanged(impl, model, before), "diagnose must not change the model."


def test_verdicts(impl):
    """At least 14 of 15: five faults, three seeds far apart."""
    wrong = []
    for seed in SEEDS:
        for fault in impl.LABELS[1:]:
            got = impl.diagnose(*setup(impl, seed, fault))
            assert got in impl.LABELS, f"{got!r} is not in LABELS."
            if got != fault:
                wrong.append(f"seed {seed}: {fault} called {got}")
    assert len(wrong) <= 1, "\n".join(wrong)
