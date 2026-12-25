"""Tests for "A release gate and a model card". PyTorch and TensorFlow."""

import subprocess
import sys

import numpy as np
import pytest

MEAN, SPREAD = np.array([50.0, 120.0, 5.0]), np.array([10.0, 20.0, 1.0])
LABELS = ["low", "middle", "high"]
ROWS = (MEAN + SPREAD * np.random.default_rng(0).normal(size=(6, 3))).astype("float32")

RELOAD = """
import importlib.util, sys
import numpy as np
spec = importlib.util.spec_from_file_location("fresh", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
bundle = module.load_bundle(sys.argv[2])
np.save(sys.argv[3], module.predict_safe(bundle, np.load(sys.argv[4])))
print("|".join(bundle["labels"]))
"""


def expected(model, impl, rows):
    """Softmax of the model's raw scores for rows scaled the right way."""
    X = ((rows - MEAN) / SPREAD).astype("float32")
    if hasattr(impl, "torch"):
        with impl.torch.inference_mode():
            z = model(impl.torch.from_numpy(X)).numpy()
    else:
        z = model(X, training=False).numpy()
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


@pytest.fixture(scope="module")
def saved(impl, tmp_path_factory):
    model = impl.make_model(3, 3)
    folder = tmp_path_factory.mktemp("release") / "bundle"
    impl.save_bundle(model, {"mean": MEAN, "spread": SPREAD}, LABELS, folder)
    return model, folder


def test_a_fresh_process_gives_the_same_outputs(impl, saved, tmp_path):
    model, folder = saved
    np.save(tmp_path / "rows.npy", ROWS)
    args = [impl.__file__, folder, tmp_path / "out.npy", tmp_path / "rows.npy"]
    run = subprocess.run(
        [sys.executable, "-c", RELOAD, *map(str, args)], capture_output=True, text=True
    )
    assert run.returncode == 0, (
        f"Reloading in a new program failed:\n{run.stderr[-900:]}"
    )
    got = np.load(tmp_path / "out.npy")
    assert np.allclose(got, expected(model, impl, ROWS), atol=1e-5), (
        "The reloaded bundle gives other outputs. Save the weights, mean and spread, "
        "and scale the raw rows before the model sees them."
    )
    assert run.stdout.strip().splitlines()[-1] == "low|middle|high", "Labels were lost."


def test_predict_takes_raw_units_and_returns_probabilities(impl, saved):
    bundle = impl.load_bundle(saved[1])
    probs = np.asarray(impl.predict_safe(bundle, ROWS.tolist()))
    assert probs.shape == (6, 3), f"Six rows and three classes, not {probs.shape}."
    assert np.allclose(probs.sum(1), 1, atol=1e-5), "Each row must add up to 1."
    assert np.allclose(probs, expected(saved[0], impl, ROWS), atol=1e-5), (
        "Scale each raw row with (row - mean) / spread before the model."
    )


@pytest.mark.parametrize(
    "rows, word",
    [
        ([1.0, 2.0, 3.0], "shape"),
        ([[1.0, 2.0]], "shape"),
        ([[1.0, 2.0, 3.0, 4.0]], "shape"),
        ([[1.0, float("nan"), 3.0]], "finite"),
        ([[1.0, 2.0, float("inf")]], "finite"),
    ],
)
def test_bad_rows_get_a_clear_error(impl, saved, rows, word):
    bundle = impl.load_bundle(saved[1])
    with pytest.raises(Exception) as caught:
        impl.predict_safe(bundle, rows)
    if isinstance(caught.value, NotImplementedError):
        raise caught.value
    assert isinstance(caught.value, ValueError) and word in str(caught.value), (
        f"For {rows}, raise ValueError with the word {word!r} in the message."
    )


def test_quantise_by_hand(impl):
    # The range is 5.1, so one step is 0.02. 0.033 is nearest to step 2.
    q, low, step = impl.quantise_int8(np.array([0.0, 0.033, 5.1]))
    assert np.isclose(step, 0.02), f"The step is 5.1 / 255 = 0.02, not {step}."
    assert q.dtype == np.int8, f"Store the codes as int8, not {q.dtype}."
    assert list(q) == [-128, -126, 127], (
        f"The codes are -128, -126, 127, not {list(q)}."
    )
    assert np.isclose(low, 0), "low is the smallest weight."


@pytest.mark.parametrize("seed", [0, 1000, 2000])
def test_rounding_error_is_at_most_half_a_step(impl, seed):
    w = np.random.default_rng(seed).normal(2, 3, (20, 30))
    q, low, step = impl.quantise_int8(w)
    back = low + step * (q.astype("float64") + 128)
    assert q.shape == w.shape and np.abs(back - w).max() <= step / 2 + 1e-9, (
        "Every weight must come back within half a step."
    )


def test_equal_weights(impl):
    q, low, step = impl.quantise_int8(np.full(4, 0.7))
    assert np.allclose(low + step * (q.astype("float64") + 128), 0.7), (
        "When all weights are equal the step would be 0. Use 1.0 then."
    )


def gate(impl, old_wrong, new_wrong, floor=0.8, max_drop=0.05):
    """80 rows from the north and 20 from the south. The listed rows are wrong."""
    y = np.zeros(100, int)
    groups = np.repeat(["north", "south"], [80, 20])

    def model(wrong):
        def predict(X):
            out = np.zeros(len(X), int)
            out[list(wrong)] = 1
            return out

        return predict

    limits = {"floor": floor, "max_drop": max_drop}
    data = (np.zeros((100, 1)), y)
    return impl.release_gate(model(old_wrong), model(new_wrong), data, groups, limits)


def names(reasons):
    return sorted({reason.split(":")[0] for reason in reasons})


def test_a_good_model_passes(impl):
    assert gate(impl, range(5), range(5)) == [], "95% everywhere should pass."


def test_one_group_below_the_floor_refuses(impl):
    # South is right on 12 of 20 rows (60%), everyone on 92 of 100.
    reasons = gate(impl, range(80, 88), range(80, 88))
    assert names(reasons) == ["south"], f"Only the south is below 0.8, not {reasons}."


def test_everyone_below_the_floor_refuses(impl):
    wrong = [*range(0, 30), *range(80, 82)]
    assert "everyone" in names(gate(impl, wrong, wrong)), "68% overall is too low."


def test_a_drop_in_one_group_refuses(impl):
    # South falls from 100% to 85%: above the floor, but a drop of 15 points.
    reasons = gate(impl, [], range(80, 83))
    assert names(reasons) == ["south"], f"The south lost 15 points: {reasons}."


def test_a_better_new_model_is_not_a_drop(impl):
    assert gate(impl, range(10), []) == [], "Getting better is not a reason to refuse."


def test_exactly_at_the_limits_passes(impl):
    # South falls from 20 to 16 rows: 80%, a drop of 20 points.
    assert gate(impl, [], range(80, 84), floor=0.8, max_drop=0.2) == [], (
        "A value exactly at a limit passes."
    )


INFO = {
    "intended_use": "sort follow-up visits",
    "out_of_scope": "diagnosis",
    "data": "simulated rows",
    "performance": {"north": 0.9, "south": 0.61234},
    "limits": "weak in the south",
    "monitoring": "weekly drift check",
    "rollback": "previous bundle",
    "owner": "the clinic lead",
}


def test_the_card_has_every_section_in_order(impl):
    card = impl.model_card(INFO)
    heads = [line[3:].strip() for line in card.splitlines() if line.startswith("## ")]
    assert heads == list(impl.SECTIONS.values()), f"Wrong headings: {heads}"
    for key, value in INFO.items():
        if key != "performance":
            assert value in card, f"The text for {key} is missing."
    for text in ["north", "0.900", "south", "0.612"]:
        assert text in card, f"Performance must show {text}: one line for each group."


@pytest.mark.parametrize("key", list(INFO))
def test_an_empty_section_is_refused(impl, key):
    for info in [{**INFO, key: ""}, {k: v for k, v in INFO.items() if k != key}]:
        with pytest.raises(Exception) as caught:
            impl.model_card(info)
        if isinstance(caught.value, NotImplementedError):
            raise caught.value
        assert isinstance(caught.value, ValueError) and key in str(caught.value), (
            f"Raise ValueError that names {key!r}."
        )
