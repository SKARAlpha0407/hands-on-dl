"""Tests for "Walk the record backwards", for PyTorch and for TensorFlow."""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(scope="module")
def fw(request):
    """Tensors, a forward pass and the framework's own gradients to compare with."""
    if request.config.getoption("framework") == "pytorch":
        import torch

        def tensor(values):
            return torch.tensor(np.asarray(values, dtype=np.float64))

        ops = {"matmul": torch.matmul, "relu": torch.relu, "mean": torch.mean}

        def run(record, inputs, output):
            values = {name: tensor(x).requires_grad_() for name, x in inputs.items()}
            follow(record, values, ops)
            exact = torch.autograd.grad(
                values[output],
                list(values.values()),
                allow_unused=True,
                materialize_grads=True,
            )
            values = {name: value.detach() for name, value in values.items()}
            return values, dict(zip(values, exact))

    else:
        import tensorflow as tf

        def tensor(values):
            return tf.constant(np.asarray(values, dtype=np.float64))

        ops = {"matmul": tf.matmul, "relu": tf.nn.relu, "mean": tf.reduce_mean}

        def run(record, inputs, output):
            values = {name: tensor(x) for name, x in inputs.items()}
            with tf.GradientTape() as tape:
                tape.watch(list(values.values()))
                follow(record, values, ops)
            zero = tf.UnconnectedGradients.ZERO
            exact = tape.gradient(values[output], values, unconnected_gradients=zero)
            return values, exact

    return SimpleNamespace(tensor=tensor, run=run)


def follow(record, values, ops):
    ops = {"add": lambda a, b: a + b, "multiply": lambda a, b: a * b, **ops}
    for op, names, result in record:
        values[result] = ops[op](*(values[name] for name in names))


def compare(impl, fw, record, inputs, output="loss"):
    """Every gradient against the framework's, and every shape."""
    values, exact = fw.run(record, inputs, output)
    found = impl.backward(record, values, output)
    missing = set(values) - set(found)
    assert not missing, f"There is no gradient for {sorted(missing)}."
    for name, value in values.items():
        ours, right = np.asarray(found[name]), np.asarray(exact[name])
        assert ours.shape == tuple(value.shape), (
            f"{name} has the shape {tuple(value.shape)}, but its gradient {ours.shape}."
        )
        assert np.allclose(ours, right, rtol=1e-9, atol=1e-10), (
            f"The gradient of {name} is wrong. Yours:\n{ours}\nThe right one:\n{right}"
        )
    return found


# --- unbroadcast ---------------------------------------------------------------------


def test_a_bias_collects_from_every_row(impl, fw):
    # The bias was used once in each row, so its slopes add up: 1 + 3 + 5 and 2 + 4 + 6.
    grad = fw.tensor([[1, 2], [3, 4], [5, 6]])
    found = np.asarray(impl.unbroadcast(grad, (2,)))
    assert not np.allclose(found, [3, 4]), "Add over the rows, do not average."
    assert found.shape == (2,), f"The shape should be (2,), not {found.shape}."
    assert np.allclose(found, [9, 12]), f"It should be [9, 12], not {found}."


@pytest.mark.parametrize(
    ("spread", "shape"),
    [
        ((4, 3), (4, 3)),
        ((4, 3), (4, 1)),
        ((4, 3), (1, 3)),
        ((4, 3), (1, 1)),
        ((4, 3), (1,)),
        ((4, 3), ()),
        ((2, 4, 3), (4, 1)),
        ((3, 3), (3, 1)),
        ((4, 1), (4, 1)),
    ],
)
def test_every_way_to_spread_a_value(impl, fw, spread, shape):
    grad = np.random.default_rng(7).normal(size=spread)
    found = np.asarray(impl.unbroadcast(fw.tensor(grad), shape))
    assert found.shape == shape, (
        f"A gradient of shape {spread} for a value of shape {shape} came back as "
        f"{found.shape}."
    )
    # Every entry collects the slopes of all the places that it was copied to.
    copies = np.broadcast_to(np.arange(np.prod(shape)).reshape(shape), spread)
    right = [grad[copies == entry].sum() for entry in range(found.size)]
    assert np.allclose(found.ravel(), right), "The sums run over the wrong axis."


# --- local_rule ----------------------------------------------------------------------


def rule(impl, fw, op, inputs, upstream):
    parts = impl.local_rule(op, [fw.tensor(x) for x in inputs], fw.tensor(upstream))
    assert isinstance(parts, tuple | list), "Return a tuple, one gradient per input."
    assert len(parts) == len(inputs), f"{op} has {len(inputs)} inputs, so return that."
    for x, part in zip(inputs, parts):
        assert np.shape(part) == np.shape(x), (
            f"An input of {op} has shape {np.shape(x)}, its gradient {np.shape(part)}."
        )
    return [np.asarray(part) for part in parts]


def test_multiply_swaps_the_two_numbers(impl, fw):
    # 3 x 5: a nudge of the 3 counts 5 times, and a nudge of the 5 counts 3 times.
    first, second = rule(impl, fw, "multiply", [3.0, 5.0], 2.0)
    assert np.allclose([first, second], [10, 6]), (
        f"With an upstream of 2 they are 2 x 5 = 10 and 2 x 3 = 6, not {first} and "
        f"{second}."
    )


def test_matmul_by_hand(impl, fw):
    # One row [1, 2] times W, a (2, 1) table. W gets 3 x 1 and 3 x 2, the row 3 x W.
    row, W = rule(impl, fw, "matmul", [[[1, 2]], [[4], [5]]], [[3]])
    assert np.allclose(row, [[12, 15]]), f"The row should get [[12, 15]], not {row}."
    assert np.allclose(W, [[3], [6]]), f"W should get [[3], [6]], not {W}."


def test_relu_passes_or_blocks(impl, fw):
    (found,) = rule(impl, fw, "relu", [[-2.0, 0.0, 3.0]], [5.0, 6.0, 7.0])
    assert found[2] == 7, "Where the input is above 0, the blame passes unchanged."
    assert found[0] == 0, "Where the input is negative, nothing passes."
    assert found[1] == 0, "At exactly 0 this course, like both frameworks, uses 0."


def test_mean_shares_the_blame(impl, fw):
    (found,) = rule(impl, fw, "mean", [[[1, 2, 3], [4, 5, 6]]], 12.0)
    assert np.allclose(found, 2), f"6 entries share 12, so each gets 2, not {found}."


def test_add_hands_the_blame_to_both(impl, fw):
    Z, b = rule(impl, fw, "add", [[[1, 1], [1, 1]], [0, 0]], [[1, 2], [3, 4]])
    assert np.allclose(Z, [[1, 2], [3, 4]]), (
        "The larger input gets `upstream` as it is."
    )
    assert np.allclose(b, [4, 6]), "The bias was used in both rows, so add them up."


def test_an_unknown_operation_is_refused(impl, fw):
    with pytest.raises(ValueError):
        impl.local_rule("cube", [fw.tensor(2.0)], fw.tensor(1.0))


# --- backward ------------------------------------------------------------------------

WALK = [
    ("multiply", ("w1", "km"), "z1"),
    ("relu", ("z1",), "a1"),
    ("multiply", ("w2", "a1"), "pred"),
    ("add", ("pred", "minus_y"), "miss"),
    ("multiply", ("miss", "miss"), "loss"),
]


def test_the_walk_from_the_lesson(impl, fw):
    # pred = 2 x 5 x 2 = 20 and the miss is -4. Back: -8, then w2: -8 x 10 = -80,
    # a1: -8 x 2 = -16, and w1: -16 x 2 = -32.
    inputs = {"w1": 5.0, "km": 2.0, "w2": 2.0, "minus_y": -24.0}
    values, _ = fw.run(WALK, inputs, "loss")
    found = impl.backward(WALK, values, "loss")
    pred, w1, w2 = (float(found[name]) for name in ("pred", "w1", "w2"))
    assert pred != -4, (
        "The slope at the prediction is -8, not -4. The last step reads the miss "
        "twice, so add both of its gradients."
    )
    assert (pred, w1, w2) == (-8, -32, -80), (
        f"pred, w1 and w2 should get -8, -32 and -80, not {pred}, {w1} and {w2}."
    )


NETWORK = [
    ("matmul", ("X", "W1"), "p1"),
    ("add", ("p1", "b1"), "z1"),
    ("relu", ("z1",), "a1"),
    ("matmul", ("a1", "W2"), "p2"),
    ("add", ("p2", "b2"), "pred"),
    ("add", ("pred", "minus_y"), "miss"),
    ("multiply", ("miss", "miss"), "squares"),
    ("mean", ("squares",), "loss"),
]


def test_a_network_with_two_layers(impl, fw):
    rng = np.random.default_rng(7)
    shapes = {"X": (6, 3), "W1": (3, 5), "b1": (5,), "W2": (5, 2), "b2": (2,)}
    inputs = {name: rng.normal(size=shape) for name, shape in shapes.items()}
    compare(impl, fw, NETWORK, {**inputs, "minus_y": rng.normal(size=(6, 2))})


def test_paths_that_meet_are_added(impl, fw):
    # a goes three ways. b and a leave the same step, so they must not share memory.
    record = [
        ("multiply", ("a", "k"), "m"),
        ("add", ("a", "b"), "s"),
        ("add", ("s", "m"), "t"),
        ("multiply", ("t", "a"), "u"),
        ("mean", ("u",), "loss"),
    ]
    rng = np.random.default_rng(1)
    compare(impl, fw, record, {name: rng.normal(size=(2, 3)) for name in "akb"})


def test_values_that_never_reach_the_output(impl, fw):
    # Nothing reads `spare`, and `side` leads nowhere.
    record = [
        ("multiply", ("x", "w"), "z"),
        ("matmul", ("x", "extra"), "side"),
        ("mean", ("z",), "loss"),
        ("relu", ("side",), "late"),
    ]
    rng = np.random.default_rng(2)
    shapes = {"x": (2, 3), "w": (3,), "extra": (3, 4), "spare": (5,)}
    inputs = {name: rng.normal(size=shape) for name, shape in shapes.items()}
    found = compare(impl, fw, record, inputs)
    assert not np.any(np.asarray(found["spare"])), "Nothing uses it, so its slope is 0."


def test_a_long_chain(impl, fw):
    record = [("multiply", (f"h{i}", "w"), f"h{i + 1}") for i in range(300)]
    record.append(("mean", ("h300",), "loss"))
    inputs = {"h0": np.array([1.0, 2.0]), "w": np.array([1.001, 0.999])}
    compare(impl, fw, record, inputs)


def test_every_step_is_visited_once(impl, fw, monkeypatch):
    # Each step reads the last value twice, so there are 2^12 = 4,096 paths to h0.
    record = [("add", (f"h{i}", f"h{i}"), f"h{i + 1}") for i in range(12)]
    values, _ = fw.run(record, {"h0": 1.0}, "h12")
    written, calls = impl.local_rule, []

    def watched(op, inputs, upstream):
        calls.append(op)
        return written(op, inputs, upstream)

    monkeypatch.setattr(impl, "local_rule", watched)
    found = impl.backward(record, values, "h12")
    assert float(found["h0"]) == 4096, f"It should be 4096, not {float(found['h0'])}."
    assert calls, "Let `backward` call `local_rule`."
    assert len(calls) <= 12, (
        f"12 steps took {len(calls)} calls. Do not follow every path: walk the record "
        "once, and add up as you go."
    )


def random_case(seed):
    """Ten random steps on values of shape (3, 3), some of them spread out."""
    rng = np.random.default_rng(seed)
    shapes = {"a": (3, 3), "b": (3, 3), "c": (3,), "d": (3, 1), "e": (1, 3), "f": ()}
    inputs = {name: rng.normal(size=shape) for name, shape in shapes.items()}
    tables, record = ["a", "b"], []
    for step in range(10):
        op = rng.choice(["matmul", "add", "multiply", "relu"])
        first = str(rng.choice(tables))
        others = tables if op == "matmul" else [*tables, "c", "d", "e", "f"]
        names = (first,) if op == "relu" else (first, str(rng.choice(others)))
        record.append((str(op), names, f"t{step}"))
        tables.append(f"t{step}")
    return [*record, ("mean", (tables[-1],), "loss")], inputs


@pytest.mark.parametrize("seed", range(12))
def test_random_records(impl, fw, seed):
    compare(impl, fw, *random_case(seed))


def test_the_values_stay_as_they_were(impl, fw):
    inputs = {"w1": 5.0, "km": 2.0, "w2": 2.0, "minus_y": -24.0}
    values, _ = fw.run(WALK, inputs, "loss")
    before, record = {name: float(value) for name, value in values.items()}, list(WALK)
    first = impl.backward(record, values, "loss")
    second = impl.backward(record, values, "loss")
    assert record == WALK, (
        "The record was changed. Use `reversed(record)` to walk back."
    )
    assert {name: float(value) for name, value in values.items()} == before, (
        "`values` was changed. Collect the gradients in a dictionary of their own."
    )
    assert float(first["w1"]) == float(second["w1"]), (
        "A second call gave another answer."
    )


def test_the_framework_does_not_do_the_work(impl):
    code = ast.walk(ast.parse(Path(impl.__file__).read_text(encoding="utf-8")))
    words = {word for node in code for word in names_in(node)}
    helpers = {"autograd", "GradientTape", "backward", "vjp", "grad", "gradients"}
    used = sorted(words & helpers)
    assert not used, f"Your file uses {used}. Work the slopes out yourself."


def names_in(node):
    """Every name an import or an attribute mentions, such as x.backward."""
    if isinstance(node, ast.Attribute):
        return [node.attr]
    if isinstance(node, ast.Import | ast.ImportFrom):
        paths = [getattr(node, "module", None) or "", *(a.name for a in node.names)]
        return [word for path in paths for word in path.split(".")]
    return []
