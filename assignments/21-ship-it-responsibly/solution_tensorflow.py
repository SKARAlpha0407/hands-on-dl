"""A release gate and a model card, tensorflow: solution."""

import json
from pathlib import Path

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

SECTIONS = {
    "intended_use": "Intended use",
    "out_of_scope": "Out of scope",
    "data": "Data",
    "performance": "Performance",
    "limits": "Limits",
    "monitoring": "Monitoring",
    "rollback": "Rollback",
    "owner": "Owner",
}


def make_model(columns, classes):
    """The network. Given to you."""
    return keras.Sequential(
        [
            keras.Input((columns,)),
            layers.Dense(16, activation="relu"),
            layers.Dense(classes),
        ]
    )


def save_bundle(model, stats, labels, path):
    """Write everything that serving needs into the folder `path`.

    `stats` is {"mean": array, "spread": array}, one number for each column, and
    `labels` is a list of class names. Make the folder if it does not exist.
    """
    folder = Path(path)
    folder.mkdir(parents=True, exist_ok=True)
    model.save(folder / "model.keras")
    facts = {
        "mean": np.asarray(stats["mean"]).tolist(),
        "spread": np.asarray(stats["spread"]).tolist(),
        "labels": list(labels),
    }
    (folder / "facts.json").write_text(json.dumps(facts))


def load_bundle(path):
    """Read the folder again, in a program that has never seen the model.

    Returns a dictionary with the keys "model", "mean", "spread" and "labels".
    """
    folder = Path(path)
    facts = json.loads((folder / "facts.json").read_text())
    return {
        "model": keras.models.load_model(folder / "model.keras"),
        "mean": np.array(facts["mean"], dtype="float32"),
        "spread": np.array(facts["spread"], dtype="float32"),
        "labels": facts["labels"],
    }


def predict_safe(bundle, rows):
    """Probabilities, shape (n, classes), for rows in raw units.

    `rows` is a list of lists or an array of shape (n, columns). Raise ValueError
    with a message that says what is wrong: "shape" for anything but a table with
    the right number of columns, "finite" for NaN or infinity. Then scale the rows
    with the bundle's mean and spread, and turn raw scores into probabilities.
    """
    X = np.asarray(rows, dtype="float32")
    if X.ndim != 2 or X.shape[1] != len(bundle["mean"]):
        raise ValueError(f"wrong shape {X.shape}: need (n, {len(bundle['mean'])})")
    if not np.isfinite(X).all():
        raise ValueError("every value must be a finite number")
    X = ((X - bundle["mean"]) / bundle["spread"]).astype("float32")
    scores = bundle["model"](X, training=False)
    return keras.ops.softmax(scores, axis=1).numpy()


def quantise_int8(weights):
    """Store weights in 8 bits. Returns (q, low, step).

    `step` is (largest - smallest) / 255, or 1.0 if all weights are equal. `q` is an
    int8 array of the same shape, from -128 to 127, and each weight is close to
    low + step * (q + 128), no further away than half a step.
    """
    w = np.asarray(weights, dtype="float64")
    low = float(w.min())
    step = float(w.max() - low) / 255 or 1.0
    q = (np.round((w - low) / step) - 128).astype("int8")
    return q, low, step


def release_gate(old, new, data, groups, limits):
    """Return the reasons to refuse the new model. An empty list means: ship.

    `old` and `new` are functions that take rows and return class numbers. `data`
    is (X, y). `groups` holds one group name for each row. `limits` is
    {"floor": lowest accuracy allowed, "max_drop": largest loss against `old`}.
    Check "everyone" and each group separately. A group is refused if its accuracy
    with `new` is below the floor, or if it is more than `max_drop` below its
    accuracy with `old`. Exactly at a limit passes. Each reason is a string that
    starts with the group's name and a colon, such as "north: ...".
    """
    X, y = data
    right_old = np.asarray(old(X)) == y
    right_new = np.asarray(new(X)) == y
    groups = np.asarray(groups)
    rows = {"everyone": np.ones(len(y), bool)}
    rows.update({str(name): groups == name for name in np.unique(groups)})
    reasons = []
    for name, pick in rows.items():
        before, after = right_old[pick].mean(), right_new[pick].mean()
        if after < limits["floor"]:
            reasons.append(f"{name}: accuracy {after:.3f} is below the floor")
        if before - after > limits["max_drop"] + 1e-9:
            reasons.append(f"{name}: accuracy fell by {before - after:.3f}")
    return reasons


def model_card(info):
    """Return a model card as Markdown text.

    It has one "## " heading for each entry of SECTIONS, in that order, with the text
    from `info[key]` below it. `info["performance"]` is a dictionary of group name to
    accuracy: write one line for each, with three decimals. Raise ValueError that
    names the key if a key is missing or its value is empty.
    """
    for key in SECTIONS:
        if not info.get(key):
            raise ValueError(f"the model card needs a value for {key!r}")
    parts = []
    for key, heading in SECTIONS.items():
        value = info[key]
        if key == "performance":
            value = "\n".join(f"- {name}: {score:.3f}" for name, score in value.items())
        parts.append(f"## {heading}\n\n{value}")
    return "\n\n".join(parts) + "\n"
