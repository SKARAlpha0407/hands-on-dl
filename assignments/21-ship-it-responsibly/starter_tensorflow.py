"""A release gate and a model card, tensorflow: starter."""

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
    raise NotImplementedError(
        "save the weights, the mean, the spread and the labels in the folder"
    )


def load_bundle(path):
    """Read the folder again, in a program that has never seen the model.

    Returns a dictionary with the keys "model", "mean", "spread" and "labels".
    """
    raise NotImplementedError(
        "rebuild the model and return it with mean, spread and labels"
    )


def predict_safe(bundle, rows):
    """Probabilities, shape (n, classes), for rows in raw units.

    `rows` is a list of lists or an array of shape (n, columns). Raise ValueError
    with a message that says what is wrong: "shape" for anything but a table with
    the right number of columns, "finite" for NaN or infinity. Then scale the rows
    with the bundle's mean and spread, and turn raw scores into probabilities.
    """
    raise NotImplementedError(
        "check the rows, scale them, run the model, apply softmax"
    )


def quantise_int8(weights):
    """Store weights in 8 bits. Returns (q, low, step).

    `step` is (largest - smallest) / 255, or 1.0 if all weights are equal. `q` is an
    int8 array of the same shape, from -128 to 127, and each weight is close to
    low + step * (q + 128), no further away than half a step.
    """
    raise NotImplementedError(
        "divide the range into 255 steps and round each weight to the nearest one"
    )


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
    raise NotImplementedError(
        "work out old and new accuracy for everyone and for each group"
    )


def model_card(info):
    """Return a model card as Markdown text.

    It has one "## " heading for each entry of SECTIONS, in that order, with the text
    from `info[key]` below it. `info["performance"]` is a dictionary of group name to
    accuracy: write one line for each, with three decimals. Raise ValueError that
    names the key if a key is missing or its value is empty.
    """
    raise NotImplementedError(
        "check that every key is filled in, then write the headings and texts"
    )
