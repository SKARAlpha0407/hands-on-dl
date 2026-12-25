"""
title: Which scaling does it expect?
prompt: Pixels run from 0 to 255. Write the two common rules, from 0 to 1 and from
    -1 to 1. Run, compare the two scores, and set `best` to the rule that the
    mystery backbone was trained with.
hint: For 0 to 1, divide by 255. For -1 to 1, divide by 127.5 and subtract 1.
"""

# --- starter ---
import numpy as np


def mystery_backbone(x):
    """Somebody else trained this. It says True for a picture that is bright."""
    return x.mean(axis=(1, 2)) > 0


rng = np.random.default_rng(15)
levels = np.repeat([60, 200], 50)  # 50 dark pictures, then 50 bright ones
photos = np.clip(levels[:, None, None] + rng.normal(0, 30, (100, 8, 8)), 0, 255)
is_bright = levels > 127


def zero_to_one(pixels):
    return pixels  # your code here


def minus_one_to_one(pixels):
    return pixels  # your code here


for name, rule in [
    ("zero_to_one", zero_to_one),
    ("minus_one_to_one", minus_one_to_one),
]:
    score = np.mean(mystery_backbone(rule(photos)) == is_bright)
    print(f"{name:18} {score:.2f}")
best = "?"  # "zero_to_one" or "minus_one_to_one"

# --- solution ---
import numpy as np


def mystery_backbone(x):
    """Somebody else trained this. It says True for a picture that is bright."""
    return x.mean(axis=(1, 2)) > 0


rng = np.random.default_rng(15)
levels = np.repeat([60, 200], 50)  # 50 dark pictures, then 50 bright ones
photos = np.clip(levels[:, None, None] + rng.normal(0, 30, (100, 8, 8)), 0, 255)
is_bright = levels > 127


def zero_to_one(pixels):
    return pixels / 255


def minus_one_to_one(pixels):
    return pixels / 127.5 - 1


for name, rule in [
    ("zero_to_one", zero_to_one),
    ("minus_one_to_one", minus_one_to_one),
]:
    score = np.mean(mystery_backbone(rule(photos)) == is_bright)
    print(f"{name:18} {score:.2f}")
best = "minus_one_to_one"


# --- tests ---
def test_zero_to_one():
    "0 becomes 0 and 255 becomes 1"
    out = zero_to_one(np.array([0.0, 255.0]))
    assert np.allclose(out, [0, 1]), f"Expected 0 and 1, got {out}. Divide by 255."


def test_minus_one_to_one():
    "0 becomes -1 and 255 becomes 1"
    out = minus_one_to_one(np.array([0.0, 127.5, 255.0]))
    assert np.allclose(out, [-1, 0, 1]), f"Expected -1, 0, 1, got {out}."


def test_the_right_rule_is_named():
    "`best` names the rule with the higher score"
    assert best == "minus_one_to_one", (
        "Compare the two printed scores. Under one rule the backbone calls every "
        "picture bright, so it is right only half the time."
    )
