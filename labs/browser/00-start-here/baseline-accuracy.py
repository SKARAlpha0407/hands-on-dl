"""
title: Accuracy, and the baseline beside it
prompt: Finish both functions. `accuracy` returns the share of predictions that match
    their labels. `majority_baseline` finds the most common label in the training
    examples, answers it for every held-out example, and returns the accuracy of that.
hint: `pred == target` gives True or False for each example, and `np.mean` counts True
    as 1 and False as 0. For the baseline, `np.bincount(y_train)` counts each label, and
    `.argmax()` gives the label with the highest count.
"""

# --- starter ---
import numpy as np


def accuracy(pred, target):
    return 0.0  # your code here


def majority_baseline(y_train, y_held):
    return 0.0  # your code here


# A storm alarm at a mountain hut. 1 means storm, 0 means no storm. We made this up.
y_train = np.array([0] * 45 + [1] * 5)
y_held = np.array([0] * 18 + [1] * 2)
alarm = np.array([0] * 16 + [1] * 2 + [0] + [1])  # what the alarm said

print("the alarm's accuracy:", accuracy(alarm, y_held))
print("the baseline:        ", majority_baseline(y_train, y_held))


# --- solution ---
import numpy as np


def accuracy(pred, target):
    return np.mean(pred == target)


def majority_baseline(y_train, y_held):
    common = np.bincount(y_train).argmax()
    return accuracy(np.full(len(y_held), common), y_held)


# A storm alarm at a mountain hut. 1 means storm, 0 means no storm. We made this up.
y_train = np.array([0] * 45 + [1] * 5)
y_held = np.array([0] * 18 + [1] * 2)
alarm = np.array([0] * 16 + [1] * 2 + [0] + [1])  # what the alarm said

print("the alarm's accuracy:", accuracy(alarm, y_held))
print("the baseline:        ", majority_baseline(y_train, y_held))


# --- tests ---
def test_accuracy_counts_the_matches():
    "Three right out of four is 0.75"
    found = accuracy(np.array([3, 8, 8, 1]), np.array([3, 8, 3, 1]))
    assert found != 0, "accuracy still returns 0. Compare `pred` with `target`."
    assert not np.isclose(found, 3), "That is a count. Divide it by how many there are."
    assert not np.isclose(found, 75), (
        "Return a share between 0 and 1, not a percentage."
    )
    assert np.isclose(found, 0.75), f"3 of 4 are right, so 0.75, but you gave {found}."


def test_accuracy_when_all_is_wrong():
    "Nothing right is 0, and all right is 1"
    labels = np.array([0, 1, 2])
    assert np.isclose(accuracy(labels, labels), 1), "All three match, so return 1."
    assert np.isclose(accuracy(labels + 1, labels), 0), "None match, so return 0."


def test_baseline_by_hand():
    "Labels 7, 7, 2 in training, and 7, 2, 2, 7, 5 held out: 2 of 5"
    found = majority_baseline(np.array([7, 7, 2]), np.array([7, 2, 2, 7, 5]))
    assert found != 0, "majority_baseline still returns 0."
    assert np.isclose(found, 0.4), (
        f"7 is the most common training label, and 2 of the 5 are a 7, so 0.4. "
        f"You gave {found}."
    )


def test_baseline_learns_from_training_labels_only():
    "The common label comes from the training examples"
    found = majority_baseline(np.array([1, 1, 1, 4]), np.array([4, 4, 4, 1]))
    assert not np.isclose(found, 0.75), (
        "You took the most common label of the held-out examples. A model never sees "
        "those labels, so count `y_train`."
    )
    assert np.isclose(found, 0.25), f"Always answering 1 gives 0.25, not {found}."


def test_the_storm_alarm():
    "The alarm scores 0.85, and the baseline 0.9"
    assert np.isclose(accuracy(alarm, y_held), 0.85), "17 of its 20 answers are right."
    assert np.isclose(majority_baseline(y_train, y_held), 0.9), (
        'Always answering "no storm" is right 18 times out of 20.'
    )
