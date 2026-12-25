"""
title: Split by patient
prompt: Finish `patient_split`. It returns the row numbers for training and for
    testing. The share `test_share` counts patients, not rows. All rows of one patient
    land on the same side, and the seed decides who is tested.
hint: Take the different patient numbers with `np.unique`, mix them with
    `np.random.default_rng(seed).permutation`, and keep the first few for testing.
    Then `np.isin` tells you which rows belong to them.
"""

# --- starter ---
import numpy as np


def patient_split(patients, test_share, seed):
    # This splits rows. Make it split patients.
    order = np.random.default_rng(seed).permutation(len(patients))
    cut = round(test_share * len(patients))
    return order[cut:], order[:cut]


patients = np.repeat(np.arange(10), 4)  # 10 patients, 4 visits each
train, test = patient_split(patients, 0.3, seed=0)
print("on both sides:", sorted(set(patients[train]) & set(patients[test])))


# --- solution ---
import numpy as np


def patient_split(patients, test_share, seed):
    names = np.random.default_rng(seed).permutation(np.unique(patients))
    chosen = names[: round(test_share * len(names))]
    tested = np.isin(patients, chosen)
    return np.flatnonzero(~tested), np.flatnonzero(tested)


patients = np.repeat(np.arange(10), 4)  # 10 patients, 4 visits each
train, test = patient_split(patients, 0.3, seed=0)
print("on both sides:", sorted(set(patients[train]) & set(patients[test])))


# --- tests ---
UNEVEN = np.repeat(np.arange(100, 120), np.arange(1, 21))


def test_no_patient_on_both_sides():
    "No patient is on both sides"
    train, test = patient_split(UNEVEN, 0.25, 1)
    both = set(UNEVEN[train]) & set(UNEVEN[test])
    assert not both, f"{len(both)} patients are on both sides. Choose patients first."


def test_every_row_once():
    "Every row is used exactly once"
    train, test = patient_split(UNEVEN, 0.25, 1)
    rows = sorted(np.concatenate([train, test]).tolist())
    assert rows == list(range(len(UNEVEN))), "Give each row once, not patients."


def test_share_counts_patients():
    "The share counts patients"
    test = patient_split(UNEVEN, 0.25, 1)[1]
    n = len(set(UNEVEN[test]))
    assert n == 5, f"A quarter of 20 patients is 5, but {n} are tested."


def test_the_seed_decides():
    "The seed decides who is tested"

    def who(seed):
        return sorted(set(UNEVEN[patient_split(UNEVEN, 0.25, seed)[1]]))

    assert who(1) == who(1), "The same seed should give the same split."
    assert len({tuple(who(s)) for s in range(5)}) > 2, "The seed should matter."
