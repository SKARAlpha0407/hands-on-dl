"""
title: Has the input moved?
prompt: Finish `drifted`. The score is the distance between the average of the week
    and the
    average in training, divided by the standard error (`spread` ÷ square root of the
    number of rows). Return the score, and whether it is above `limit`.
hint: `standard_error = spread / np.sqrt(len(week))`. A move downwards counts too.
"""

# --- starter ---
import numpy as np


def drifted(week, mean, spread, limit=5.0):
    """Returns (score, alarm)."""
    return 0.0, False  # your code here


rng = np.random.default_rng(21)
train = rng.normal(130, 17, 4000)  # blood pressure
normal = rng.normal(130, 17, 200)
new_cuff = rng.normal(130, 17, 200) + 22
for week in (normal, new_cuff):
    print(drifted(week, train.mean(), train.std()))

# --- solution ---
import numpy as np


def drifted(week, mean, spread, limit=5.0):
    """Returns (score, alarm)."""
    standard_error = spread / np.sqrt(len(week))
    score = float(abs(week.mean() - mean) / standard_error)
    return score, score > limit


rng = np.random.default_rng(21)
train = rng.normal(130, 17, 4000)  # blood pressure
normal = rng.normal(130, 17, 200)
new_cuff = rng.normal(130, 17, 200) + 22
for week in (normal, new_cuff):
    print(drifted(week, train.mean(), train.std()))


# --- tests ---
def test_a_sum_by_hand():
    "100 rows, spread 10: the standard error is 1, so a move of 7 scores 7"
    score, alarm = drifted(np.full(100, 57.0), 50.0, 10.0)
    assert np.isclose(score, 7), (
        f"The score should be 7, not {score}. Divide the move by spread / sqrt(rows)."
    )
    assert alarm, "7 is above the limit of 5."


def test_a_fall_counts():
    "A move downwards sets off the alarm too"
    score, alarm = drifted(np.full(100, 43.0), 50.0, 10.0)
    assert np.isclose(score, 7) and alarm, f"A fall of 7 should score 7, not {score}."


def test_a_quiet_week():
    "A small move stays quiet"
    alarm = drifted(np.full(100, 52.0), 50.0, 10.0)[1]
    assert not alarm, "A score of 2 is below the limit of 5."


def test_the_limit_is_used():
    "The limit can be changed"
    assert drifted(np.full(100, 52.0), 50.0, 10.0, limit=1.0)[1], (
        "With a limit of 1, a score of 2 is an alarm."
    )
