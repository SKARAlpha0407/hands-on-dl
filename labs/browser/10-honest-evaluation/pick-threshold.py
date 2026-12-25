"""
title: The cheapest threshold
prompt: Finish `best_threshold`. A missed case costs `miss` and a false alarm costs
    `false_alarm`. Return the value in `thresholds` with the lowest total cost on
    these cases. A case is flagged when its probability is above the threshold.
hint: For every threshold, count the missed cases and the false alarms, and add their
    costs. `np.argmin` finds the place of the lowest total.
"""

# --- starter ---
import numpy as np


def best_threshold(y, p, thresholds, miss=10, false_alarm=1):
    return 0.5  # your code here


y = np.array([0, 0, 0, 0, 0, 0, 1, 0, 1, 1])
p = np.array([0.02, 0.04, 0.06, 0.08, 0.12, 0.18, 0.22, 0.35, 0.65, 0.85])
print(best_threshold(y, p, np.arange(1, 20) / 20))


# --- solution ---
import numpy as np


def best_threshold(y, p, thresholds, miss=10, false_alarm=1):
    costs = []
    for t in thresholds:
        flagged = p > t
        missed = np.sum(~flagged & (y == 1))
        alarms = np.sum(flagged & (y == 0))
        costs.append(miss * missed + false_alarm * alarms)
    return thresholds[int(np.argmin(costs))]


y = np.array([0, 0, 0, 0, 0, 0, 1, 0, 1, 1])
p = np.array([0.02, 0.04, 0.06, 0.08, 0.12, 0.18, 0.22, 0.35, 0.65, 0.85])
print(best_threshold(y, p, np.arange(1, 20) / 20))


# --- tests ---
Y = np.array([0, 0, 0, 0, 0, 0, 1, 0, 1, 1])
P = np.array([0.02, 0.04, 0.06, 0.08, 0.12, 0.18, 0.22, 0.35, 0.65, 0.85])
TS = np.arange(1, 20) / 20


def test_misses_are_dear():
    "With costly misses the threshold is low"
    got = best_threshold(Y, P, TS)
    assert np.isclose(got, 0.2), f"The lowest cost is at 0.2, not at {got}."


def test_false_alarms_are_dear():
    "With costly false alarms the threshold rises"
    got = best_threshold(Y, P, TS, miss=1, false_alarm=10)
    assert np.isclose(got, 0.35), f"With dear false alarms expect 0.35, not {got}."


def test_the_list_is_used():
    "The answer comes from the list you are given"
    got = best_threshold(Y, P, np.array([0.5, 0.15, 0.9]))
    assert np.isclose(got, 0.15), "Return a value from `thresholds`, not its position."
