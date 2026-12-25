"""
title: Count the islands reached
prompt: Finish `coverage`. A point is on an island if it is closer than `radius` to
    its centre. Return how many of the islands have at least one such point.
hint: Work out all distances with `np.linalg.norm(points[:, None] - centres[None],
    axis=2)`, a table (points, islands). Compare with `radius`, then ask of each
    column whether `.any()` entry is true, and sum.
"""

# --- starter ---
import numpy as np


def coverage(points, centres, radius=0.25):
    return len(centres)  # your code here


centres = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
points = np.array([[0.1, 0.0], [0.0, 0.1], [5.1, 0.0], [7.5, 0.0]])
print("islands reached:", coverage(points, centres))


# --- solution ---
import numpy as np


def coverage(points, centres, radius=0.25):
    away = np.linalg.norm(points[:, None] - centres[None], axis=2)
    return int((away < radius).any(axis=0).sum())


centres = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
points = np.array([[0.1, 0.0], [0.0, 0.1], [5.1, 0.0], [7.5, 0.0]])
print("islands reached:", coverage(points, centres))


# --- tests ---
C = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])


def test_two_of_three():
    "Two islands are reached, and the point at sea does not count"
    p = np.array([[0.1, 0.0], [0.0, 0.1], [5.1, 0.0], [7.5, 0.0]])
    n = coverage(p, C)
    assert n != 3, "A far point counts for no island. Use `radius`."
    assert n == 2, f"Expected 2, not {n}. Count islands (columns), not points."


def test_many_points_on_one():
    "A collapsed model reaches one island, however many points it makes"
    assert coverage(np.zeros((100, 2)), C) == 1, (
        "100 points on one island still reach only 1 island."
    )


def test_radius():
    "The radius is used"
    p = np.array([[5.0, 1.0]])
    assert coverage(p, C, radius=2.0) == 1 and coverage(p, C, radius=0.5) == 0, (
        "Compare the distance with `radius`."
    )
