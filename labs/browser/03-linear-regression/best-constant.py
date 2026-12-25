"""
title: One number for everybody
prompt: You may say only one number, the same for every guest. Finish `best_constant`,
    which tries all the candidates and returns the one with the lowest squared error.
    Compare it with the two numbers printed below it.
hint: Work out the loss for each candidate and collect the losses in a list. `np.argmin`
    of that list is the position of the lowest one. Return the candidate at that place.
"""

# --- starter ---
import numpy as np

# Five guests. The last one stayed for a second pot of tea.
minutes = np.array([38.0, 42.0, 45.0, 50.0, 75.0])


def best_constant(target, candidates):
    return candidates[0]  # your code here


candidates = np.arange(30, 80.5, 0.5)  # 30, 30.5, 31, ... 80
print("best single guess:", best_constant(minutes, candidates))
print("mean:", np.mean(minutes))
print("middle value:", np.median(minutes))


# --- solution ---
import numpy as np

# Five guests. The last one stayed for a second pot of tea.
minutes = np.array([38.0, 42.0, 45.0, 50.0, 75.0])


def best_constant(target, candidates):
    losses = [np.mean((guess - target) ** 2) for guess in candidates]
    return candidates[np.argmin(losses)]


candidates = np.arange(30, 80.5, 0.5)  # 30, 30.5, 31, ... 80
print("best single guess:", best_constant(minutes, candidates))
print("mean:", np.mean(minutes))
print("middle value:", np.median(minutes))


# --- tests ---
GUESTS = np.array([38.0, 42.0, 45.0, 50.0, 75.0])


def test_it_finds_the_mean():
    "For the five guests, the best guess is 50"
    found = best_constant(GUESTS, np.arange(30, 80.5, 0.5))
    assert found is not None, "The function returns nothing. Add a `return`."
    assert found != 30, "It still returns the first candidate. Score all of them."
    assert found != 45, "45 is best for absolute error. Square the misses here."
    assert found != 80, "80 has the highest loss. Use `np.argmin`, not `np.argmax`."
    assert np.isclose(found, 50), f"It should be 50, but it is {found}."


def test_it_returns_a_candidate():
    "It returns the guess itself, not its place in the list and not its loss"
    found = best_constant(np.array([10.0, 20.0]), np.array([5.0, 14.0, 40.0]))
    assert found != 1, "1 is the position in the list. Return `candidates[position]`."
    assert np.isclose(found, 14), f"Of 5, 14 and 40 the best is 14, not {found}."


def test_other_guests():
    "It also works when most guests are slow"
    target = np.array([20.0, 80.0, 80.0, 80.0])
    found = best_constant(target, np.arange(0, 101))
    assert np.isclose(found, 65), f"The mean of these four is 65, but you got {found}."
