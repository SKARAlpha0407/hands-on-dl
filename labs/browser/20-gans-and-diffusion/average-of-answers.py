"""
title: Four right answers
prompt: Each row of `answers` is a right answer. Finish `best_guess` so that it
    returns the single point with the lowest `loss_of`. Then look where that point
    lies.
hint: You saw in lesson 3 which single number has the lowest squared error. Do the
    same for each column.
"""

# --- starter ---
import numpy as np


def loss_of(guess, answers):
    """Squared distance from the guess to each right answer, averaged."""
    return np.mean(np.sum((guess - answers) ** 2, axis=1))


def best_guess(answers):
    return answers[0]  # your code here: one of the answers is not the best guess


answers = np.array([[2.0, 0.0], [-2.0, 0.0], [0.0, 2.0], [0.0, -2.0]])
guess = best_guess(answers)
print("guess:", guess, " loss:", round(float(loss_of(guess, answers)), 2))


# --- solution ---
import numpy as np


def loss_of(guess, answers):
    """Squared distance from the guess to each right answer, averaged."""
    return np.mean(np.sum((guess - answers) ** 2, axis=1))


def best_guess(answers):
    return answers.mean(axis=0)


answers = np.array([[2.0, 0.0], [-2.0, 0.0], [0.0, 2.0], [0.0, -2.0]])
guess = best_guess(answers)
print("guess:", guess, " loss:", round(float(loss_of(guess, answers)), 2))


# --- tests ---
def test_the_four_answers():
    "The best guess for the four answers is the centre"
    a = np.array([[2.0, 0.0], [-2.0, 0.0], [0.0, 2.0], [0.0, -2.0]])
    g = np.asarray(best_guess(a))
    assert g.shape == (2,), (
        "Return one point with two numbers: average each column, with axis=0."
    )
    assert np.allclose(g, 0), (
        "Picking one answer costs 8. Average the rows instead, which costs 4."
    )


def test_other_answers():
    "It works for answers that are not centred"
    a = np.array([[1.0, 5.0], [3.0, 5.0], [8.0, 2.0]])
    assert np.allclose(best_guess(a), [4.0, 4.0]), (
        "Return the mean of each column of `answers`."
    )
