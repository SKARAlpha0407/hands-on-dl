"""
title: Which words lie close?
prompt: Finish `cosine` and `nearest`. Cosine similarity is the dot product of two
    vectors, divided by both lengths. `nearest` returns the `k` other words that are
    most similar to `word`, the closest first. The vectors here are made up, not
    learned.
hint: `np.linalg.norm(v)` is the length. Sort the other words with `sorted(...,
    key=..., reverse=True)` and leave out the word itself.
"""

# --- starter ---
import numpy as np

TABLE = {
    "good": np.array([2.0, 0.2]),
    "great": np.array([6.0, 1.0]),
    "fine": np.array([1.0, 0.5]),
    "bad": np.array([-2.0, 0.1]),
    "awful": np.array([-5.0, 0.4]),
    "soup": np.array([0.1, 2.0]),
}


def cosine(u, v):
    return float(u @ v)  # your code here: the lengths are missing


def nearest(word, table, k=2):
    return []  # your code here


print("good, great:", round(cosine(TABLE["good"], TABLE["great"]), 3))
print("nearest to good:", nearest("good", TABLE))


# --- solution ---
import numpy as np

TABLE = {
    "good": np.array([2.0, 0.2]),
    "great": np.array([6.0, 1.0]),
    "fine": np.array([1.0, 0.5]),
    "bad": np.array([-2.0, 0.1]),
    "awful": np.array([-5.0, 0.4]),
    "soup": np.array([0.1, 2.0]),
}


def cosine(u, v):
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


def nearest(word, table, k=2):
    others = [other for other in table if other != word]
    others.sort(key=lambda other: cosine(table[word], table[other]), reverse=True)
    return others[:k]


print("good, great:", round(cosine(TABLE["good"], TABLE["great"]), 3))
print("nearest to good:", nearest("good", TABLE))


# --- tests ---
def test_length_does_not_count():
    "A vector and ten times that vector have similarity 1"
    u = np.array([1.0, 2.0])
    assert np.isclose(cosine(u, 10 * u), 1), (
        f"Divide the dot product by both lengths. Got {cosine(u, 10 * u):.3f}, not 1."
    )
    assert np.isclose(cosine(u, -u), -1), "Opposite directions give -1."


def test_nearest():
    "The closest words come first, and the word itself is left out"
    table = {
        "a": np.array([1.0, 0.0]),
        "far": np.array([0.0, 9.0]),
        "near": np.array([1.0, 0.1]),
        "big": np.array([50.0, 40.0]),
    }
    got = nearest("a", table, k=2)
    assert "a" not in got, "Leave out the word that you ask about."
    assert got == ["near", "big"], (
        f"Rank by cosine similarity, the highest first. Expected near, big. Got {got}."
    )
