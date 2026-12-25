"""
title: A model of one character
prompt: Finish `pair_probs` and `average_loss`. Row `a` of the table holds the
    probabilities of the character after `a`. Start every count at 1. The loss is the
    average of -ln(probability) over every pair of neighbours in `ids`.
hint: Add 1 to `counts[a, b]` for each pair, with a loop over `zip(ids[:-1], ids[1:])`.
    Then divide each row by its own sum. For the loss, pick `probs[ids[:-1], ids[1:]]`.
"""

# --- starter ---
import numpy as np


def pair_probs(ids, vocab):
    counts = np.ones((vocab, vocab))
    # your code here: count the pairs, then turn each row into probabilities
    return counts


def average_loss(probs, ids):
    return 0.0  # your code here


def sample(probs, start, n, seed):
    rng = np.random.default_rng(seed)
    out = [start]
    for _ in range(n):
        p = probs[out[-1]] / probs[out[-1]].sum()
        out.append(int(rng.choice(len(p), p=p)))
    return out


text = "the hut. the tarn. the hut. "
chars = sorted(set(text))
ids = np.array([chars.index(c) for c in text])
probs = pair_probs(ids, len(chars))
print("loss:", round(average_loss(probs, ids), 3))
print("".join(chars[i] for i in sample(probs, ids[0], 30, seed=0)))


# --- solution ---
import numpy as np


def pair_probs(ids, vocab):
    counts = np.ones((vocab, vocab))
    for a, b in zip(ids[:-1], ids[1:]):
        counts[a, b] += 1
    return counts / counts.sum(axis=1, keepdims=True)


def average_loss(probs, ids):
    return float(-np.log(probs[ids[:-1], ids[1:]]).mean())


def sample(probs, start, n, seed):
    rng = np.random.default_rng(seed)
    out = [start]
    for _ in range(n):
        p = probs[out[-1]] / probs[out[-1]].sum()
        out.append(int(rng.choice(len(p), p=p)))
    return out


text = "the hut. the tarn. the hut. "
chars = sorted(set(text))
ids = np.array([chars.index(c) for c in text])
probs = pair_probs(ids, len(chars))
print("loss:", round(average_loss(probs, ids), 3))
print("".join(chars[i] for i in sample(probs, ids[0], 30, seed=0)))


# --- tests ---
def test_rows_add_to_one():
    "Every row is a list of probabilities"
    probs = pair_probs(np.array([0, 1, 0, 2]), 3)
    assert np.allclose(probs.sum(axis=1), 1), (
        "Each row should add up to 1. Divide by the sum of the row, not of the table."
    )


def test_the_counts_go_the_right_way():
    "Row a, column b counts b after a"
    probs = pair_probs(np.array([0, 1, 0, 1, 0, 1]), 3)
    assert np.allclose(probs[0], [1 / 6, 4 / 6, 1 / 6]), (
        f"After token 0 comes 1 three times: counts 1, 4, 1. Your row is {probs[0]}."
    )


def test_uniform_table_scores_ln_of_vocab():
    "A table without a clue has a loss of ln(vocab)"
    loss = average_loss(np.full((4, 4), 0.25), np.array([0, 1, 2, 3]))
    assert np.isclose(loss, np.log(4)), f"Expected ln(4) = 1.386, got {loss:.3f}."


def test_the_loss_is_an_average():
    "A small sum by hand: probabilities 0.5 and 0.25"
    probs = np.array([[0.25, 0.5, 0.25], [0.5, 0.25, 0.25], [1 / 3, 1 / 3, 1 / 3]])
    loss = average_loss(probs, np.array([0, 1, 2]))
    assert np.isclose(loss, (np.log(2) + np.log(4)) / 2), (
        "Average -ln(p) over the two pairs: (ln 2 + ln 4) / 2 = 1.040."
    )
