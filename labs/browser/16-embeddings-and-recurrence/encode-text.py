"""
title: Turn sentences into a table of numbers
prompt: Finish `build_vocab` and `encode_batch`. The vocabulary starts with `<pad>` as
    0 and `<unk>` as 1, then the words of the training sentences in alphabetical
    order. A batch is a table with one row per sentence, filled up with 0, and the
    true length of each row.
hint: Collect the words in a `set`, sort it, and put the two special tokens in front.
    `number.get(word, 1)` gives 1 for a word that is not in the dictionary.
"""

# --- starter ---
import numpy as np


def build_vocab(sentences):
    """A dictionary from token to number."""
    return {"<pad>": 0, "<unk>": 1}  # your code here: add the words


def encode_batch(sentences, number):
    """A table of shape (sentences, longest) and the length of each sentence."""
    table = np.zeros((len(sentences), 1), dtype=int)  # your code here
    lengths = np.zeros(len(sentences), dtype=int)
    return table, lengths


number = build_vocab(["not bad it was good", "it was great"])
print(number)
print(encode_batch(["it was good", "not superb"], number))


# --- solution ---
import numpy as np


def build_vocab(sentences):
    """A dictionary from token to number."""
    words = sorted({word for s in sentences for word in s.split()})
    return {token: i for i, token in enumerate(["<pad>", "<unk>"] + words)}


def encode_batch(sentences, number):
    """A table of shape (sentences, longest) and the length of each sentence."""
    rows = [
        [number.get(word, number["<unk>"]) for word in s.split()] for s in sentences
    ]
    lengths = np.array([len(row) for row in rows])
    table = np.zeros((len(rows), lengths.max()), dtype=int)
    for i, row in enumerate(rows):
        table[i, : len(row)] = row
    return table, lengths


number = build_vocab(["not bad it was good", "it was great"])
print(number)
print(encode_batch(["it was good", "not superb"], number))


# --- tests ---
def test_vocabulary():
    "The vocabulary has the two special tokens first, then the words in order"
    number = build_vocab(["b a", "c a"])
    assert number == {"<pad>": 0, "<unk>": 1, "a": 2, "b": 3, "c": 4}, (
        f"Expected <pad> 0, <unk> 1, a 2, b 3, c 4, with each word once. Got {number}."
    )


def test_table_and_lengths():
    "Short rows are filled with 0 at the end"
    number = {"<pad>": 0, "<unk>": 1, "a": 2, "b": 3}
    table, lengths = encode_batch(["a b a", "b"], number)
    assert np.array_equal(table, [[2, 3, 2], [3, 0, 0]]), (
        f"Pad on the right, as wide as the longest sentence. Got {table}."
    )
    assert list(lengths) == [3, 1], f"The lengths count real words only. Got {lengths}."


def test_unknown_words():
    "A word that was never seen becomes <unk>"
    table, _ = encode_batch(["a zebra"], {"<pad>": 0, "<unk>": 1, "a": 2})
    assert np.array_equal(table, [[2, 1]]), (
        f"'zebra' is not in the vocabulary, so it has to become 1, not 0. Got {table}."
    )
