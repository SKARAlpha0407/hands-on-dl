"""
title: One round of byte-pair merging
prompt: A tokeniser can start from single characters and join the most common pair of
    neighbours. Finish `most_common_pair` and `merge`. If two pairs are equally common,
    take the one that appears first in the text.
hint: Count pairs in a dictionary with `zip(tokens, tokens[1:])`. `max` returns the
    first of equal winners. In `merge`, walk with an index and jump 2 after a match.
"""


# --- starter ---
def most_common_pair(tokens):
    return (tokens[0], tokens[1])  # your code here


def merge(tokens, pair):
    return list(tokens)  # your code here


tokens = list("hut the hut")
pair = most_common_pair(tokens)
print(pair)
print(merge(tokens, pair))


# --- solution ---
def most_common_pair(tokens):
    counts = {}
    for pair in zip(tokens, tokens[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return max(counts, key=counts.get)


def merge(tokens, pair):
    out, i = [], 0
    while i < len(tokens):
        if tuple(tokens[i : i + 2]) == pair:
            out.append(tokens[i] + tokens[i + 1])
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return out


tokens = list("hut the hut")
pair = most_common_pair(tokens)
print(pair)
print(merge(tokens, pair))


# --- tests ---
def test_the_most_common_pair():
    "The pair that occurs most often wins"
    pair = most_common_pair(list("abxbxbx"))
    assert pair == ("b", "x"), f"b x comes three times. You returned {pair}."


def test_first_one_wins_a_tie():
    "With a tie, the pair that appears first wins"
    assert most_common_pair(list("abcabc")) == ("a", "b"), "Keep the first of equals."


def test_merge_joins_every_match():
    "Every match becomes one token, and nothing else changes"
    out = merge(list("hut hut"), ("u", "t"))
    assert out == ["h", "ut", " ", "h", "ut"], f"Join each u t into ut. You gave {out}."


def test_matches_do_not_overlap():
    "A token is used only once"
    out = merge(list("aaa"), ("a", "a"))
    assert out == ["aa", "a"], f"After joining, jump over both tokens. You gave {out}."


def test_longer_tokens_can_merge_again():
    "A second round can join a merged token"
    assert merge(["h", "ut", " "], ("h", "ut")) == ["hut", " "], "Compare whole tokens."
