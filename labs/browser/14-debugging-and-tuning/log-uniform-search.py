"""
title: Draw rates on a log scale
prompt: Finish `sample_rates` so that every power of ten between `low` and `high` is
    equally likely. As it stands, it almost never tries a small rate.
hint: Draw the exponent evenly between `np.log10(low)` and `np.log10(high)`, then
    raise 10 to it.
"""

# --- starter ---
import numpy as np


def sample_rates(n, low, high, seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(low, high, n)  # your code here: even on a log scale


rates = sample_rates(1000, 0.001, 1.0, seed=14)
for bottom in (0.001, 0.01, 0.1):
    share = np.mean((rates >= bottom) & (rates < 10 * bottom))
    print(f"from {bottom} to {10 * bottom:g}: {share:.0%} of the draws")

# --- solution ---
import numpy as np


def sample_rates(n, low, high, seed):
    rng = np.random.default_rng(seed)
    return 10 ** rng.uniform(np.log10(low), np.log10(high), n)


rates = sample_rates(1000, 0.001, 1.0, seed=14)
for bottom in (0.001, 0.01, 0.1):
    share = np.mean((rates >= bottom) & (rates < 10 * bottom))
    print(f"from {bottom} to {10 * bottom:g}: {share:.0%} of the draws")


# --- tests ---
def test_stays_in_range():
    "Every rate is between low and high"
    rates = sample_rates(500, 0.01, 0.5, 0)
    assert len(rates) == 500, "Return n rates."
    assert rates.min() >= 0.01 and rates.max() <= 0.5, "A rate left the range."


def test_every_decade_gets_its_share():
    "Each power of ten gets about a third"
    rates = sample_rates(3000, 0.001, 1.0, 1)
    for bottom in (0.001, 0.01, 0.1):
        share = np.mean((rates >= bottom) & (rates < 10 * bottom))
        assert 0.29 < share < 0.38, (
            f"From {bottom} up you have {share:.0%}, not about 33%. Draw the exponent "
            "evenly, then take 10 to that power."
        )


def test_the_seed_decides():
    "The seed decides the draws"
    a, b, c = (sample_rates(5, 0.001, 1.0, s) for s in (7, 7, 8))
    assert np.array_equal(a, b) and not np.array_equal(a, c), "Use the seed."
