"""AdamW, a schedule and a range test, written from the formulas (TensorFlow)."""

import numpy as np
import tensorflow as tf


class AdamW:
    """Adam with the decay kept out of the slopes.

    params maps names to variables, and grads maps the same names to slopes.
    step() changes the values of params in place and returns nothing. For each one:
      t is the number of calls of step() so far, this one included
      m = beta1 * m + (1 - beta1) * grad            (m starts at 0)
      v = beta2 * v + (1 - beta2) * grad**2         (v starts at 0)
      m_fixed = m / (1 - beta1**t), v_fixed = v / (1 - beta2**t)
      unless the name ends in "bias": p = p * (1 - rate * weight_decay)
      p = p - rate * m_fixed / (sqrt(v_fixed) + eps)
    Every parameter has its own m and v. self.rate may be changed between steps.
    """

    def __init__(self, rate=0.001, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01):
        raise NotImplementedError("Store the settings and make room for m, v and t")

    def step(self, params, grads):
        raise NotImplementedError("Update every parameter with the rule above")


def warmup_cosine(step, total, warmup, peak):
    """The learning rate at this step, a float. Steps count from 0.

    step < warmup:  peak * (step + 1) / (warmup + 1)
    later:          half a cosine wave, peak at step == warmup, 0 at step == total
    """
    raise NotImplementedError("Return the rate for this step")


def range_test(make_model, batches, rates):
    """A learning-rate range test with plain gradient descent.

    make_model() returns a fresh model that turns X into raw scores. Call it once.
    batches is a list of (X, y), y holding class numbers. For the i-th rate take
    batches[i % len(batches)], so start again when they run out. Work out the mean
    cross-entropy, record it, and move every parameter by -rate * gradient.

    Returns (losses, suggested): a list with one float for each rate, and a tenth
    of the rate at which the lowest finite loss was recorded.
    """
    raise NotImplementedError("One batch for each rate, then suggest a rate")
