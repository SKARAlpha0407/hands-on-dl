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
        self.rate, self.beta1, self.beta2 = rate, beta1, beta2
        self.eps, self.weight_decay = eps, weight_decay
        self.t, self.m, self.v = 0, {}, {}

    def step(self, params, grads):
        self.t += 1
        for name, p in params.items():
            g = grads[name]
            m = self.beta1 * self.m.get(name, 0.0) + (1 - self.beta1) * g
            v = self.beta2 * self.v.get(name, 0.0) + (1 - self.beta2) * g**2
            self.m[name], self.v[name] = m, v
            m_fixed = m / (1 - self.beta1**self.t)
            v_fixed = v / (1 - self.beta2**self.t)
            step = self.rate * m_fixed / (tf.sqrt(v_fixed) + self.eps)
            keep = 1.0 if name.endswith("bias") else 1 - self.rate * self.weight_decay
            p.assign(p * keep - step)


def warmup_cosine(step, total, warmup, peak):
    """The learning rate at this step, a float. Steps count from 0.

    step < warmup:  peak * (step + 1) / (warmup + 1)
    later:          half a cosine wave, peak at step == warmup, 0 at step == total
    """
    if step < warmup:
        return peak * (step + 1) / (warmup + 1)
    share = (step - warmup) / (total - warmup)
    return float(peak * 0.5 * (1 + np.cos(np.pi * share)))


def range_test(make_model, batches, rates):
    """A learning-rate range test with plain gradient descent.

    make_model() returns a fresh model that turns X into raw scores. Call it once.
    batches is a list of (X, y), y holding class numbers. For the i-th rate take
    batches[i % len(batches)], so start again when they run out. Work out the mean
    cross-entropy, record it, and move every parameter by -rate * gradient.

    Returns (losses, suggested): a list with one float for each rate, and a tenth
    of the rate at which the lowest finite loss was recorded.
    """
    model = make_model()
    losses = []
    for i, rate in enumerate(rates):
        X, y = batches[i % len(batches)]
        with tf.GradientTape() as tape:
            each = tf.nn.sparse_softmax_cross_entropy_with_logits(
                labels=y, logits=model(X)
            )
            loss = tf.reduce_mean(each)
        grads = tape.gradient(loss, model.trainable_variables)
        losses.append(float(loss))
        for p, g in zip(model.trainable_variables, grads):
            p.assign_sub(float(rate) * g)
    lowest = int(np.nanargmin(losses))
    return losses, float(rates[lowest]) / 10
