"""A gradient checker, in TensorFlow: our answer."""

import tensorflow as tf

EPS = 1e-5  # the nudge that `check_grad` uses
FLOOR = 1e-6  # slopes smaller than this count as this large in a relative error


def numerical_grad(f, x, eps):
    count = int(tf.size(x))
    slopes = []
    for i in range(count):
        nudge = tf.reshape(eps * tf.one_hot(i, count, dtype=x.dtype), x.shape)
        slopes.append((f(x + nudge) - f(x - nudge)) / (2 * eps))
    return tf.reshape(tf.stack(slopes), x.shape)


def framework_grad(f, x):
    with tf.GradientTape() as tape:
        tape.watch(x)  # x is a constant, and a tape watches only variables by itself
        result = f(x)
    return tape.gradient(result, x)


def check_grad(f, grad_f, x):
    claimed, measured = grad_f(x), numerical_grad(f, x, EPS)
    if claimed.shape != measured.shape:
        raise ValueError(f"grad_f gives shape {claimed.shape}, but x has {x.shape}")
    size = tf.maximum(tf.maximum(tf.abs(claimed), tf.abs(measured)), FLOOR)
    return float(tf.reduce_max(tf.abs(claimed - measured) / size))
