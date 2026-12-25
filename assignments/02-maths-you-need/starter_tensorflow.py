"""A gradient checker, in TensorFlow.

Write `numerical_grad`, `framework_grad` and `check_grad`. Lesson 7 uses this tool, so
keep the file when you are done.
"""

import tensorflow as tf

EPS = 1e-5  # the nudge that `check_grad` uses
FLOOR = 1e-6  # slopes smaller than this count as this large in a relative error


def numerical_grad(f, x, eps):
    """The gradient of `f` at `x`, measured with nudges.

    `f` takes a tensor and returns a single number. `x` is a float64 tensor of any
    shape, and the result has the shape and the data type of `x`. Nudge one entry at a
    time, once up and once down by `eps`, while all the others stay still. Do not change
    the caller's `x`.
    """
    raise NotImplementedError(
        "For every entry of x, make a nudge that is eps there and 0 elsewhere, and "
        "divide the difference between the two outputs by the distance 2 * eps."
    )


def framework_grad(f, x):
    """The gradient of `f` at `x`, worked out by TensorFlow.

    `x` is a plain tensor and not a tf.Variable. It has to be
    unchanged afterwards, and a second call has to give the same answer.
    """
    raise NotImplementedError(
        "Call f(x) inside a tf.GradientTape that watches x, then ask the tape for "
        "the gradient."
    )


def check_grad(f, grad_f, x):
    """The largest relative error of the gradient `grad_f(x)`, as a Python number.

    Compare `grad_f(x)` with `numerical_grad(f, x, EPS)`. The relative error of one
    entry is the distance between the two slopes, divided by the larger of their two
    sizes, or by FLOOR if both sizes are smaller than that. Return the largest one.

    Raise a ValueError if `grad_f(x)` does not have the shape of `x`.
    """
    raise NotImplementedError(
        "Compare the shapes first. Then work out the relative error of every entry and "
        "return the largest one."
    )
