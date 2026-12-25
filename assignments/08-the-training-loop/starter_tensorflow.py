"""A trainer you can trust, in TensorFlow.

Write the model, one pass of training and an honest evaluation. `batches` is always
something to loop over once, such as a tf.data pipeline or a list. Each item is a pair
(X_batch, y_batch) of float32 pictures (rows, 64) and int64 labels (rows,). Batches can
have different sizes. The loss is cross-entropy on raw scores.
"""

import keras
import tensorflow as tf  # noqa: F401  (you will need it)


class DigitNet(keras.Model):
    """64 inputs, 32 hidden units with ReLU, and 10 raw scores: 2,410 parameters."""

    def __init__(self):
        super().__init__()
        raise NotImplementedError(
            "Create two Dense layers, one of 32 units with ReLU and one of 10 without "
            "an activation, and keep them in self."
        )

    def call(self, X):
        raise NotImplementedError(
            "Send X through the hidden layer and the last layer. No softmax."
        )


def train_epoch(model, batches, optimiser, accumulate=1):
    """Train on every batch once. Returns the average loss of a row, as a float.

    The optimiser takes one step for every `accumulate` batches. That step uses the
    average gradient over all rows of those batches, so four batches of 16 move the
    weights like one batch of 64. When the batches run out in the middle of a group, the
    rows of the short group still get their step.

    The returned loss counts every row once, with the weights at the time of its batch.
    Call the model with training=True.
    """
    raise NotImplementedError(
        "For each batch: predict and measure under a new tape, ask it for the "
        "gradients, and add them to a pile. After `accumulate` batches, step and empty "
        "the pile. Get accumulate=1 right first."
    )


def evaluate(model, batches):
    """Measure without training. Returns (loss, accuracy), both as floats.

    Both are averages over rows, not over batches. Call the model with training=False.
    No weight changes.
    """
    raise NotImplementedError(
        "Predict without a tape, and add up the losses and the right answers of all "
        "rows. Divide by the number of rows at the end."
    )
