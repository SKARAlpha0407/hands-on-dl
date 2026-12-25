"""A trainer you can trust, in TensorFlow. Our answer."""

import keras
import tensorflow as tf

# The sum over the rows of a batch, not their average.
loss_sum = keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction="sum")


class DigitNet(keras.Model):
    def __init__(self):
        super().__init__()
        self.hidden = keras.layers.Dense(32, activation="relu")
        self.out = keras.layers.Dense(10)

    def call(self, X):
        return self.out(self.hidden(X))


def train_epoch(model, batches, optimiser, accumulate=1):
    total, seen = 0.0, 0
    pile, waiting, rows = None, 0, 0  # summed gradients, and what is in them

    def update():
        average = [grad / rows for grad in pile]
        optimiser.apply_gradients(zip(average, model.trainable_variables))

    for X_batch, y_batch in batches:
        with tf.GradientTape() as tape:
            loss = loss_sum(y_batch, model(X_batch, training=True))
        grads = tape.gradient(loss, model.trainable_variables)
        pile = [old + new for old, new in zip(pile, grads)] if waiting else grads
        total += float(loss)
        seen += len(y_batch)
        waiting, rows = waiting + 1, rows + len(y_batch)
        if waiting == accumulate:
            update()
            waiting, rows = 0, 0
    if waiting:  # the last group may be short
        update()
    return total / seen


def evaluate(model, batches):
    total, right, seen = 0.0, 0, 0
    for X_batch, y_batch in batches:
        scores = model(X_batch, training=False)
        total += float(loss_sum(y_batch, scores))
        choices = tf.argmax(scores, axis=1, output_type=y_batch.dtype)
        right += int(tf.math.count_nonzero(choices == y_batch))
        seen += len(y_batch)
    return total / seen, right / seen
