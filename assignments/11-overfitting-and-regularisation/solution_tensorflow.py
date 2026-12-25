"""Rescue a network that memorises, in TensorFlow.

Write the four pieces that have a TODO. Images are float32 NumPy arrays (rows, 64) with
values 0 to 1, each row an 8 x 8 picture. Labels are int64 (rows,). `build_model` is
given: it makes a network with your Dropout layer and returns raw scores.

config is a dict with the keys seed, epochs, batch_size, rate, hidden, dropout, decay
and max_shift.
"""

import keras
import numpy as np
import tensorflow as tf


class Dropout(keras.layers.Layer):
    """In training, set each value to 0 with probability `rate` and divide the
    survivors by 1 - rate. In evaluation, return x unchanged. Draw a new mask on every
    call. Do not use the library's own dropout.
    """

    def __init__(self, rate):
        super().__init__()
        self.rate = rate

    def call(self, x, training=False):
        if not training:  # Keras passes this flag down from model(X, training=...)
            return x
        keep = tf.cast(tf.random.uniform(tf.shape(x)) >= self.rate, x.dtype)
        return x * keep / (1 - self.rate)


def build_model(hidden, rate):
    layers = [keras.Input((64,))]
    for width in hidden:
        layers += [keras.layers.Dense(width, "relu"), Dropout(rate)]
    return keras.Sequential(layers + [keras.layers.Dense(10)])  # raw scores


def l2_penalty(params):
    """The sum of all squared values in a list of weight tables, as one tensor that
    gradients can flow through. No factor in front: the caller adds it.
    """
    return tf.add_n([tf.reduce_sum(tf.square(w)) for w in params])


def shift_images(x, max_shift, seed):
    """Move every picture by its own random whole number of pixels, from -max_shift to
    max_shift, down and to the right. Blank pixels (0) come in: nothing wraps round to
    the other side. The same seed gives the same result, another seed another one.
    Return a new float32 array (rows, 64) and leave x as it was.
    """
    rng = np.random.default_rng(seed)
    padded = np.pad(
        x.reshape(-1, 8, 8), ((0, 0), (max_shift, max_shift), (max_shift, max_shift))
    )
    moves = rng.integers(-max_shift, max_shift + 1, (len(x), 2))
    out = [
        p[max_shift - d : max_shift - d + 8, max_shift - r : max_shift - r + 8]
        for p, (d, r) in zip(padded, moves)
    ]
    return np.stack(out).reshape(len(x), 64).astype("float32")


def train_regularised(train, val, config):
    """Train on train = (X, y) with plain SGD and return (model, history).

    - In every epoch, take the rows in a new random order, in batches of batch_size.
    - If max_shift > 0, train each epoch on shift_images of the original training
      pictures, with a new seed every epoch. Never shift the validation pictures.
    - The loss of a batch is cross-entropy plus decay / 2 * l2_penalty of the weight
      tables (not the biases). Dropout is on for training steps only.
    - After each epoch, measure cross-entropy on val = (X, y), in evaluation mode and
      without penalty. history = {"valid": [one number per epoch], "best_epoch": n},
      with n counted from 1.
    - Return the model with the weights of the best epoch, ready for evaluation.
    """
    (X, y), (X_val, y_val) = train, val
    keras.utils.set_random_seed(config["seed"])
    rng = np.random.default_rng(config["seed"])
    model = build_model(config["hidden"], config["dropout"])
    weights = [w for w in model.trainable_variables if len(w.shape) == 2]
    optimiser = keras.optimizers.SGD(config["rate"])
    loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    @tf.function
    def step(X_batch, y_batch):
        with tf.GradientTape() as tape:
            loss = loss_fn(y_batch, model(X_batch, training=True))
            loss = loss + config["decay"] / 2 * l2_penalty(weights)
        grads = tape.gradient(loss, model.trainable_variables)
        optimiser.apply_gradients(zip(grads, model.trainable_variables))

    history = {"valid": [], "best_epoch": 0}
    for epoch in range(config["epochs"]):
        order = rng.permutation(len(y))
        X_epoch = X
        if config["max_shift"] > 0:
            X_epoch = shift_images(X, config["max_shift"], int(rng.integers(1 << 30)))
        for start in range(0, len(y), config["batch_size"]):
            rows = order[start : start + config["batch_size"]]
            step(tf.constant(X_epoch[rows]), tf.constant(y[rows]))
        value = float(loss_fn(y_val, model(X_val, training=False)))
        history["valid"].append(value)
        if value == min(history["valid"]):
            best = model.get_weights()
            history["best_epoch"] = epoch + 1
    model.set_weights(best)
    return model, history
