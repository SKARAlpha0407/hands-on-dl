"""Learn new classes from a few labels (TensorFlow with Keras).

Pictures are NumPy arrays of shape (n, 20, 20). Models take (n, 20, 20, 1).
"""

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers


def as_input(X):
    """Given. (n, 20, 20) pictures with a channel axis at the end."""
    return np.asarray(X, "float32")[..., None]


def fit(model, X, y, epochs, rate):
    """Given. Compiles with Adam and fits on batches of 64. `trainable` is respected."""
    loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    model.compile(keras.optimizers.Adam(rate), loss)
    model.fit(as_input(X), y, batch_size=64, epochs=epochs, verbose=0)


def predict(model, X):
    """Given. Raw scores (n, classes) as a NumPy array."""
    return model.predict(as_input(X), verbose=0)


def conv_output_size(n, k, padding=0, stride=1):
    """Width after a layer of size k: floor((n + 2 * padding - k) / stride) + 1."""
    return (n + 2 * padding - k) // stride + 1


def build_cnn(classes):
    """A new keras.Model, at most 30,000 trainable parameters.

    It holds two things: a model with the name "body" (convolutions with batch
    norm, ending in global pooling) and one Dense layer with `classes` raw scores
    as the last layer.
    """
    body = keras.Sequential([keras.Input((20, 20, 1))], name="body")
    for channels in (16, 32, 64):
        body.add(layers.Conv2D(channels, 3, padding="same", use_bias=False))
        body.add(layers.BatchNormalization(momentum=0.9))
        body.add(layers.ReLU())
        body.add(layers.MaxPooling2D(2))
    body.add(layers.GlobalMaxPooling2D())
    inputs = keras.Input((20, 20, 1))
    return keras.Model(inputs, layers.Dense(classes)(body(inputs)))


def replace_head(model, classes):
    """A new model: a copy of the body of `model` and a new head for `classes`.

    The copy keeps the trained weights and averages. `model` itself must not change,
    then or later.
    Call the body with training=False, so that fine-tuning keeps its averages.
    """
    old = model.get_layer("body")
    body = keras.models.clone_model(old)
    body.set_weights(old.get_weights())
    inputs = keras.Input((20, 20, 1))
    features = body(inputs, training=False)
    return keras.Model(inputs, layers.Dense(classes)(features))


def transfer(
    model,
    few_X,
    few_y,
    classes,
    head_epochs=80,
    head_rate=0.01,
    fine_epochs=40,
    fine_rate=0.0003,
):
    """Returns a new model for `classes`, learned from the few labels.

    1. Replace the head.
    2. Freeze the body and train only the head: Adam at head_rate, head_epochs passes.
    3. Unfreeze and train everything: Adam at fine_rate, fine_epochs passes.
    The batch-norm averages of the body must not move in either stage.
    0 epochs means that the stage is skipped. `model` itself must not change.
    """
    new = replace_head(model, classes)
    body = new.get_layer("body")
    if head_epochs:
        body.trainable = False
        fit(new, few_X, few_y, head_epochs, head_rate)
    if fine_epochs:
        body.trainable = True
        fit(new, few_X, few_y, fine_epochs, fine_rate)
    return new
