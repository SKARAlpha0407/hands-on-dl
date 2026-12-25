"""Build a fit with callbacks (TensorFlow).

build_model(sizes): dense layers of those sizes, ReLU between them, raw scores out.

BestWeights: keeps a copy of the weights of the epoch with the lowest
logs["val_loss"] so far (only a strictly lower value counts). Attributes best and
best_epoch (from 0). on_train_end puts those weights back, also when the run was
never stopped. on_train_begin forgets everything from an earlier run.

EarlyStopper(patience, min_delta): an epoch improves when val_loss is below
best - min_delta. After `patience` epochs in a row without improvement it sets
self.model.stop_training = True and stopped_epoch to that epoch (from 0, else None).
on_train_begin forgets everything from an earlier run.

fit_model(...): plain SGD, rows in the order given (no shuffling), the last batch
may be short. Returns {"loss", "val_loss", "val_accuracy"}, one value per epoch run.
"loss" is the mean over rows of the batch losses seen while training. The two
validation values are measured after the epoch. Callbacks are called in order.
"""

import keras
import numpy as np
from keras import layers


def build_model(sizes):
    stack = [keras.Input((sizes[0],))]
    stack += [layers.Dense(width, "relu") for width in sizes[1:-1]]
    return keras.Sequential([*stack, layers.Dense(sizes[-1])])


class BestWeights(keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.best, self.best_epoch, self.weights = float("inf"), None, None

    def on_epoch_end(self, epoch, logs=None):
        if logs["val_loss"] < self.best:
            self.best, self.best_epoch = logs["val_loss"], epoch
            self.weights = self.model.get_weights()

    def on_train_end(self, logs=None):
        if self.weights is not None:
            self.model.set_weights(self.weights)


class EarlyStopper(keras.callbacks.Callback):
    def __init__(self, patience, min_delta=0.0):
        super().__init__()
        self.patience, self.min_delta = patience, min_delta

    def on_train_begin(self, logs=None):
        self.best, self.waited, self.stopped_epoch = float("inf"), 0, None

    def on_epoch_end(self, epoch, logs=None):
        if logs["val_loss"] < self.best - self.min_delta:
            self.best, self.waited = logs["val_loss"], 0
            return
        self.waited += 1
        if self.waited >= self.patience:
            self.stopped_epoch = epoch
            self.model.stop_training = True


def fit_model(
    model, X_train, y_train, X_valid, y_valid, rate, epochs, batch_size=32, callbacks=()
):
    model.compile(
        optimizer=keras.optimizers.SGD(learning_rate=rate),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    record = model.fit(
        np.asarray(X_train, "float32"),
        np.asarray(y_train),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        validation_data=(np.asarray(X_valid, "float32"), np.asarray(y_valid)),
        callbacks=list(callbacks),
        verbose=0,
    ).history
    return {key: record[key] for key in ("loss", "val_loss", "val_accuracy")}
