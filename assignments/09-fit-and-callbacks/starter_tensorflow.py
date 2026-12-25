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


def build_model(sizes):
    raise NotImplementedError("Return a Sequential model with these layer sizes")


class BestWeights(keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        raise NotImplementedError("Forget the earlier run")

    def on_epoch_end(self, epoch, logs=None):
        raise NotImplementedError(
            "Keep a copy of the weights if val_loss is the lowest so far"
        )

    def on_train_end(self, logs=None):
        raise NotImplementedError("Put the best weights back")


class EarlyStopper(keras.callbacks.Callback):
    def __init__(self, patience, min_delta=0.0):
        super().__init__()
        self.patience, self.min_delta = patience, min_delta

    def on_train_begin(self, logs=None):
        raise NotImplementedError("Start the count afresh")

    def on_epoch_end(self, epoch, logs=None):
        raise NotImplementedError(
            "Count epochs without improvement and ask the model to stop"
        )


def fit_model(
    model, X_train, y_train, X_valid, y_valid, rate, epochs, batch_size=32, callbacks=()
):
    raise NotImplementedError("compile the model, call fit, return the history")
