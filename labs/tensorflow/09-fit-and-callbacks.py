# %% [markdown]
# # Open the box called fit
# You train the digit network with `compile` and `fit`, read the history that comes
# back, and let two callbacks save the best weights and stop the run.

# %%
# region data
import tempfile
from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
from keras import layers
from sklearn.datasets import load_digits

SEED = 9
digits = load_digits()
rng = np.random.default_rng(SEED)
order = rng.permutation(len(digits.target))
X = digits.data[order].astype("float32") / 16  # ink: 0 is white, 1 is black
y = digits.target[order].astype("int64")
X_train, y_train, X_valid, y_valid = X[:1257], y[:1257], X[1257:], y[1257:]


def first_weights(width):
    """First weights made in NumPy, so that both frameworks start in the same place."""
    W1 = rng.normal(0, 0.1, (64, width)).astype("float32")
    W2 = rng.normal(0, 0.1, (width, 10)).astype("float32")
    return [W1, np.zeros(width, "float32"), W2, np.zeros(10, "float32")]


start, wide_start = first_weights(32), first_weights(128)
print(f"{len(X_train)} pictures to train on, {len(X_valid)} for validation")
# endregion


# %%
def make_net(weights):
    """A 64-width-10 network that holds a copy of the given first weights."""
    width = len(weights[1])
    net = keras.Sequential(
        [keras.Input((64,)), layers.Dense(width, "relu"), layers.Dense(10)]
    )
    net.set_weights(weights)
    return net


# %%
# region averaging_bug
loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
model = make_net(start)
model.compile(optimizer=keras.optimizers.SGD(0.1), loss=loss_fn)
model.fit(X_train, y_train, epochs=5, batch_size=32, shuffle=False, verbose=0)

batch_means, sizes = [], []  # the weights stand still from here on
for first in range(0, 1257, 32):
    batch = slice(first, first + 32)
    scores = model(X_train[batch])
    batch_means.append(float(loss_fn(y_train[batch], scores)))
    sizes.append(len(y_train[batch]))
reference = float(loss_fn(y_train, model(X_train)))

naive = sum(batch_means) / len(batch_means)  # every batch counts the same
fair = sum(m * n for m, n in zip(batch_means, sizes, strict=True)) / sum(sizes)
print(f"{len(sizes)} batches, the last one of {sizes[-1]} rows")
print(f"loss of the last batch:         {batch_means[-1]:.4f}")
print(f"average of the batch averages:  {naive:.4f}")
print(f"average over the rows:          {fair:.4f}")
print(f"all 1257 rows in one go:        {reference:.4f}")
# endregion

# %%
# region build
sequential = keras.Sequential(
    [keras.Input((64,)), layers.Dense(32, "relu"), layers.Dense(10)]
)

inputs = keras.Input((64,))
hidden = layers.Dense(32, "relu")(inputs)  # call each layer on an earlier output
functional = keras.Model(inputs, layers.Dense(10)(hidden))


class Net(keras.Model):
    """The subclass style: you write the forward pass yourself."""

    def __init__(self):
        super().__init__()
        self.hidden = layers.Dense(32, "relu")
        self.out = layers.Dense(10)

    def call(self, X):
        return self.out(self.hidden(X))  # raw scores


subclass = Net()
subclass(X_valid[:1])  # the first call creates the weights
functional.set_weights(sequential.get_weights())
subclass.set_weights(sequential.get_weights())

reference_scores = sequential(X_valid).numpy()
gap_styles = max(
    np.abs(reference_scores - net(X_valid).numpy()).max()
    for net in (functional, subclass)
)
print(f"largest difference between the three styles: {gap_styles:.6f}")
# endregion

# %%
# region summary
sequential.summary()
reported = sequential.count_params()

by_hand = (64 * 32 + 32) + (32 * 10 + 10)  # weights and biases of two layers
print(f"by hand: (64 * 32 + 32) + (32 * 10 + 10) = {by_hand}")
# endregion

# %%
# region compile
model = make_net(start)
model.compile(  # states what to optimise, and runs nothing
    optimizer=keras.optimizers.SGD(learning_rate=0.1),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

# Class numbers and one-hot rows need two different losses.
scores = model(X_valid)
one_hot = keras.utils.to_categorical(y_valid, 10)
sparse = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
dense = keras.losses.CategoricalCrossentropy(from_logits=True)
loss_numbers = float(sparse(y_valid, scores))
loss_one_hot = float(dense(one_hot, scores))
print(f"labels as class numbers, {tuple(y_valid.shape)}: loss {loss_numbers:.4f}")
print(f"labels as one-hot rows, {tuple(one_hot.shape)}: loss {loss_one_hot:.4f}")
# endregion

# %%
# region fit
history = model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32,
    shuffle=False,  # the rows are already in random order
    validation_data=(X_valid, y_valid),
    verbose=0,
).history
final_train = model.evaluate(X_train, y_train, verbose=0)[0]

print("epoch    loss  val_loss  val_accuracy")
for e in (0, 1, 4, 9, 19):
    print(
        f"{e + 1:5} {history['loss'][e]:7.4f} {history['val_loss'][e]:9.4f} "
        f"{history['val_accuracy'][e]:13.3f}"
    )
print(f"training loss, measured again after epoch 20: {final_train:.4f}")
# endregion


# %%
def draw_record(record, best_epoch):
    fig, ax = plt.subplots(figsize=(4.3, 3.6))
    epochs_run = len(record["val_loss"])
    xs = np.arange(1, epochs_run + 1)
    ax.plot(xs, record["val_loss"], color="#0b5f8f")
    ax.plot(xs, record["loss"], color="#bd3216")
    for key, name in (("val_loss", "validation"), ("loss", "training")):
        ax.text(epochs_run, record[key][-1] + 0.12, name, ha="right", size=14)
    ax.axvline(best_epoch, color="#23702f", linestyle="--")
    ax.text(best_epoch - 1, 1.3, f"best: {best_epoch}", ha="right", size=14)
    ax.set_ylim(0, 1.6)
    ax.set_xlabel("epoch", size=14)
    ax.set_ylabel("loss", size=14)
    ax.set_title("Training loss keeps falling,\nvalidation loss levels off", size=14)
    ax.tick_params(labelsize=14)
    fig.set_label(f"Validation loss is lowest at epoch {best_epoch}, then stays flat")
    fig.tight_layout()
    plt.show()


# %%
# region callbacks
model = make_net(wide_start)  # 128 hidden units
model.compile(
    optimizer=keras.optimizers.SGD(learning_rate=0.5),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)
best_file = Path(tempfile.mkdtemp()) / "best.keras"
record = model.fit(
    X_train[:200],  # few pictures, so that the network can learn them by heart
    y_train[:200],
    epochs=150,
    batch_size=32,
    shuffle=False,
    validation_data=(X_valid, y_valid),
    callbacks=[
        keras.callbacks.ModelCheckpoint(best_file, save_best_only=True),
        keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
    ],
    verbose=0,
).history
restored = model.evaluate(X_valid, y_valid, verbose=0)[0]

epochs_run = len(record["val_loss"])
best_epoch = int(np.argmin(record["val_loss"])) + 1
print(f"stopped after epoch {epochs_run} of 150")
print(f"best epoch: {best_epoch}, validation loss {min(record['val_loss']):.4f}")
print(f"at the last epoch run: {record['val_loss'][-1]:.4f}")
print(f"after restoring the best weights: {restored:.4f}")
print(f"training loss at the end: {record['loss'][-1]:.4f}")
draw_record(record, best_epoch)
# endregion

# %%
# region defaults
weight_layer = layers.Dense(32)
weight_layer.build((None, 64))
W, b = weight_layer.get_weights()
print("SGD learning rate:", round(float(keras.optimizers.SGD().learning_rate), 6))
print("Adam eps:", keras.optimizers.Adam().epsilon)
print(f"largest first weight of Dense(32) on 64 inputs: {np.abs(W).max():.3f}")
print(f"largest first bias: {np.abs(b).max():.3f}")
print("fit: batch size 32, shuffle True, unless you say otherwise")
print("the loss takes probabilities unless you set from_logits=True")
# endregion

# %%
# region checks
assert abs(fair - reference) < 1e-5, "weighted by rows, the loss should be exact"
assert abs(naive - reference) > 1e-4, "the average of averages should be off"
assert gap_styles < 1e-5, "the same weights should give the same scores"
assert reported == by_hand == 2410, "the summary should match the count by hand"
assert abs(loss_numbers - loss_one_hot) < 1e-5, "both label forms mean the same"
assert history["val_accuracy"][-1] > 0.9, "far above the 0.1 of guessing"
assert abs(history["loss"][-1] - final_train) > 1e-3, "a running average differs"
assert epochs_run < 150, "early stopping should end the run before the last epoch"
assert epochs_run == best_epoch + 10, "it should stop 10 epochs after the best one"
assert abs(restored - min(record["val_loss"])) < 1e-5, "the best weights are back"
assert record["loss"][-1] < record["val_loss"][-1] / 5, "200 pictures learnt by heart"
assert best_file.exists(), "the checkpoint should be on disk"
print("All checks passed.")
# endregion
