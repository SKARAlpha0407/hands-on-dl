# %% [markdown]
# # Memorise the noise, then stop doing it
# A network learns 300 digits of which a fifth carry a wrong label. Then you try four
# remedies on the same split, choose by validation loss and confirm on the test set.

# %%
# region data
import os

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_digits
from tensorflow import keras

digits = load_digits()
rng = np.random.default_rng(11)
order = rng.permutation(len(digits.target))
X = digits.data[order].astype("float32") / 16
y = digits.target[order]
X_train, y_true = X[:300], y[:300]
X_valid, y_valid = X[1257:1527], y[1257:1527]
X_test, y_test = X[1527:], y[1527:]

wrong = rng.choice(300, size=60, replace=False)  # a fifth of the labels
y_train = y_true.copy()
y_train[wrong] = (y_true[wrong] + rng.integers(1, 10, size=60)) % 10

print(f"train {len(X_train)}, validation {len(X_valid)}, test {len(X_test)}")
print(f"wrong labels in the training set: {(y_train != y_true).sum()}")
# endregion


# %%
# region memorise
WIDTHS = [64, 256, 256, 10]
EPOCHS = 150
SEEDS = [11, 1011, 2011]


def shifted(images, moves):
    """Move each 8 x 8 picture by (down, right). Blank pixels come in."""
    padded = np.pad(images.reshape(-1, 8, 8), ((0, 0), (1, 1), (1, 1)))
    cut = [p[1 - d : 9 - d, 1 - r : 9 - r] for p, (d, r) in zip(padded, moves)]
    return np.stack(cut).reshape(len(images), 64)


def build(rng, drop):
    layers = [keras.Input((64,))]
    for width in WIDTHS[1:-1]:
        layers += [keras.layers.Dense(width, "relu"), keras.layers.Dropout(drop)]
    model = keras.Sequential(layers + [keras.layers.Dense(WIDTHS[-1])])  # raw scores
    for w in model.weights:  # the same first weights in every run with this seed
        if len(w.shape) == 2:
            d, width = w.shape
            w.assign(rng.normal(0, np.sqrt(2 / d), (d, width)).astype("float32"))
    return model


loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)


def measure(model, X_part, y_part):
    scores = model(X_part, training=False)  # every unit works, nothing is random
    pred = scores.numpy().argmax(axis=1)
    return float(loss_fn(y_part, scores)), (pred == y_part).mean()


def train(seed, decay=0.0, drop=0.0, shift=0):
    rng = np.random.default_rng(seed)  # first weights, batch order and shifts
    keras.utils.set_random_seed(seed)  # dropout masks
    model = build(rng, drop)
    optimiser = keras.optimizers.SGD(0.1, weight_decay=decay or None)
    optimiser.exclude_from_weight_decay(var_names=["bias"])

    @tf.function  # compiled once, then fast
    def step(X_batch, y_batch):
        with tf.GradientTape() as tape:
            loss = loss_fn(y_batch, model(X_batch, training=True))  # dropout on
        grads = tape.gradient(loss, model.trainable_variables)
        optimiser.apply_gradients(zip(grads, model.trainable_variables))

    run = {"train": [], "valid": []}
    for epoch in range(EPOCHS):
        order = rng.permutation(300)
        X_epoch = X_train
        if shift:  # half of the pictures move, up to `shift` pixels each way
            moves = rng.integers(-shift, shift + 1, (300, 2))
            moves = moves * (rng.random((300, 1)) < 0.5)
            X_epoch = shifted(X_train, moves)
        for rows in np.split(order, 10):  # batches of 30
            step(X_epoch[rows], y_train[rows])
        run["train"].append(measure(model, X_train, y_train)[0])
        run["valid"].append(measure(model, X_valid, y_valid)[0])
        if run["valid"][-1] == min(run["valid"]):  # keep the best weights so far
            best = model.get_weights()
            run["best_epoch"] = epoch + 1
    run["fit"] = measure(model, X_train, y_train)[1]
    run["fit_wrong"] = measure(model, X_train[wrong], y_train[wrong])[1]
    run["test"] = measure(model, X_test, y_test)[1]
    run["model"] = model
    run["best"] = best
    return run


plain = [train(seed) for seed in SEEDS]
print("seed  fits labels  fits wrong ones  test accuracy")
for seed, run in zip(SEEDS, plain):
    print(f"{seed:4d} {run['fit']:12.2f} {run['fit_wrong']:16.2f} {run['test']:14.2f}")
# endregion

# %%
# A quick test run, such as the one in CI, trains with one seed instead of three.
if os.environ.get("HODL_SMOKE") == "1":
    SEEDS = SEEDS[:1]

# %%
# Drawing helpers. The lesson page leaves them out: they teach no new idea.
RED, BLUE, GREEN = "#bd3216", "#0b5f8f", "#23702f"
plt.rcParams.update({"figure.figsize": (4.3, 3.6), "font.size": 14})


def draw_curves(run):
    fig, ax = plt.subplots(layout="constrained")
    epochs = range(1, EPOCHS + 1)
    ax.plot(epochs, run["train"], color=BLUE, linewidth=2)
    ax.plot(epochs, run["valid"], color=RED, linewidth=2)
    best = run["best_epoch"]
    ax.axvline(best, color="#46554d", linestyle="--", linewidth=1)
    top = max(run["valid"][10:])
    ax.set(xlabel="epoch", ylabel="loss", ylim=(0, top * 1.3))
    ax.text(EPOCHS, run["valid"][-1] + 0.08, "validation", color=RED, ha="right")
    ax.text(EPOCHS, run["train"][-1] + 0.08, "training", color=BLUE, ha="right")
    ax.text(best + 3, top * 1.18, f"best: epoch {best}")
    ax.set_title("Training falls on.\nValidation turns back up.")
    fig.set_label(
        "The training loss falls all the way towards 0. The validation loss falls "
        f"at first, is lowest at epoch {best}, and then rises."
    )
    plt.show()


def draw_remedies(runs):
    fig, ax = plt.subplots(layout="constrained", figsize=(4.3, 4.2))
    styles = [(RED, "-"), (BLUE, "-"), (GREEN, "-"), ("#17231e", "--")]
    for (name, group), (color, style) in zip(runs.items(), styles):
        curve = np.mean([r["valid"] for r in group], axis=0)
        ax.plot(range(1, EPOCHS + 1), curve, color=color, linestyle=style, label=name)
    ax.set(xlabel="epoch", ylabel="validation loss", ylim=(0, 2.2))
    ax.legend(loc="upper left", ncols=2, frameon=False, fontsize=14)
    ax.set_title("Each remedy holds\nthe curve down")
    fig.set_label(
        "Validation loss for four ways of training, averaged over three seeds. "
        "The plain network ends far higher than the three with a remedy."
    )
    plt.show()


def draw_changes(image):
    fig, axes = plt.subplots(1, 3, figsize=(4.3, 2.1), layout="constrained")
    moved = shifted(image[None], [(0, 1)])[0]
    mirrored = image.reshape(8, 8)[:, ::-1]
    pictures = [("original", image), ("moved", moved), ("mirrored", mirrored)]
    for ax, (name, pixels) in zip(axes, pictures):
        ax.imshow(pixels.reshape(8, 8), cmap="gray_r", vmin=0, vmax=1)
        ax.set_title(name, fontsize=14)
        ax.axis("off")
    fig.set_label(
        "A digit 3, the same digit moved one pixel to the right, which is still a 3, "
        "and its mirror image, which is no longer a 3."
    )
    plt.show()


# %%
# region learning_curves
run = plain[0]
print("epoch  training loss  validation loss")
for epoch in (1, 5, run["best_epoch"], 50, 100, 150):
    print(f"{epoch:5d} {run['train'][epoch - 1]:14.3f} {run['valid'][epoch - 1]:16.3f}")
acc_end = measure(run["model"], X_valid, y_valid)[1]
last_model = run["model"].get_weights()
run["model"].set_weights(run["best"])
loss_best, acc_best = measure(run["model"], X_valid, y_valid)
run["model"].set_weights(last_model)
print(
    f"validation accuracy: {acc_best:.2f} at the best epoch, {acc_end:.2f} at the end"
)
draw_curves(run)  # defined in the full file
# endregion


# %%
# region weight_decay
def average(group, key):
    return float(np.mean([r[key][-1] if key == "valid" else r[key] for r in group]))


print("decay  fits labels  validation loss (seed 11)")
tried = {0.0: plain[0]}
for decay in (0.001, 0.01, 0.1):
    tried[decay] = train(11, decay=decay)
for decay, one in tried.items():
    print(f"{decay:5g} {one['fit']:12.2f} {one['valid'][-1]:16.3f}")
chosen = min(tried, key=lambda d: tried[d]["valid"][-1])
print(f"chosen by validation loss: {chosen:g}")
decayed = [tried[chosen]] + [train(seed, decay=chosen) for seed in SEEDS[1:]]
# endregion


# %%
# region dropout
print("rate  fits labels  validation loss (seed 11)")
rates = {0.0: plain[0]}
for drop in (0.2, 0.5, 0.8):
    rates[drop] = train(11, drop=drop)
for drop, one in rates.items():
    print(f"{drop:4g} {one['fit']:12.2f} {one['valid'][-1]:16.3f}")
chosen_drop = min(rates, key=lambda d: rates[d]["valid"][-1])
print(f"chosen by validation loss: {chosen_drop:g}")
dropped = [rates[chosen_drop]] + [train(s, drop=chosen_drop) for s in SEEDS[1:]]
# endregion


# %%
# region mode_switch
layer = keras.layers.Dropout(0.5, seed=11)
ones = np.ones(10_000, dtype="float32")
out = layer(ones, training=True).numpy()
print("training mode: values", np.unique(out).tolist(), f"mean {out.mean():.2f}")
print("evaluation mode: values", np.unique(layer(ones, training=False)).tolist())

model = dropped[0]["model"]
# the mistake: dropout stays on while we predict
first = model(X_test, training=True).numpy().argmax(1)
second = model(X_test, training=True).numpy().argmax(1)
same = np.array_equal(model(X_test, training=False), model(X_test, training=False))
changed = (first != second).sum().item()
acc_train_mode = (first == y_test).mean()
print(f"training mode, two calls: {changed} of 270 answers differ")
print(
    f"test accuracy {acc_train_mode:.2f} with dropout on, {dropped[0]['test']:.2f} off"
)
print("evaluation mode, two calls give the same scores:", same)
# endregion


# %%
# region augment
picture = X_train[np.flatnonzero(y_true == 3)[0]]
draw_changes(picture)  # defined in the full file
augmented = [train(seed, shift=1) for seed in SEEDS]
print("seed  fits labels  validation loss")
for seed, one in zip(SEEDS, augmented):
    print(f"{seed:4d} {one['fit']:12.2f} {one['valid'][-1]:16.3f}")
# endregion


# %%
# region early_stop
stopped = []
print("seed  best epoch  test at best  test at the end")
for seed, one in zip(SEEDS, plain):
    model = build(np.random.default_rng(seed), 0.0)
    model.set_weights(one["best"])  # no new training: a saved copy
    test = measure(model, X_test, y_test)[1]
    fit, fit_wrong = (
        measure(model, X_train, y_train)[1],
        measure(model, X_train[wrong], y_train[wrong])[1],
    )
    stopped.append(
        {
            "valid": [one["valid"][one["best_epoch"] - 1]],
            "test": test,
            "fit": fit,
            "fit_wrong": fit_wrong,
        }
    )
    print(f"{seed:4d} {one['best_epoch']:11d} {test:13.2f} {one['test']:16.2f}")
# endregion


# %%
# region compare
runs = {"plain": plain, "decay": decayed, "dropout": dropped, "shifts": augmented}
draw_remedies(runs)  # defined in the full file
groups = {**runs, "early stop": stopped}
print("mean of 3 seeds   wrong labels fitted  validation loss  test accuracy")
for name, group in groups.items():
    print(
        f"{name:17s} {average(group, 'fit_wrong'):19.2f}"
        f" {average(group, 'valid'):16.3f} {average(group, 'test'):14.2f}"
    )
# endregion

# %%
# region checks
assert all(r["fit_wrong"] > 0.9 for r in plain), "the plain network memorises"
# An average over one seed proves nothing, so a quick test run skips these.
if len(SEEDS) == 3:
    for r in plain:
        assert r["valid"][-1] > 1.15 * min(r["valid"]), (
            "validation loss should turn upward"
        )
for name, group in groups.items():
    if name != "plain":
        assert average(group, "test") > average(plain, "test") + 0.03, name
        assert average(group, "valid") < average(plain, "valid"), name
assert changed > 0 and same, "dropout is random in training mode only"
assert abs(out.mean() - 1) < 0.05, "scaling keeps the average"
print("All checks passed.")
# endregion
