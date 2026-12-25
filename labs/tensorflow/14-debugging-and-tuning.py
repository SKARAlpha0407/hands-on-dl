# %% [markdown]
# # Six faults, one routine
# One healthy training job and six broken ones go through the same checks. None of the
# broken jobs raises an error.

# %%
# region data
import os

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_digits
from tensorflow import keras

SEED = int(os.environ.get("LAB_SEED", "14"))  # try another seed: the checks still hold
digits = load_digits()
rng = np.random.default_rng(SEED)  # makes the same data as the PyTorch lab
order = rng.permutation(len(digits.target))
X = digits.data[order].astype("float32") / 16  # ink: 0 is white, 1 is black
y = digits.target[order]
X_train, X_valid, X_test = X[:1257], X[1257:1527], X[1527:]
y_train, y_valid, y_test = y[:1257], y[1257:1527], y[1527:]


def table(d, width):
    return rng.normal(0, 0.2, (d, width)).astype("float32")


W1, W2 = table(64, 32), table(32, 10)  # every job starts from these weights
orders = [rng.permutation(1257) for epoch in range(10)]  # and sees these batches
print(f"{len(X_train)} to train on, {len(X_valid)} to validate, {len(X_test)} to test")
# endregion


# %%
# region healthy_run
def build(W1, W2):
    net = keras.Sequential(
        [
            keras.Input((64,)),
            keras.layers.Dense(len(W2), activation="relu"),
            keras.layers.Dense(10),  # raw scores
        ]
    )
    for layer, W in zip(net.layers, (W1, W2)):
        layer.set_weights([W, np.zeros(W.shape[1], "float32")])
    return net


def loss_fn(scores, labels):
    """Takes raw scores and does the softmax itself."""
    # The Keras loss object would notice a softmax layer and repair it for us.
    losses = tf.nn.sparse_softmax_cross_entropy_with_logits(labels, scores)
    return tf.reduce_mean(losses)


def healthy_job():
    return {
        "net": build(W1, W2),
        "rate": 0.1,
        "X": X_train,
        "y": y_train,
        "X_valid": X_valid,
    }


def update(job, optimiser, X_batch, y_batch):
    net = job["net"]
    with tf.GradientTape() as tape:
        loss = loss_fn(net(X_batch), y_batch)
    grads = tape.gradient(loss, net.trainable_variables)
    optimiser.apply_gradients(zip(grads, net.trainable_variables))
    return float(loss)


def loss_of(job, X_rows, y_rows):
    return float(loss_fn(job["net"](X_rows), y_rows))


def accuracy(job, X_rows, y_rows):
    picks = job["net"](X_rows).numpy().argmax(1)
    return float(np.mean(picks == y_rows))


def train(job):
    """Ten epochs. Returns the training loss before and after each of them."""
    optimiser = keras.optimizers.SGD(job["rate"])
    losses = [loss_of(job, job["X"], job["y"])]
    for order in orders:
        for first in range(0, 1257, 32):
            rows = order[first : first + 32]
            update(job, optimiser, job["X"][rows], job["y"][rows])
        losses.append(loss_of(job, job["X"], job["y"]))
    return losses


job = healthy_job()
losses = train(job)
print(f"healthy: loss {losses[0]:.2f} -> {losses[-1]:.2f}")
print(f"validation accuracy {accuracy(job, job['X_valid'], y_valid):.2f}")
# endregion


# %%
def show_curves(curves):
    fig, ax = plt.subplots(figsize=(4.3, 3.6))
    for name, colour in [("healthy", "#23702f"), ("rate 30", "#bd3216")]:
        ax.plot(curves[name], color=colour, linewidth=2.5)
        ax.text(
            10, curves[name][-1] * 1.25, name, color=colour, ha="right", fontsize=14
        )
    ax.set_yscale("log")
    ax.set_xlabel("epoch", fontsize=14)
    ax.set_ylabel("training loss", fontsize=14)
    ax.set_title("At a rate of 30 the loss\nends above its start", fontsize=14)
    ax.tick_params(labelsize=14)
    fig.set_label("The healthy loss falls while the loss at a rate of 30 stays high")
    fig.tight_layout()
    plt.show()


# %%
# region broken_runs
def with_tag(X_rows, labels):
    """Write the label, as four black or white pixels, into the top right corner."""
    tagged = X_rows.copy()
    for bit, pixel in enumerate([6, 7, 14, 15]):
        tagged[:, pixel] = (labels >> bit) & 1
    return tagged


FAULTS = ["rolled labels", "raw pixels", "softmax twice", "frozen layer", "rate 30"]
FAULTS.append("corner tag")


def broken(fault):
    job = healthy_job()
    if fault == "rolled labels":  # every row gets its neighbour's label
        job["y"] = np.roll(y_train, 1)
    if fault == "raw pixels":  # somebody forgot to divide by 16
        job["X"], job["X_valid"] = X_train * 16, X_valid * 16
    if fault == "softmax twice":  # the loss applies a second one
        job["net"].add(keras.layers.Softmax())
    if fault == "frozen layer":  # left over from an experiment
        job["net"].layers[0].trainable = False
    if fault == "rate 30":  # a slip of the finger
        job["rate"] = 30.0
    if fault == "corner tag":  # the files carry a mark that gives the answer away
        job["X"] = with_tag(X_train, y_train)
        job["X_valid"] = with_tag(X_valid, y_valid)
    return job


curves, trained = {}, {}
print(f"{'job':15s}{'last loss':>10s}{'validation':>12s}")
for name in ["healthy"] + FAULTS:
    trained[name] = healthy_job() if name == "healthy" else broken(name)
    curves[name] = train(trained[name])
    score = accuracy(trained[name], trained[name]["X_valid"], y_valid)
    print(f"{name:15s}{curves[name][-1]:10.3f}{score:12.2f}")
show_curves(curves)
# endregion


# %%
def show_batch(job):
    fig, axes = plt.subplots(2, 4, figsize=(4.3, 3.2))
    for i, ax in enumerate(axes.flat):
        ax.imshow(job["X"][i].reshape(8, 8), cmap="gray_r")
        ax.set_title(f"label {job['y'][i]}", fontsize=14)
        ax.axis("off")
    fig.suptitle("The labels do not fit", fontsize=14)
    fig.set_label("Eight digits of the rolled job, most with a wrong label")
    fig.tight_layout()
    plt.show()


# region look_at_batch
# Ten digits of each kind that we have checked by eye, averaged into one picture each.
checked = np.stack([X_valid[y_valid == k][:10].mean(0) for k in range(10)])


def label_match(job):
    """Share of the first 32 labels that agree with the most similar average digit."""
    rows = job["X"][:32] / np.linalg.norm(job["X"][:32], axis=1, keepdims=True)
    likeness = rows @ (checked / np.linalg.norm(checked, axis=1, keepdims=True)).T
    return float(np.mean(likeness.argmax(1) == job["y"][:32]))


match = {"healthy": label_match(healthy_job())}
match.update({name: label_match(broken(name)) for name in FAULTS})
for name, share in match.items():
    print(f"{name:15s}labels that fit their picture: {share:.0%}")
show_batch(broken("rolled labels"))
# endregion

# %%
# region first_loss
print(f"expected for 10 classes: ln(10) = {np.log(10):.3f}")
start = {}
for name in ["healthy"] + FAULTS:
    job = healthy_job() if name == "healthy" else broken(name)
    start[name] = loss_of(job, job["X"][:32], job["y"][:32])
    print(f"{name:15s}first loss {start[name]:7.2f}")
# endregion


# %%
# region one_batch
def one_batch(job, steps=600):
    """Can the model learn 32 rows by heart? It should, down to a loss near 0."""
    optimiser = keras.optimizers.SGD(job["rate"])
    for step in range(steps):
        update(job, optimiser, job["X"][:32], job["y"][:32])
    return loss_of(job, job["X"][:32], job["y"][:32])


memorised = {}
for name in ["healthy"] + FAULTS:
    job = healthy_job() if name == "healthy" else broken(name)
    memorised[name] = one_batch(job)
    print(f"{name:15s}loss on its one batch after 600 steps: {memorised[name]:.3f}")
print(f"floor with softmax twice: {np.log(np.e + 9) - 1:.2f}")
# endregion


# %%
# region gauges
def gauges(job):
    """One step. Returns update size / weight size for each table, and dead units."""
    tables = [job["net"].layers[0].kernel, job["net"].layers[1].kernel]
    before = [W.numpy() for W in tables]
    update(job, keras.optimizers.SGD(job["rate"]), job["X"][:32], job["y"][:32])
    ratios = [
        float(np.linalg.norm(W.numpy() - old) / np.linalg.norm(old))
        for W, old in zip(tables, before)
    ]
    hidden = job["net"].layers[0](job["X"][:256]).numpy()
    return ratios, float((hidden == 0).all(0).mean())


ratios, dead = {}, {}
print(f"{'job':15s}{'layer 1':>9s}{'layer 2':>9s}{'dead units':>12s}")
for name in ["healthy"] + FAULTS:
    job = healthy_job() if name == "healthy" else broken(name)
    ratios[name], dead[name] = gauges(job)
    print(f"{name:15s}{ratios[name][0]:9.4f}{ratios[name][1]:9.4f}{dead[name]:12.0%}")
# endregion


# %%
# region shortcut
# Break the clue: stamp the tag of the wrong digit (9 minus the label) on every picture.
as_fed, wrong_tag = {}, {}
for name in ["healthy", "corner tag"]:
    job = trained[name]
    as_fed[name] = accuracy(job, job["X_valid"], y_valid)
    wrong_tag[name] = accuracy(job, with_tag(X_valid, 9 - y_valid), y_valid)
    print(f"{name:11s}as fed {as_fed[name]:.2f}   wrong tag {wrong_tag[name]:.2f}")
# endregion

# %%
# region repair
# Each repair undoes one fault. A repaired job is the healthy recipe again.
fixed = {}
for name in FAULTS:
    job = broken(name)
    if name == "rolled labels":
        job["y"] = np.roll(job["y"], -1)
    if name == "raw pixels":
        job["X"], job["X_valid"] = job["X"] / 16, job["X_valid"] / 16
    if name == "softmax twice":
        job["net"].pop()
    if name == "frozen layer":
        job["net"].layers[0].trainable = True
    if name == "rate 30":
        job["rate"] = 0.1
    if name == "corner tag":
        job["X"], job["X_valid"] = X_train, X_valid
    train(job)
    fixed[name] = accuracy(job, job["X_valid"], y_valid)
    print(f"{name:15s}repaired: validation accuracy {fixed[name]:.2f}")
# endregion


# %%
def show_search(trials):
    fig, ax = plt.subplots(figsize=(4.3, 3.6))
    ax.scatter(
        [t["rate"] for t in trials], [t["score"] for t in trials], s=60, c="#0b5f8f"
    )
    ax.set_xscale("log")
    ax.set_xlabel("learning rate (log scale)", fontsize=14)
    ax.set_ylabel("validation accuracy", fontsize=14)
    ax.set_title("Small rates fall behind\nin ten epochs", fontsize=14)
    ax.tick_params(labelsize=14)
    fig.set_label("Twelve random trials: accuracy against learning rate")
    fig.tight_layout()
    plt.show()


# region random_search
trials = []
for trial in range(12):
    rate = float(10 ** rng.uniform(-3, 0))  # every power of ten is as likely
    width = int(round(2 ** rng.uniform(3, 6)))  # 8 to 64 hidden units
    job = healthy_job()
    job["net"], job["rate"] = build(table(64, width), table(width, 10)), rate
    train(job)
    score = accuracy(job, X_valid, y_valid)
    trials.append({"rate": rate, "width": width, "score": score, "job": job})

print(f"{'rate':>7s}{'width':>7s}{'validation':>12s}")
for t in sorted(trials, key=lambda t: -t["score"]):
    print(f"{t['rate']:7.4f}{t['width']:7d}{t['score']:12.3f}")
best = max(trials, key=lambda t: t["score"])
test_score = accuracy(best["job"], X_test, y_test)  # the test set, used once
print(f"chosen: rate {best['rate']:.4f}, width {best['width']}")
print(f"validation {best['score']:.3f}, test {test_score:.3f}")
show_search(trials)
# endregion

# %%
# region checks
assert match["healthy"] > 0.7 and match["rolled labels"] < 0.35, "look at the batch"
assert memorised["rolled labels"] < 0.1, "wrong labels can still be learned by heart"
assert abs(start["healthy"] - np.log(10)) < 1, "a healthy start is near ln(10)"
assert start["raw pixels"] > 6, "raw pixels should show in the first loss"
assert memorised["healthy"] < 0.1, "a healthy model learns one batch"
assert memorised["softmax twice"] > 1.4, "softmax twice has a floor above 1.4"
assert ratios["frozen layer"][0] == 0 and min(ratios["healthy"]) > 0, "frozen is 0"
assert curves["rate 30"][-1] > 2 * np.log(10), "a rate of 30 ends far above a guess"
assert curves["healthy"][-1] < 0.5, "the healthy loss falls"
assert as_fed["corner tag"] > 0.92, "with the tag the score looks excellent"
assert as_fed["corner tag"] - wrong_tag["corner tag"] > 0.15, "a lying tag costs"
assert wrong_tag["healthy"] > 0.8, "the healthy model hardly cares about the corner"
assert min(fixed.values()) > 0.85, "every repaired job recovers"
assert best["score"] > 0.9 and test_score > 0.85, "the search finds a good setting"
print("All checks passed.")
# endregion
