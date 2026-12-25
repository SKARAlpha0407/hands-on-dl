# %% [markdown]
# # One layer, three kinds of iris
# You watch a fitted line fail as a classifier, build a neuron and a softmax layer in
# TensorFlow, train the layer with slopes you worked out yourself, and see what happens
# when the output and the loss do not fit together.

# %%
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hides start-up messages

# %%
# region data
import math

import keras
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_iris

plt.rcParams.update({"figure.figsize": (6.4, 4), "font.size": 12})
rng = np.random.default_rng(5)

# Made-up flowers with one measurement, the length of a petal in cm. 40 are of the
# short kind (0) and 40 of the long kind (1). The last 20 are giants of the long kind.
lengths = [rng.normal(4, 0.5, 40), rng.normal(6, 0.5, 40), rng.normal(14, 0.5, 20)]
x_made = tf.constant(np.concatenate(lengths), dtype=tf.float32)
y_made = tf.constant(np.repeat([0, 1, 1], [40, 40, 20]))

# Real flowers: 150 irises of three kinds, with four measurements in cm.
iris = load_iris()
KINDS = [str(name) for name in iris.target_names]
X = tf.constant(iris.data, dtype=tf.float32)
y = tf.constant(iris.target)

# Keep 45 flowers out of training, and scale with the numbers of the other 105.
order = rng.permutation(150)
X_train, y_train = tf.gather(X, order[:105]), tf.gather(y, order[:105])
X_held, y_held = tf.gather(X, order[105:]), tf.gather(y, order[105:])
mean = tf.reduce_mean(X_train, axis=0)
spread = tf.math.reduce_std(X_train, axis=0)
X_train, X_held = (X_train - mean) / spread, (X_held - mean) / spread
print(f"made-up flowers: {len(x_made)}")
print(f"irises: {len(X_train)} to train on, {len(X_held)} held out, kinds {KINDS}")
# endregion

# %%
# Drawing helpers. The lesson page leaves them out: they teach no new idea.
RED, BLUE, GREEN = "#bd3216", "#0b5f8f", "#23702f"


def draw_loss(losses):
    fig, ax = plt.subplots()
    ax.plot(losses, color=BLUE, linewidth=2)
    ax.axhline(math.log(3), color="#46554d", linewidth=1)
    ax.annotate("no idea: ln(3) = 1.099", (110, math.log(3) + 0.03))
    ax.set(xlabel="step", ylabel="cross-entropy on the training flowers")
    ax.set(ylim=(0, 1.25), title="The loss starts at ln(3) and falls")
    fig.set_label(
        "The loss starts exactly at 1.099, drops fast in the first 50 steps and then "
        "sinks slowly towards 0.1."
    )
    plt.show()


def draw_boundary(W, b):
    """Colour the map of petal sizes by the kind with the highest score."""
    W, b, centre, width = (part.numpy() for part in (W, b, mean[2:], spread[2:]))
    petals = X.numpy()[:, 2:]
    grid = np.meshgrid(np.linspace(0.5, 7.4, 300), np.linspace(-0.1, 2.8, 300))
    points = np.stack(grid, axis=-1)
    winner = ((points - centre) / width @ W + b).argmax(axis=-1)
    fig, ax = plt.subplots()
    ax.contourf(*grid, winner, levels=[-1, 0, 1, 2], colors=["#dcebcc", "w", "#dcecf5"])
    marks = zip(KINDS, "os^", (GREEN, RED, BLUE), ((1.9, 0.5), (2.9, 1.7), (4.5, 2.5)))
    for kind, (name, mark, color, place) in enumerate(marks):
        ax.plot(*petals[iris.target == kind].T, mark, color=color, markersize=5)
        ax.annotate(name, place, color=color, weight="bold")
    ax.set(xlabel="petal length (cm)", ylabel="petal width (cm)")
    ax.set_title("Three neurons cut the map with straight lines")
    fig.set_label(
        "Straight boundaries split the map of petal sizes into three areas. A few "
        "flowers of versicolor and virginica lie on the wrong side of theirs."
    )
    plt.show()


# %%
# region line_fails
def fit_line(x, target):
    """Least squares from lesson 3. Returns the line, and where it crosses 0.5."""
    columns = tf.stack([x, tf.ones(len(x))], axis=1)
    target = tf.cast(target, tf.float32)
    w, b = tf.linalg.lstsq(columns, target[:, None], fast=False)[:, 0]
    return float(w), float(b), float((0.5 - b) / w)


def count_wrong(x, target, cut):
    return int(tf.math.count_nonzero((x > cut) != (target == 1)))


x_old, y_old = x_made[:80], y_made[:80]
w, b, cut = fit_line(x_old, y_old)
wrong_before = count_wrong(x_old, y_old, cut)
giants_wrong = count_wrong(x_made[80:], y_made[80:], cut)
print(f"80 flowers: the line cuts at {cut:.2f} cm, {wrong_before} of 80 wrong")
print(f"20 giants arrive. The same line gets {giants_wrong} of them wrong")
print(f"its answer for a petal of 14 cm: {w * 14 + b:.1f}, and the label is 1")

_, _, cut = fit_line(x_made, y_made)
wrong_after = count_wrong(x_old, y_old, cut)
print(f"fitted again: the cut is at {cut:.2f} cm, {wrong_after} of the old 80 wrong")

# The same with real petals: is it a virginica? Setosa petals are tiny, so easy.
length, virginica, hard = X[:, 2], tf.cast(y == 2, tf.int64), y > 0
for name, rows_used in (("without", hard), ("with", y >= 0)):
    _, _, cut = fit_line(length[rows_used], virginica[rows_used])
    real_wrong = count_wrong(length[hard], virginica[hard], cut)
    print(f"real irises, {name} the easy setosa: {real_wrong} of 100 hard ones wrong")
# endregion


# %%
# region neuron
def sigmoid(z):
    return 1 / (1 + tf.exp(-z))


def neuron(X, w, b):
    z = tf.linalg.matvec(X, w) + b  # the score: a weighted sum plus a bias
    return z, sigmoid(z)  # the activation turns it into a number from 0 to 1


# Two inputs: petal length and petal width. We chose these weights by hand.
w, b = tf.constant([1.0, 2.0]), tf.constant(-8.0)
flower = X[113:114, 2:]  # one real virginica
z, p = neuron(flower, w, b)
print(f"petal {flower[0, 0]:.1f} x {flower[0, 1]:.1f} cm")
print(f"score {z[0]:.1f}, so virginica with probability {p[0]:.3f}")

z, p = neuron(X[hard][:, 2:], w, b)
right = int(tf.math.count_nonzero((p > 0.5) == (y[hard] == 2)))
print(f"versicolor or virginica? {right} of 100 real flowers right")
# endregion


# %%
# region softmax
def softmax(scores):
    # Taking the highest score away from each row changes nothing in the result, but
    # exp never sees a large number, so it cannot overflow.
    lifted = tf.exp(scores - tf.reduce_max(scores, axis=1, keepdims=True))
    return lifted / tf.reduce_sum(lifted, axis=1, keepdims=True)


# A layer of three neurons, one for each kind. Each column of W belongs to one neuron.
W = tf.constant([[-1.0, 1.0, 1.0], [0.0, -1.0, 1.0]])
b = tf.constant([6.0, 0.0, -5.0])
scores = flower @ W + b
probs = softmax(scores)
print("shapes:", *(tuple(part.shape) for part in (flower, W, b, scores)))
for kind in range(3):
    print(f"{KINDS[kind]:10s} score {scores[0, kind]:.0f}, p {probs[0, kind]:.3f}")
built_in = tf.nn.softmax(scores)
print(f"sum of p: {tf.reduce_sum(probs):.3f}")
print(f"TensorFlow's own softmax gives versicolor {built_in[0, 1]:.3f}")

huge = scores + 1000
naive = tf.exp(huge) / tf.reduce_sum(tf.exp(huge), axis=1, keepdims=True)
print("1000 higher, plain formula:", [round(p, 3) for p in naive[0].numpy().tolist()])
print(
    "1000 higher, our softmax:  ",
    [round(p, 3) for p in softmax(huge)[0].numpy().tolist()],
)
# endregion


# %%
# region loss
def cross_entropy(scores, y):
    # logsumexp is the logarithm of the total under the fraction, without overflow.
    log_probs = scores - tf.reduce_logsumexp(scores, axis=1, keepdims=True)
    return -tf.reduce_mean(tf.gather(log_probs, y, batch_dims=1))


truth = tf.constant([2])  # the flower is a virginica
by_hand = cross_entropy(scores, truth)
built_in = keras.losses.SparseCategoricalCrossentropy(from_logits=True)(truth, scores)
print(f"loss for our flower: {by_hand:.3f}, and Keras says {built_in:.3f}")
no_idea = float(cross_entropy(tf.zeros((1, 3)), truth))
print(f"three equal scores: {no_idea:.4f}, and ln(3) is {math.log(3):.4f}")

# One neuron with one flower that is NOT a virginica (0), and a score of 6 for "yes".
# Take 50 steps at rate 1 on the score itself, with the slope of each loss.
p = sigmoid(tf.constant(6.0))
print(f"\nsure and wrong, p = {p:.4f}")
print(f"slope of squared error {2 * p * p * (1 - p):.4f}, of cross-entropy {p:.4f}")
end = {}
for name in ("squared error", "cross-entropy"):
    z = tf.constant(6.0)
    for step in range(50):
        p = sigmoid(z)
        z = z - (2 * p * p * (1 - p) if name == "squared error" else p)
    end[name] = float(sigmoid(z))
    print(f"after 50 steps with {name}: score {z:5.2f}, p {end[name]:.3f}")
# endregion


# %%
# region train
def slopes(X, y, W, b):
    scores = X @ W + b
    miss = softmax(scores) - tf.one_hot(y, W.shape[1])
    slope_W = tf.matmul(X, miss, transpose_a=True) / len(y)
    return slope_W, tf.reduce_mean(miss, axis=0)


def train(X, y, classes, rate, steps):
    W, b = tf.zeros((X.shape[1], classes)), tf.zeros(classes)
    losses = [float(cross_entropy(X @ W + b, y))]
    for step in range(steps):
        slope_W, slope_b = slopes(X, y, W, b)
        W, b = W - rate * slope_W, b - rate * slope_b
        losses.append(float(cross_entropy(X @ W + b, y)))
    return W, b, losses


def accuracy(X, y, W, b):
    return float(np.mean(tf.argmax(X @ W + b, axis=1) == y))


# Four measurements, three kinds. Does the framework find the same slope as we do?
W = tf.Variable(tf.zeros((4, 3)))
with tf.GradientTape() as tape:
    loss = cross_entropy(X_train @ W, y_train)
ours = slopes(X_train, y_train, W, tf.zeros(3))[0]
gap = float(tf.reduce_max(tf.abs(tape.gradient(loss, W) - ours)))
print(f"largest gap between our slopes and TensorFlow's: {gap:.0e}")

W, b, losses = train(X_train, y_train, classes=3, rate=0.5, steps=300)
print(f"loss {losses[0]:.4f} at the start, {losses[-1]:.3f} after 300 steps")
usual = int(tf.argmax(tf.math.bincount(tf.cast(y_train, tf.int32))))
baseline = float(np.mean(y_held == usual))
held_score = accuracy(X_held, y_held, W, b)
print(f"45 held-out flowers: {held_score:.2f} right")
print(f"always answering '{KINDS[usual]}': {baseline:.2f} right")

# Back to the made-up flowers, giants included. The cut is where both scores tie.
middle, width = tf.reduce_mean(x_made), tf.math.reduce_std(x_made)
x_scaled = (x_made - middle) / width
W, b, _ = train(x_scaled[:, None], y_made, classes=2, rate=1.0, steps=300)
tie = (b[0] - b[1]) / (W[0, 1] - W[0, 0])
cut = float(tie * width + middle)
wrong_softmax = count_wrong(x_made, y_made, cut)
print(f"with the 20 giants: the cut is at {cut:.2f} cm, {wrong_softmax} of 100 wrong")

draw_loss(losses)  # defined in the full file
# endregion

# %%
# region boundary
# The same training on petal length and width only, so that we can draw it.
W, b, _ = train(X_train[:, 2:], y_train, classes=3, rate=0.5, steps=300)
print(f"two measurements: {accuracy(X_held[:, 2:], y_held, W, b):.2f} right, held out")

draw_boundary(W, b)  # defined in the full file
# endregion


# %%
# region loss_pairing
def fit_layer(loss_fn):
    """Train the framework's own layer, which gives raw scores, on this loss."""
    keras.utils.set_random_seed(5)
    layer = keras.layers.Dense(3)  # starts from small random weights
    layer.build((None, 4))
    for step in range(300):
        with tf.GradientTape() as tape:
            loss = loss_fn(y_train, layer(X_train))
        found = tape.gradient(loss, layer.trainable_variables)
        for weights, slope in zip(layer.trainable_variables, found):
            weights.assign_sub(0.5 * slope)
    return layer, float(loss)


right_loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
judged = {}
for name, loss_fn in (
    ("from_logits=True", right_loss),
    ("from_logits left out", keras.losses.SparseCategoricalCrossentropy()),
):
    layer, reported = fit_layer(loss_fn)
    judged[name] = float(right_loss(y_train, layer(X_train)))
    score = np.mean(tf.argmax(layer(X_held), axis=1) == y_held)
    print(f"{name}: the run reports a loss of {reported:.3f}")
    print(f"  judged by the right loss {judged[name]:.3f}, held-out score {score:.2f}")

# Labels as class numbers or as rows of 0 and 1: the same loss under two names.
scores, truth = tf.constant([[1.0, 3.0, 2.0]]), tf.constant([2])
row = tf.constant([[0.0, 0.0, 1.0]])
one_hot_loss = keras.losses.CategoricalCrossentropy(from_logits=True)
print(f"\nlabel as class number {right_loss(truth, scores):.3f}")
print(f"label as one-hot row  {one_hot_loss(row, scores):.3f}")
# Several labels can be true at once: one sigmoid for each.
both = tf.constant([[0.0, 1.0, 1.0]])
yes_no_loss = keras.losses.BinaryCrossentropy(from_logits=True)
print(f"two true labels, one sigmoid each: {yes_no_loss(both, scores):.3f}")
# endregion

# %%
# region checks
assert giants_wrong == 0, "the first line should already get the giants right"
assert wrong_after >= wrong_before + 3, "the giants should drag the line off course"
assert real_wrong > 8, "the easy setosa should drag the line for real irises too"
assert end["squared error"] > 0.9, (
    "squared error should hardly move when sure and wrong"
)
assert end["cross-entropy"] < 0.1, "cross-entropy should repair the mistake"
assert abs(losses[0] - math.log(3)) < 1e-4, "zero weights should give a loss of ln(3)"
assert gap < 1e-5, "our slopes should match the framework's"
assert held_score > baseline + 0.4, "the layer should beat the most common kind"
assert wrong_softmax < wrong_after, "the trained layer should ignore the giants"
right, wrong = judged["from_logits=True"], judged["from_logits left out"]
assert wrong > 2 * right, "raw scores read as probabilities should fit worse"
print("All checks passed.")
# endregion
