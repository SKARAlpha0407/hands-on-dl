# %% [markdown]
# # Down the loss surface
# You write gradient descent by hand in TensorFlow, watch it settle, crawl and explode,
# find the learning rate where it breaks, and rescue a run on real medical records.

# %%
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hides start-up messages

# %%
# region data
import keras
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_diabetes

rng = np.random.default_rng(4)

# The log book of a mountain hut: 12 minutes for each km, plus half an hour for tea.
km = rng.uniform(0.2, 3, size=(2000, 1))
minutes = 12 * km[:, 0] + 30 + rng.normal(0, 4, size=2000)
X_walks = tf.constant(km, dtype=tf.float32)
y_walks = tf.constant(minutes, dtype=tf.float32)

# Real patients: ten measurements, and how far their diabetes had moved on a year later.
patients = load_diabetes(scaled=False)
X_raw = tf.constant(patients.data, dtype=tf.float32)
y_sick = tf.constant(patients.target, dtype=tf.float32)

for name, X, y in (("walks", X_walks, y_walks), ("patients", X_raw, y_sick)):
    average = tf.reduce_mean(y)
    print(f"{name}: {len(X)} rows x {X.shape[1]}, average target {average:.1f}")
# endregion

# %%
# Drawing helpers. The lesson page leaves them out: they teach no new idea.
# Small charts with large text can still be read on a phone.
plt.rcParams.update({"figure.figsize": (4.3, 3.6), "font.size": 14})
plt.rcParams.update({"axes.titlesize": 14, "axes.titlelocation": "left"})
plt.rcParams.update({"axes.spines.right": False, "axes.spines.top": False})
RED, BLUE, GREEN, BROWN = "#bd3216", "#0b5f8f", "#23702f", "#c9a27e"


def draw_map(path):
    """The loss for every pair (w, b) as contour lines, with the path on top."""
    path = np.array(path)
    grid_w, grid_b = np.meshgrid(np.linspace(-4, 32, 90), np.linspace(-5, 40, 90))
    guess = grid_w[..., None] * km[:, 0] + grid_b[..., None]
    surface = np.mean((guess - minutes) ** 2, axis=-1)
    fig, ax = plt.subplots()
    ax.contour(grid_w, grid_b, surface, levels=2.0 ** np.arange(4, 12), colors=BROWN)
    ax.plot(path[:, 0], path[:, 1], "o-", color=RED, markersize=4)
    ax.plot(12, 30, "*", color=BLUE, markersize=16)
    plate = {"facecolor": "white", "edgecolor": "none", "pad": 1}
    ax.annotate("start", (0, 0), (1.2, -3), bbox=plate)
    ax.annotate("true pace\nand tea stop", (12, 30), (13.8, 31.2), bbox=plate)
    ax.set(xlabel="weight w (minutes per km)", ylabel="bias b (minutes)")
    ax.set_title("Two long steps, then a slow walk\nalong the floor")
    fig.set_label(
        "The path takes two long steps down the steep side of an oval valley, then "
        "many short ones along its floor to the star."
    )
    plt.show()


def draw_curves(curves, title, finding, *, best=None, **axes):
    """Loss curves, each with its name at a place that you choose."""
    fig, ax = plt.subplots()
    for name, (x, losses, color, place) in curves.items():
        style = "o-" if len(losses) < 10 else "-"
        ax.plot(x, losses, style, color=color, linewidth=2)
        ax.annotate(name, place, va="center")
    if best is not None:
        ax.hlines(best, 0, 100, color="#46554d", linewidth=1)
        ax.annotate("best possible", (30, 0.86 * best), va="center")
    ax.set(title=title, **axes)
    fig.set_label(finding)
    plt.show()


def draw_rates(losses):
    slow, good, wild = losses
    draw_curves(
        {
            f"rate {slow}": (range(101), losses[slow], BLUE, (103, losses[slow][-1])),
            f"rate {good}": (range(101), losses[good], GREEN, (103, losses[good][-1])),
            f"rate {wild}": (range(101), losses[wild], RED, (103, losses[wild][-1])),
        },
        "One rate crawls, one gets there,\none climbs",
        f"At rate {good} the loss drops at once, at {slow} it sinks slowly, and at "
        f"{wild} it grows.",
        yscale="log",
        xlabel="step",
        ylabel="loss, in powers of 10",
        xlim=(0, 148),
    )


def draw_batches(full, mini):
    passes = np.linspace(0, len(full) - 1, len(mini))
    draw_curves(
        {
            "all 2000 at once: 3 steps": (range(len(full)), full, RED, (0.72, 700)),
            "batches of 20: 300 steps": (passes, mini, BLUE, (0.72, 11.5)),
        },
        "The same reading,\na hundred times more steps",
        "Batches of 20 reach a low loss within one pass. Full batches stay higher.",
        yscale="log",
        ylim=(8, 3500),
        xlabel="passes over the data",
        ylabel="loss on all walks",
    )


def draw_scaling(raw, scaled, best):
    draw_curves(
        {
            "raw": (range(101), raw, RED, (102, raw[-1])),
            "scaled": (range(101), scaled, BLUE, (102, scaled[-1])),
        },
        "Scaled columns reach the best\nloss, raw ones crawl",
        "After 100 steps the scaled run lies on the best possible loss, far below the "
        "raw one.",
        best=best,
        ylim=(2000, 9000),
        xlim=(0, 135),
        xlabel="step",
        ylabel="loss",
    )


# %%
# region update_rule
def mse(X, y, w, b):
    return tf.reduce_mean((tf.linalg.matvec(X, w) + b - y) ** 2)


def slopes(X, y, w, b):
    miss = tf.linalg.matvec(X, w) + b - y
    slope_w = 2 * tf.linalg.matvec(X, miss, transpose_a=True) / len(y)
    return slope_w, 2 * tf.reduce_mean(miss)


# Two walks without a tea stop: 1 km took 12 minutes and 2 km took 24.
X_two, y_two = tf.constant([[1.0], [2.0]]), tf.constant([12.0, 24.0])
w, b, rate = tf.zeros(1), tf.constant(0.0), 0.1
for step in range(4):
    slope, _ = slopes(X_two, y_two, w, b)
    loss = mse(X_two, y_two, w, b)
    print(f"step {step}: w {w[0]:5.2f}, loss {loss:6.2f}, slope {slope[0]:5.1f}")
    w = w - rate * slope  # the update rule; the bias stays at 0 for now

# TensorFlow finds the slope and Keras takes the step. Both match the loop above.
w = keras.Variable([0.0])
with tf.GradientTape() as tape:
    loss = mse(X_two, y_two, w, b)
slope = tape.gradient(loss, w)
keras.optimizers.SGD(learning_rate=rate).apply_gradients([(slope, w)])
print(f"Its own slope is {slope[0]:.1f}, and its step ends at {w.numpy()[0]:.1f}")
# endregion


# %%
# region descend
def descend(X, y, rate, steps):
    w, b = tf.zeros(X.shape[1]), tf.constant(0.0)
    stops = [(w, b)]
    for step in range(steps):
        slope_w, slope_b = slopes(X, y, w, b)
        w, b = w - rate * slope_w, b - rate * slope_b
        stops.append((w, b))
    return stops


stops = descend(X_walks, y_walks, rate=0.1, steps=200)
for step in (0, 1, 2, 5, 20, 50, 100, 200):
    w, b = stops[step]
    loss = mse(X_walks, y_walks, w, b)
    print(f"step {step:3d}: w {w[0]:5.2f}, b {b:5.2f}, loss {loss:7.2f}")

draw_map([(float(w[0]), float(b)) for w, b in stops])  # defined in the full file
# endregion


# %%
# region learning_rates
def losses_along(X, y, stops):
    return [float(mse(X, y, w, b)) for w, b in stops]


losses, shown = {}, (0, 1, 2, 10, 100)
print("after step", *(f"{step:11d}" for step in shown))
for rate in (0.002, 0.1, 0.25):
    walk = descend(X_walks, y_walks, rate, steps=100)
    losses[rate] = losses_along(X_walks, y_walks, walk)
    print(f"rate {rate:<5}", *(f"{losses[rate][step]:11.1f}" for step in shown))

draw_rates(losses)
# endregion

# %%
# region divergence_limit
# One weight: the bowl has the same curvature everywhere, h = 2 x the mean of x^2.
h = 2 * float(tf.reduce_mean(X_two**2))
print(f"two walks: curvature h = {h:.0f}, so the limit is 2 / {h:.0f} = {2 / h:.1f}")
for rate in (0.1, 0.2, 0.3, 0.41):
    w = tf.zeros(1)
    visited = []
    for step in range(5):
        w = w - rate * slopes(X_two, y_two, w, tf.constant(0.0))[0]
        visited.append(f"{w[0]:6.2f}")
    print(f"  rate {rate:.2f}: w goes 0 ->", " ".join(visited))


# Several weights: every direction has its own curvature. eigvalsh lists them from the
# gentlest to the sharpest, and the sharpest one sets the limit for all of them.
def rate_limit(X):
    columns = tf.cast(tf.concat([X, tf.ones((len(X), 1))], axis=1), tf.float64)
    curvatures = tf.linalg.eigvalsh(2 * tf.transpose(columns) @ columns / len(X))
    return 2 / float(curvatures[-1])


limit = rate_limit(X_walks)
below = losses_along(X_walks, y_walks, descend(X_walks, y_walks, 0.98 * limit, 300))
above = losses_along(X_walks, y_walks, descend(X_walks, y_walks, 1.02 * limit, 300))
print(f"all walks: the limit is {limit:.3f}, and the loss starts at {below[0]:.0f}")
print(f"  2% below the limit, after 300 steps: {below[-1]:.2f}")
print(f"  2% above the limit, after 300 steps: {above[-1]:.1e}")
# endregion

# %%
# region mini_batches
w, b = tf.zeros(1), tf.constant(0.0)
print(f"slope from all 2000 walks: {slopes(X_walks, y_walks, w, b)[0][0]:.0f}")
noise = {}
for size in (1, 10, 100):
    guesses = []
    for draw in range(1000):
        rows = rng.choice(2000, size, replace=False)
        X_some, y_some = tf.gather(X_walks, rows), tf.gather(y_walks, rows)
        guesses.append(slopes(X_some, y_some, w, b)[0][0])
    noise[size] = np.std(guesses)
    print(f"  from {size:3d} walks at random: typically off by {noise[size]:.0f}")


def mini_batch_descend(X, y, rate, size, epochs):
    w, b = tf.zeros(X.shape[1]), tf.constant(0.0)
    stops = [(w, b)]
    for epoch in range(epochs):
        order = rng.permutation(len(y))  # a new order for every pass
        for start in range(0, len(y), size):
            rows = order[start : start + size]
            slope_w, slope_b = slopes(tf.gather(X, rows), tf.gather(y, rows), w, b)
            w, b = w - rate * slope_w, b - rate * slope_b
            stops.append((w, b))
    return stops


# Both runs read every walk three times. One takes 3 steps, the other takes 300.
full = losses_along(X_walks, y_walks, descend(X_walks, y_walks, 0.1, steps=3))
mini_stops = mini_batch_descend(X_walks, y_walks, 0.1, size=20, epochs=3)
mini = losses_along(X_walks, y_walks, mini_stops)
print(f"after 3 passes: all at once {full[-1]:.1f}, batches of 20 {mini[-1]:.1f}")

draw_batches(full, mini)
# endregion


# %%
# region scaling
def least_squares_loss(X, y):
    columns = tf.concat([X, tf.ones((len(X), 1))], axis=1)
    answer = tf.linalg.lstsq(columns, y[:, None], fast=False)
    return float(tf.reduce_mean(((columns @ answer)[:, 0] - y) ** 2))


first_try = losses_along(X_raw, y_sick, descend(X_raw, y_sick, rate=0.01, steps=6))
print("raw columns, rate 0.01:", " ".join(f"{loss:.1e}" for loss in first_try))

largest = " ".join(f"{value:.0f}" for value in patients.data.max(axis=0))
print("largest value in each column:", largest)
mean, spread = tf.reduce_mean(X_raw, axis=0), tf.math.reduce_std(X_raw, axis=0)
X_scaled = (X_raw - mean) / spread

runs = {}
for name, X in (("raw", X_raw), ("scaled", X_scaled)):
    limit = rate_limit(X)
    runs[name] = losses_along(X, y_sick, descend(X, y_sick, 0.8 * limit, steps=100))
    end, best = runs[name][-1], least_squares_loss(X, y_sick)
    print(f"{name:6s} limit {limit:.1e}, after 100 steps {end:.0f}, best {best:.0f}")

draw_scaling(runs["raw"], runs["scaled"], best)
# endregion

# %%
# region checks
w, b = stops[-1]
assert abs(w[0] - 12) < 1 and abs(b - 30) < 2, "missed the true pace"
assert below[-1] < below[0] / 10, "2% below the limit, the loss should fall"
assert above[-1] > above[0] * 10, "2% above the limit, the loss should grow"
assert noise[1] > 2 * noise[10] > 4 * noise[100], "bigger batches, steadier slopes"
assert mini[-1] < full[-1] / 2, "mini-batches should win for the same reading"
assert first_try[1] > 1000 * first_try[0], "the raw run should explode at 0.01"
assert runs["scaled"][-1] < 1.01 * best, "the scaled run should end within 1%"
assert runs["raw"][-1] > 1.2 * best, "the raw run should still be far away"
assert best < tf.math.reduce_variance(y_sick), "the line should beat the average"
print("All checks passed.")
# endregion
