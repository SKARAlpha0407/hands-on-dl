# %% [markdown]
# # A line, a loss and a map
# You score two hand-drawn lines in TensorFlow, draw the loss as a map, find its lowest
# point in one go, let one odd walk spoil it, and then try a line on real patients.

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

plt.rcParams.update({"figure.figsize": (6.4, 4), "font.size": 12})
rng = np.random.default_rng(3)


# The log book of a mountain hut: 12 minutes for each km, plus half an hour for tea.
# Some people walk faster than others, so the times spread by about 4 minutes.
def log_book(walks):
    km = rng.uniform(0.2, 3, size=(walks, 1)).round(1)
    minutes = (12 * km[:, 0] + 30 + rng.normal(0, 4, size=walks)).round()
    X = tf.constant(km, dtype=tf.float32)
    y = tf.constant(minutes, dtype=tf.float32)
    return X, y


X, y = log_book(40)
print(f"X has shape {tuple(X.shape)}, y has shape {tuple(y.shape)}")
for row in range(3):
    print(f"walk {row}: {X[row, 0]:.1f} km in {y[row]:.0f} minutes")
# endregion

# %%
# Drawing helpers. The lesson page leaves them out: they teach no new idea.
RED, BLUE, GREEN, BROWN, GREY = "#bd3216", "#0b5f8f", "#23702f", "#c9a27e", "#46554d"


def draw_lines(X, y, lines, title, finding, names, *, span, nudge=None, **axes):
    """The rows as dots, and each line with its name at its right end."""
    fig, ax = plt.subplots()
    ax.plot(np.asarray(X)[:, 0], np.asarray(y), "o", color=GREY, alpha=0.75)
    ends = np.array(span)
    for name, (w, b, color) in lines.items():
        w, b = np.asarray(w).item(), np.asarray(b).item()
        ax.plot(ends, w * ends + b, color=color, linewidth=2.5)
        x = ends[1] + (ends[1] - ends[0]) / 60
        height = w * ends[1] + b + (nudge or {}).get(name, 0)
        ax.text(x, height, name, va="center", color=color, weight="bold")
    ax.set(title=title, **names, **axes)
    fig.set_label(finding)
    return ax


def draw_guests(X, y, guests):
    draw_lines(
        X,
        y,
        {"Marta": (*guests["Marta"], RED), "Jonas": (*guests["Jonas"], BLUE)},
        "Two guests, two lines, forty walks",
        "Forty dots rise from left to right. Marta's line is steep, Jonas's is gentle, "
        "and they cross near 1.6 km, in the middle of the dots.",
        {"xlabel": "distance (km)", "ylabel": "time (minutes)"},
        span=(0, 3),
        xlim=(-0.05, 3.6),
    )
    plt.show()


def draw_map(grid_w, grid_b, heights, guests, lowest):
    fig, ax = plt.subplots()
    levels = [18, 24, 40, 80, 160, 320, 640, 1280]
    lines = ax.contour(grid_w, grid_b, heights, levels=levels, colors=BROWN)
    ax.clabel(lines, levels=levels[2:], fontsize=10, colors=GREY)
    marks = {
        "Marta": (*guests["Marta"], RED, "o"),
        "Jonas": (*guests["Jonas"], BLUE, "o"),
        "lowest": (*lowest, GREEN, "*"),
    }
    plate = {"facecolor": "white", "edgecolor": "none", "pad": 1}
    for name, (w, b, color, marker) in marks.items():
        ax.text(w + 0.7, b + 1.2, name, color=color, weight="bold", bbox=plate)
        ax.plot(w, b, marker, color=color, markersize=15 if marker == "*" else 8)
    ax.set(xlabel="weight w (minutes per km)", ylabel="bias b (minutes)")
    ax.set_title("Both guests stand on the floor of one long valley")
    fig.set_label(
        "Contour lines form a long, narrow, tilted valley. Marta and Jonas stand near "
        "its two ends, and the lowest point lies between them."
    )
    plt.show()


def draw_nap(X, y, lines):
    colors = {"before": GREY, "squared": RED, "absolute": BLUE}
    ax = draw_lines(
        X,
        y,
        {name: (*line, colors[name]) for name, line in lines.items()},
        "One sleeper tilts the squared fit",
        "Forty dots and three lines. An arrow points up to a walk of 170 minutes, off "
        "the chart. The line fitted with squared error is the steepest.",
        {"xlabel": "distance (km)", "ylabel": "time (minutes)"},
        span=(0, 3),
        nudge={"before": -2.5, "absolute": 0.5, "squared": 1},
        xlim=(-0.05, 3.7),
        ylim=(20, 100),
    )
    arrow = {"arrowstyle": "->", "color": GREY, "linewidth": 2}
    ax.annotate("", (2.8, 99), (2.8, 84), arrowprops=arrow)
    ax.text(2.72, 92, "the sleeper, at 170 minutes", ha="right", va="center")
    plt.show()


def draw_patients(X, y, line, average):
    draw_lines(
        X,
        y,
        {"line": (*line, RED), "mean": (0, average, BLUE)},
        "The line helps, but patients still scatter",
        "442 dots rise loosely with body mass index. A tilted line follows them, the "
        "flat line of the mean does not, and many dots lie far from both.",
        {"xlabel": "body mass index", "ylabel": "disease progression after a year"},
        span=(18, 42),
        xlim=(17, 46),
    )
    plt.show()


# %%
# region predict
def predict(X, w, b):
    # (n, d) times (d,) gives (n,), then b is added to every row
    return tf.linalg.matvec(X, w) + b


# Each guest has their own idea of the pace (w) and of the tea stop (b).
guests = {"Marta": (16.0, 23.0), "Jonas": (9.0, 34.0)}
for name, (pace, tea) in guests.items():
    residual = y - predict(X, tf.constant([pace]), tea)
    close = tf.math.count_nonzero(tf.abs(residual) < 2.5)
    far = tf.math.count_nonzero(tf.abs(residual) > 10)
    print(f"{name}: {pace:.0f} minutes for each km, plus {tea:.0f}")
    print(f"  less than 2.5 minutes off: {close} walks. More than 10 off: {far}")

draw_guests(X, y, guests)  # defined in the full file
# endregion


# %%
# region loss
def mse(pred, target):
    return tf.reduce_mean((pred - target) ** 2)


def mae(pred, target):
    return tf.reduce_mean(tf.abs(pred - target))


# Two walks without tea: 1 km took 12 minutes and 2 km took 24.
X_two, y_two = tf.constant([[1.0], [2.0]]), tf.constant([12.0, 24.0])
for w in (0.0, 10.0, 12.0):
    pred = predict(X_two, tf.constant([w]), 0.0)
    print(f"w {w:4.1f}: predicts {pred.numpy().tolist()}, loss {mse(pred, y_two):.0f}")

for name, (pace, tea) in guests.items():
    pred = predict(X, tf.constant([pace]), tea)
    print(f"{name}: squared {mse(pred, y):.1f}, absolute {mae(pred, y):.1f}")

theirs = keras.losses.mean_squared_error(y, pred)  # Keras takes the target first
print(f"Keras's own squared error for {name}: {theirs:.1f}")
# endregion

# %%
# region baseline
# The laziest model ignores the distance and tells everybody the same number.
mean = tf.reduce_mean(y)
print("guess   squared error")
for guess in (40.0, 45.0, mean, 50.0, 55.0):
    note = "  <- the mean" if guess == mean else ""
    print(f"{guess:5.1f} {mse(tf.fill(y.shape, guess), y):9.1f}{note}")
# endregion


# %%
# region surface
# Every point of this grid is one line: a weight and a bias.
grid_w, grid_b = tf.meshgrid(
    tf.linspace(0.0, 24.0, 97), tf.linspace(10.0, 50.0, 81), indexing="ij"
)


def height_map(X, y, punish):
    # (97, 81, 1) * (n,) broadcasts: a prediction for every line and every walk.
    pred = grid_w[..., None] * X[:, 0] + grid_b[..., None]
    return tf.reduce_mean(punish(pred - y), axis=-1)


def lowest_point(heights):
    place = tf.argmin(tf.reshape(heights, [-1]))
    return tf.reshape(grid_w, [-1])[place], tf.reshape(grid_b, [-1])[place]


heights = height_map(X, y, tf.square)
w_low, b_low = lowest_point(heights)
low, high = tf.reduce_min(heights), tf.reduce_max(heights)
print(f"{tf.size(heights)} lines scored, from {low:.1f} to {high:.0f}")
print(f"the lowest one: w {w_low:.2f}, b {b_low:.1f}")
mixed = mse(predict(X, tf.constant([16.0]), 34.0), y)
print(f"Marta's pace with Jonas's tea stop: w 16, b 34, loss {mixed:.1f}")

draw_map(grid_w, grid_b, heights, guests, (w_low, b_low))
# endregion


# %%
# region least_squares
def best_line(X, y):
    # A column of ones turns the bias into one more weight.
    columns = tf.concat([X, tf.ones((len(X), 1))], axis=1)
    answer = tf.linalg.lstsq(columns, y[:, None], fast=False)[:, 0]
    return answer[:-1], answer[-1]


w, b = best_line(X, y)
least = mse(predict(X, w, b), y)
print(f"best line: w {w[0]:.2f}, b {b:.2f}, loss {least:.2f}")
truth = mse(predict(X, tf.constant([12.0]), 30.0), y)
print(f"the truth: w 12.00, b 30.00, loss {truth:.2f}")

# The calculator from lesson 2: how steep is the loss at the best line, and at Jonas's?
slopes = {}
for name, (pace, tea) in {"best": (w, b), "Jonas": ([9.0], 34.0)}.items():
    w_here, b_here = tf.Variable(pace), tf.Variable(tea)
    with tf.GradientTape() as tape:
        loss = mse(predict(X, w_here, b_here), y)
    slope_w, slope_b = tape.gradient(loss, [w_here, b_here])
    slopes[name] = (float(slope_w[0]), float(slope_b))
    print(f"slopes for {name}: {slopes[name][0]:z.2f} and {slopes[name][1]:z.2f}")

w_many, b_many = best_line(*log_book(4000))
print(f"from 4000 walks instead of 40: w {w_many[0]:.2f}, b {b_many:.2f}")
# endregion

# %%
# region outlier
# One guest walks 2.8 km, falls asleep by the stove, and signs out after 170 minutes.
X_nap = tf.concat([X, [[2.8]]], axis=0)
y_nap = tf.concat([y, [170.0]], axis=0)
squares = (predict(X_nap, w, b) - y_nap) ** 2
print(f"squares of the 40 old walks: {tf.reduce_sum(squares[:-1]):.0f} in total")
print(f"square of the sleeper alone: {squares[-1]:.0f}")

# Fit all 41 walks, once with each loss. Then ask: how well are the other 40 served?
place = lowest_point(height_map(X_nap, y_nap, tf.abs))
lines = {"before": (w, b), "squared": best_line(X_nap, y_nap), "absolute": place}
others = {}
print("line          w      b   average miss on the other 40")
for name, (pace, tea) in lines.items():
    pace = tf.reshape(pace, [1])
    others[name] = mae(predict(X, pace, tea), y)
    print(f"{name:9s} {pace[0]:5.2f}  {tea:5.2f}   {others[name]:.1f} minutes")

draw_nap(X_nap, y_nap, lines)
# endregion

# %%
# region real_data
patients = load_diabetes(scaled=False)
X_sick = tf.constant(patients.data, dtype=tf.float32)
y_sick = tf.constant(patients.target, dtype=tf.float32)
average = tf.reduce_mean(y_sick)
print(f"{len(X_sick)} patients x {X_sick.shape[1]} features")
low, high = tf.reduce_min(y_sick), tf.reduce_max(y_sick)
print(f"targets from {low:.0f} to {high:.0f}, mean {average:.0f}")

bmi = patients.feature_names.index("bmi")
w_bmi, b_bmi = best_line(X_sick[:, bmi : bmi + 1], y_sick)
w_ten, b_ten = best_line(X_sick, y_sick)
answers = {
    "the mean": tf.fill(y_sick.shape, average),
    "body mass index": predict(X_sick[:, bmi : bmi + 1], w_bmi, b_bmi),
    "all ten features": predict(X_sick, w_ten, b_ten),
}
scores = {}
for name, pred in answers.items():
    scores[name] = mse(pred, y_sick)
    print(f"{name:17s} squared {scores[name]:5.0f}, absolute {mae(pred, y_sick):4.1f}")
print(f"weight of the body mass index: {w_bmi[0]:.1f} alone, {w_ten[bmi]:.1f} of ten")

draw_patients(X_sick[:, bmi : bmi + 1], y_sick, (w_bmi, b_bmi), average)
# endregion

# %%
# region checks
marta, jonas = (predict(X, tf.constant([p]), t) for p, t in guests.values())
assert mse(jonas, y) < mse(marta, y), "squared error should prefer Jonas"
assert mae(marta, y) < mae(jonas, y), "absolute error should prefer Marta"
assert abs(w[0] - 12) < 2.5 and abs(b - 30) < 5, "40 walks: too far from the truth"
assert abs(w_many[0] - 12) < 0.4 and abs(b_many - 30) < 0.8, "4000 walks: too far"
assert mixed > mse(tf.fill(y.shape, mean), y), "good halves need not fit together"
assert least <= truth and least < mse(jonas, y), "no line should beat the best one"
assert least < tf.math.reduce_variance(y) / 3, "the line should beat the mean clearly"
assert abs(w_low - w[0]) < 0.5 and abs(b_low - b) < 1, "the map should agree"
usual_km, usual_minutes = tf.reduce_mean(X), tf.reduce_mean(y)
print(f"the average walk: {usual_km:.3f} km in {usual_minutes:.1f} minutes")
assert abs(w[0] * usual_km + b - usual_minutes) < 0.01, "the line should meet it"
assert max(map(abs, slopes["best"])) < 0.01, "the ground should be flat there"
assert max(map(abs, slopes["Jonas"])) > 0.5, "Jonas should stand on a slope"
assert lines["squared"][0] - w[0] > 3, "the sleeper should tilt the squared fit"
assert others["squared"] > 1.2 * others["before"], "the tilt should hurt the others"
assert others["absolute"] < 1.1 * others["before"], "the absolute fit should not"
assert scores["all ten features"] < 0.55 * scores["the mean"], "ten beat the mean"
print("All checks passed.")
# endregion
