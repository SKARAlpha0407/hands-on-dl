# %% [markdown]
# # Nudge it and see
# You look for hidden settings blindfolded, then measure slopes with small nudges in
# TensorFlow, compare them with the exact rules, and let the framework find them.

# %%
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hides start-up messages

# %%
# region blind_search
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

rng = np.random.default_rng(2)
right = tf.constant([4, 3, 8, 1, 6, 9, 2, 7, 1.5, 8.5], dtype=tf.float64)


def loss(knobs):
    """0 when every knob is right, and larger the further off they are."""
    return tf.reduce_sum((knobs - right[: knobs.shape[-1]]) ** 2, axis=-1)


print("knobs  every knob within 0.5  furthest knob in the best guess")
for count in (1, 2, 10):
    guesses = tf.constant(rng.uniform(0, 10, size=(1000, count)))
    off = tf.abs(guesses - right[:count])
    close = tf.math.count_nonzero(tf.reduce_all(off < 0.5, axis=1))
    furthest = tf.reduce_max(off[tf.argmin(loss(guesses))])
    print(f"{count:5d}  {close:3d} of 1000 {furthest:28.2f} off")
# endregion

# %%
# Drawing helpers. The lesson page leaves them out: they teach no new idea.
RED, BLUE, BROWN = "#bd3216", "#0b5f8f", "#c9a27e"
plt.rcParams.update({"figure.figsize": (6.4, 4), "font.size": 12})


def draw_errors(sizes, errors):
    """The average error of the measured slope for every size of the nudge."""
    fig, ax = plt.subplots()
    ax.loglog(sizes, errors["float32"], "o-", color=RED, linewidth=2)
    ax.loglog(sizes, errors["float64"], "s-", color=BLUE, linewidth=2)
    ax.annotate("float32", (2e-4, 0.02), color=RED, weight="bold")
    ax.annotate("float64", (2e-6, 3e-8), color=BLUE, weight="bold")
    ax.invert_xaxis()
    ax.set(xlabel="size of the nudge (smaller to the right)")
    ax.set(ylabel="error, as a share of the true slope")
    ax.set_title("Smaller helps at first, then it hurts")
    fig.set_label(
        "Both curves are V-shaped. The error is smallest at a nudge of 0.01 for "
        "float32, and at 0.00001 for float64."
    )
    plt.show()


def draw_map(f, point, slopes):
    """Contour lines of a function of two inputs, with its gradient as an arrow."""
    a, b = (np.asarray(value) for value in point)
    grid_a, grid_b = np.meshgrid(np.linspace(-4, 4, 90), np.linspace(-3, 3, 90))
    fig, ax = plt.subplots()
    ax.contour(grid_a, grid_b, f((grid_a, grid_b)), [1, 2, 4, 8, 14, 22], colors=BROWN)
    tip = np.array([a, b]) + np.asarray(slopes) / 5  # a fifth of its true length
    arrow = {"color": RED, "width": 2, "headwidth": 10, "shrink": 0}
    ax.annotate("", tip, (a, b), arrowprops=arrow)
    ax.plot(a, b, "o", color=BLUE)
    plate = {"facecolor": "white", "edgecolor": "none", "pad": 1}
    ax.text(a - 0.2, b - 0.1, "you are here", ha="right", bbox=plate)
    ax.text(tip[0] - 0.2, tip[1], "gradient", ha="right", color=RED, bbox=plate)
    ax.set(xlabel="a", ylabel="b", aspect="equal")
    ax.set_title("The arrow crosses the contour line squarely")
    fig.set_label(
        "Oval contour lines around a lowest point in the middle. From the point "
        "(2, 1) an arrow points up and right, square to the line that it starts on."
    )
    plt.show()


# %%
# region nudge
def volume(side):
    return side * side * side


def slope_by_nudge(f, x, eps):
    return (f(x + eps) - f(x - eps)) / (2 * eps)


side = tf.constant(2.0, dtype=tf.float64)
print("nudge    up only   up and down")
for eps in (1, 0.1, 0.01, 0.001):
    up_only = (volume(side + eps) - volume(side)) / eps
    print(f"{eps:<5} {up_only:10.6f} {slope_by_nudge(volume, side, eps):12.6f}")
# endregion


# %%
# region nudge_size
def average_error(eps, dtype):
    sides = tf.cast(tf.linspace(1.0, 3.0, 200), dtype)  # one point could be lucky
    true = 3 * sides**2
    miss = tf.abs(slope_by_nudge(volume, sides, eps) - true)
    return float(tf.reduce_mean(miss / true))


sizes = [10.0**-k for k in range(1, 11)]
types = {"float32": tf.float32, "float64": tf.float64}
print("nudge     float32    float64")
for eps in sizes:
    sides = [tf.constant(2.0, dtype=dtype) for dtype in types.values()]
    low, high = (slope_by_nudge(volume, side, eps) for side in sides)
    print(f"{eps:.0e} {low:10.4f} {high:10.4f}")

errors = {}
for name, dtype in types.items():
    errors[name] = [average_error(eps, dtype) for eps in sizes]
    size = sizes[int(np.argmin(errors[name]))]
    print(f"{name}: best nudge {size:.0e}, average error {min(errors[name]):.0e}")

draw_errors(sizes, errors)  # defined in the full file
# endregion

# %%
# region exact_rules
rules = {
    "x^3": (lambda x: x**3, lambda x: 3 * x**2),
    "x^3 + 5x": (lambda x: x**3 + 5 * x, lambda x: 3 * x**2 + 5),
    "x^2 * exp(x)": (
        lambda x: x**2 * tf.exp(x),
        lambda x: 2 * x * tf.exp(x) + x**2 * tf.exp(x),
    ),
    "exp(x)": (tf.exp, tf.exp),
    "ln(x)": (tf.math.log, lambda x: 1 / x),
}
x = tf.constant(2.0, dtype=tf.float64)
print("at x = 2        by rule   by nudge")
for name, (f, rule) in rules.items():
    print(f"{name:12s} {rule(x):10.5f} {slope_by_nudge(f, x, 1e-5):10.5f}")

chances = tf.fill((200,), 0.5)
print(f"200 chances of 0.5, multiplied: {tf.reduce_prod(chances):g}")
print(f"their logarithms, added up: {tf.reduce_sum(tf.math.log(chances)):.1f}")
# endregion


# %%
# region framework_slope
def gradient_by_nudge(f, point, eps=1e-5):
    slopes = []
    for i in range(len(point)):
        # Only input i moves, the others stay where they are.
        nudge = eps * tf.one_hot(i, len(point), dtype=point.dtype)
        slopes.append((f(point + nudge) - f(point - nudge)) / (2 * eps))
    return tf.stack(slopes)


# One input: the tape notes what you do with x, then works out the slope.
x = tf.Variable(2.0, dtype=tf.float64)
with tf.GradientTape() as tape:
    result = volume(x)
print(f"slope of the volume at 2: {tape.gradient(result, x):.6f}")

# Ten inputs: one call, ten slopes. Every knob of the game stands at 5.
knobs = tf.Variable(tf.fill((10,), tf.constant(5.0, dtype=tf.float64)))
with tf.GradientTape() as tape:
    result = loss(knobs)
gradient = tape.gradient(result, knobs)
measured = gradient_by_nudge(loss, tf.convert_to_tensor(knobs))
print("knob  framework  by nudge  so turn it")
for i, (exact, nudged) in enumerate(zip(gradient, measured), start=1):
    advice = "down" if exact > 0 else "up"
    print(f"{i:4d} {exact:10.4f} {nudged:9.4f}  {advice}")
# endregion


# %%
# region contours
def bowl(point):
    a, b = point
    return a**2 + a * b + 2 * b**2


here = tf.constant([2.0, 1.0], dtype=tf.float64)
slopes = gradient_by_nudge(bowl, here)
print(f"height {bowl(here):.0f}, gradient ({slopes[0]:.4f}, {slopes[1]:.4f})")

# Take a step of the same length in every direction, and see which one climbs most.
angles = tf.range(360, dtype=tf.float64) * np.pi / 180
steps = 0.01 * tf.stack([tf.cos(angles), tf.sin(angles)], axis=1)
climbs = tf.stack([bowl(here + step) - bowl(here) for step in steps])
arrow = tf.atan2(slopes[1], slopes[0]) * 180 / np.pi
print(f"the gradient points at {arrow:.0f} degrees")
best, worst = tf.argmax(climbs), tf.argmin(climbs)
print(f"the steepest climb is at {best} degrees: {climbs[best]:+.4f}")
print(f"the steepest fall is at {worst} degrees: {climbs[worst]:+.4f}")
print(f"at a right angle to the arrow, at 140 degrees: {climbs[140]:+.4f}")

draw_map(bowl, here, slopes)  # defined in the full file
# endregion


# %%
# region chain
def side_after(hours):
    return 0.5 * hours  # made up: the ice grows half a centimetre an hour


def grams(cubic_cm):
    return 0.9 * cubic_cm  # one cubic centimetre of ice weighs about 0.9 g


hours = tf.Variable(4.0, dtype=tf.float64)
side = side_after(hours)
links = [
    slope_by_nudge(side_after, hours, 1e-5),
    slope_by_nudge(volume, side, 1e-5),  # measured at 2 cm, not at 4 hours
    slope_by_nudge(grams, volume(side), 1e-5),
]
product = links[0] * links[1] * links[2]
whole = slope_by_nudge(lambda h: grams(volume(side_after(h))), hours, 1e-5)
print("slopes of the links:", " ".join(f"{link:.4f}" for link in links))
print(f"multiplied: {product:.4f}, whole chain nudged: {whole:.4f}")

with tf.GradientTape() as tape:
    weight = grams(volume(side_after(hours)))
per_hour = tape.gradient(weight, hours)
print(f"TensorFlow: {per_hour:.4f} grams per hour")
# endregion


# %%
# region checks
def agree(one, other, tolerance=1e-6):
    return abs(float(one) - float(other)) <= tolerance * abs(float(other))


assert off.shape == (1000, 10) and close == 0, "luck should not find ten knobs"
assert furthest > 1, "even the best guess should have a knob far off"
assert tf.reduce_all((gradient > 0) == (right < 5)), "a slope tells which way to turn"

for f, rule in rules.values():
    x = tf.Variable(2.0, dtype=tf.float64)
    with tf.GradientTape() as tape:
        result = f(x)
    slope, nudged = tape.gradient(result, x), slope_by_nudge(f, x, 1e-5)
    assert agree(slope, rule(x)) and agree(nudged, rule(x)), "three ways, one slope"

assert errors["float32"][7] > 1000 * min(errors["float32"]), "1e-8 is lost in float32"
assert errors["float32"][0] > 10 * min(errors["float32"]), "0.1 is too large"
assert min(errors["float64"]) < min(errors["float32"]) / 1000, "more digits help"
assert tf.reduce_prod(chances) == 0, "the product should be too small for float32"
assert tf.reduce_sum(tf.math.log(chances)) < -138, "logarithms keep the size"

assert agree(slopes[0], 5) and agree(slopes[1], 6), "slopes 2a + b and a + 4b"
assert abs(float(best) - arrow) < 2, "the gradient should be the steepest way up"
assert abs(climbs[140]) < climbs[best] / 50, "along the contour the height should stay"
assert agree(product, whole) and agree(per_hour, whole), "slopes multiply in a chain"
print("All checks passed.")
# endregion
