# %% [markdown]
# # Three routes to the same gradient
# You find the slopes of a small network by nudging, by a backward pass that you write
# yourself, and with TensorFlow. Then you train with your own version.

# %%
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hides start-up messages

# %%
# region one_weight
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_digits, make_moons

rng = np.random.default_rng(7)

# A walk of 2 km took 24 minutes. The model has one weight in each of its two layers.
x, y = 2.0, 24.0
w1, w2 = 5.0, 2.0

z1 = w1 * x  # forward: keep every value on the way
a1 = max(z1, 0.0)
pred = w2 * a1
miss = pred - y
print(f"forward:  z1 {z1:.0f}, a1 {a1:.0f}, pred {pred:.0f}, loss {miss**2:.0f}")

grad_pred = 2 * miss  # backward: one local slope at a time, starting at the loss
grad_w2 = grad_pred * a1
grad_a1 = grad_pred * w2
grad_z1 = grad_a1 * (1.0 if z1 > 0 else 0.0)
grad_w1 = grad_z1 * x
print(f"backward: pred {grad_pred:.0f}, a1 {grad_a1:.0f}, z1 {grad_z1:.0f}")


def walk_loss(weights):
    w1, w2 = tf.unstack(weights)
    return (w2 * tf.nn.relu(w1 * x) - y) ** 2


weights = tf.Variable([w1, w2], dtype=tf.float64)
with tf.GradientTape() as tape:
    loss = walk_loss(weights)
slopes = tape.gradient(loss, weights)

eps = 1e-5
print("      by hand  by nudge  TensorFlow")
for i, by_hand in enumerate((grad_w1, grad_w2)):
    nudge = eps * tf.one_hot(i, 2, dtype=tf.float64)
    slope = (walk_loss(weights + nudge) - walk_loss(weights - nudge)) / (2 * eps)
    print(f"w{i + 1} {by_hand:10.4f}{slope:10.4f}{slopes[i]:12.4f}")
# endregion

# %%
# region branches_add
# The same hidden value now feeds two units, and both of them reach the prediction.
to_first, to_second = 3.0, -1.0


def branch_loss(a1):
    return (to_first * a1 + to_second * a1 - y) ** 2


grad_pred = 2 * (to_first * a1 + to_second * a1 - y)
first, second = grad_pred * to_first, grad_pred * to_second
nudged = (branch_loss(a1 + eps) - branch_loss(a1 - eps)) / (2 * eps)

a1_tensor = tf.Variable(a1, dtype=tf.float64)
with tf.GradientTape() as tape:
    loss = branch_loss(a1_tensor)
theirs_a1 = tape.gradient(loss, a1_tensor)
print(f"through the first unit {first:.0f}, through the second {second:+.0f}")
print(f"added {first + second:.4f}, by nudge {nudged:.4f}, ", end="")
print(f"TensorFlow {theirs_a1:.4f}")
# endregion

# %%
# region one_neuron
# Four walks, made up. Columns: distance in km, and climb in hundreds of metres.
X_walks = tf.constant([[1, 2], [2, 0], [3, 1], [1, 0]], dtype=tf.float64)
y_walks = tf.constant([18, 24, 42, 12], dtype=tf.float64)
w = tf.Variable([10.0, 4.0], dtype=tf.float64)
b = tf.Variable(2.0, dtype=tf.float64)

with tf.GradientTape() as tape:
    pred = tf.linalg.matvec(X_walks, w) + b
    loss = tf.reduce_mean((pred - y_walks) ** 2)
their_w, their_b = tape.gradient(loss, [w, b])

grad_pred = 2 * (pred - y_walks) / len(y_walks)  # one slope for each walk
print("what each walk says about the two weights:")
print((X_walks * grad_pred[:, None]).numpy())
# The same products, already added up.
grad_w = tf.linalg.matvec(X_walks, grad_pred, transpose_a=True)
grad_b = tf.reduce_sum(grad_pred)
print("by hand:   ", grad_w.numpy(), grad_b.numpy())
print("TensorFlow:", their_w.numpy(), their_b.numpy())
# endregion


# %%
# region two_layers
def forward(params, X):
    W1, b1, W2, b2 = params
    z1 = X @ W1 + b1
    a1 = tf.nn.relu(z1)
    scores = a1 @ W2 + b2
    return z1, a1, scores


def relu_slope(z):
    return tf.cast(z > 0, z.dtype)  # 1 where the unit is on, 0 where it is off


def backward(params, X, y, bend_slope=relu_slope):
    W1, b1, W2, b2 = params
    z1, a1, scores = forward(params, X)
    truth = tf.one_hot(y, scores.shape[1], dtype=scores.dtype)
    grad_scores = (tf.nn.softmax(scores) - truth) / len(y)  # from lesson 5

    grad_W2 = tf.transpose(a1) @ grad_scores
    grad_b2 = tf.reduce_sum(grad_scores, axis=0)
    grad_a1 = grad_scores @ tf.transpose(W2)  # adds the paths through all outputs
    grad_z1 = grad_a1 * bend_slope(z1)  # pass the blame on, or block it
    grad_W1 = tf.transpose(X) @ grad_z1
    grad_b1 = tf.reduce_sum(grad_z1, axis=0)
    return [grad_W1, grad_b1, grad_W2, grad_b2]


def start_params(sizes, spread):
    d, width, classes = sizes
    W1, W2 = rng.normal(0, spread, (d, width)), rng.normal(0, spread, (width, classes))
    tables = (W1, np.zeros(width), W2, np.zeros(classes))
    return [tf.constant(table) for table in tables]  # float64, as NumPy made them


digits = load_digits()
rows = rng.permutation(len(digits.data))[:20]  # 20 images: no other size here is 20
X_digits = tf.constant(digits.data[rows] / 16)
y_digits = tf.constant(digits.target[rows])

params = start_params((64, 32, 10), spread=0.2)
grads = backward(params, X_digits, y_digits)
names = ("W1", "b1", "W2", "b2")
for name, w, grad in zip(names, params, grads):
    print(f"{name}: shape {tuple(w.shape)}, its gradient {tuple(grad.shape)}")
z1, a1, scores = forward(params, X_digits)
print("parameters:", sum(w.numpy().size for w in params))
print(f"hidden units that block the blame: {np.mean(z1 <= 0):.0%}")
# endregion


# %%
# region framework_agrees
def loss_of(params, X, y):
    scores = forward(params, X)[-1]
    losses = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y, logits=scores)
    return tf.reduce_mean(losses)


def framework_grads(params, X, y):
    with tf.GradientTape() as tape:
        tape.watch(params)  # they are constants, so the tape has to be told
        loss = loss_of(params, X, y)
    return tape.gradient(loss, params)


theirs = framework_grads(params, X_digits, y_digits)
print(f"loss {loss_of(params, X_digits, y_digits):.3f}, largest slope and largest gap")
gaps = []
for name, ours, exact in zip(names, grads, theirs):
    gaps.append(np.abs(ours - exact).max())
    print(f"{name}: {np.abs(exact).max():.4f}  {gaps[-1]:.0e}")
# endregion


# %%
# region nudge_check
def nudge_grads(params, X, y, eps=1e-5):
    grads, passes = [], 0
    for k, w in enumerate(params):
        grad = np.zeros(w.shape)
        for place in np.ndindex(*w.shape):
            losses = []
            for nudge in (eps, -eps):
                moved = w.numpy().copy()  # a tensor cannot be changed in place
                moved[place] += nudge
                losses.append(loss_of([*params[:k], moved, *params[k + 1 :]], X, y))
                passes += 1
            grad[place] = (losses[0] - losses[1]) / (2 * eps)
        grads.append(grad)
    return grads, passes


def largest_error(ours, measured):
    """The largest relative error of any slope, as in the checker of lesson 2."""
    size = np.maximum(np.maximum(np.abs(ours), np.abs(measured)), 1e-6)
    return (np.abs(ours - measured) / size).max()


measured, passes = nudge_grads(params, X_digits, y_digits)
broken = backward(params, X_digits, y_digits, bend_slope=tf.ones_like)
print(f"{passes:,} forward passes. Largest relative error:")
print("      ours  without the ReLU slope")
errors, broken_errors = [], []
for name, ours, wrong, by_nudge in zip(names, grads, broken, measured):
    errors.append(largest_error(ours, by_nudge))
    broken_errors.append(largest_error(wrong, by_nudge))
    print(f"{name}  {errors[-1]:.0e}  {broken_errors[-1]:.0e}")
# endregion

# %%
# region cost
print("   network  parameters  passes to nudge  work of one backward pass")
ratios = []
for d, width, classes in ((64, 32, 10), (64, 256, 10), (64, 2048, 10)):
    count = (d + 1) * width + (width + 1) * classes
    # Multiplications for one row, in the matrix products alone.
    first_layer, second_layer = d * width, width * classes
    ratios.append((first_layer + 2 * second_layer) / (first_layer + second_layer))
    name = f"{d}-{width}-{classes}"
    work = f"{ratios[-1]:.2f} forward passes"
    print(f"{name:>10}  {count:10,}  {2 * count:15,}  {work}")
# endregion

# %%
# Drawing helper. The lesson page leaves it out: it teaches no new idea.
RED, BLUE = "#bd3216", "#0b5f8f"
plt.rcParams.update({"figure.figsize": (6.4, 4), "font.size": 12})


def draw_losses(right, wrong):
    fig, ax = plt.subplots()
    ax.plot(right, color=BLUE, linewidth=2)
    ax.plot(wrong, color=RED, linewidth=2)
    ax.annotate("ReLU slope forgotten", (45, wrong[45] + 0.05), color=RED)
    ax.annotate("correct backward pass", (45, right[45] + 0.03), color=BLUE)
    ax.set(xlabel="passes over the data", ylabel="loss on the training points")
    ax.set(ylim=(0, max(right[0], wrong[0]) * 1.05))
    ax.set_title("Both losses fall, and one backward pass is wrong")
    fig.set_label(
        "Both curves drop fast at first. Then the correct one sinks close to 0, and "
        "the one with the mistake stays far above it."
    )
    plt.show()


# %%
# region train_by_hand
X, y = make_moons(1000, noise=0.2, random_state=7)
X, y = tf.constant(X), tf.constant(y)
X_train, y_train, X_held, y_held = X[:500], y[:500], X[500:], y[500:]


def train(params, bend_slope, rate=0.3, size=32, epochs=100):
    order = np.random.default_rng(7)  # the same batches for both runs
    losses = [float(loss_of(params, X_train, y_train))]
    for epoch in range(epochs):
        shuffled = order.permutation(len(y_train))
        for first_row in range(0, len(y_train), size):
            rows = shuffled[first_row : first_row + size]
            X_batch, y_batch = tf.gather(X_train, rows), tf.gather(y_train, rows)
            grads = backward(params, X_batch, y_batch, bend_slope)
            params = [w - rate * grad for w, grad in zip(params, grads)]
        losses.append(float(loss_of(params, X_train, y_train)))
    return params, losses


start = start_params((2, 16, 2), spread=1.0)
curves, scores = {}, {}
for name, slope in (("correct", relu_slope), ("ReLU forgotten", tf.ones_like)):
    end, curves[name] = train(start, slope)
    choices = forward(end, X_held)[-1].numpy().argmax(axis=1)
    scores[name] = np.mean(choices == y_held)
    print(f"{name:14s} loss {curves[name][0]:.3f} -> {curves[name][-1]:.3f}, ", end="")
    print(f"held-out accuracy {scores[name]:.2f}")

draw_losses(curves["correct"], curves["ReLU forgotten"])  # defined in the full file
# endregion

# %%
# region checks
assert (grad_w1, grad_w2) == (-32, -80), "the sum by hand should give -32 and -80"
assert np.allclose(slopes, (grad_w1, grad_w2)), "TensorFlow should agree"
assert np.isclose(first + second, nudged), "paths that meet should be added"
assert np.isclose(float(theirs_a1), nudged), "and TensorFlow should add them too"
assert np.allclose(grad_w, [-10, -1]) and grad_b == -3, "one neuron is wrong"
assert max(gaps) < 1e-12, "our backward pass should match the framework in float64"
assert max(errors) < 1e-3, "and it should match the nudges"
assert max(broken_errors[:2]) > 0.5, "the check should catch the forgotten slope"
assert passes == 4820, "two forward passes for each of the 2,410 parameters"
assert max(ratios) < 2, "a backward pass should cost less than two forward passes"
assert curves["correct"][-1] < 0.15, "the hand-written version should learn the moons"
assert curves["ReLU forgotten"][-1] < curves["ReLU forgotten"][0] / 2, "it still falls"
assert curves["ReLU forgotten"][-1] > 2 * curves["correct"][-1], "but it ends higher"
assert scores["correct"] > scores["ReLU forgotten"] + 0.02, "and it scores lower"
print("All checks passed.")
# endregion
