# %% [markdown]
# # One explicit loop, three matching results
# You train the digit network of lesson 7 without writing a backward pass. Every step
# of the loop is visible, and the losses match a version written in NumPy.

# %%
# region data
import tempfile
from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_digits

digits = load_digits()
rng = np.random.default_rng(8)
order = rng.permutation(len(digits.target))
X = digits.data[order].astype("float32") / 16  # ink: 0 is white, 1 is black
y = digits.target[order]
X_train, y_train, X_held, y_held = X[:1257], y[:1257], X[1257:], y[1257:]


def first_table(d, width):
    return rng.normal(0, 0.2, (d, width)).astype("float32")


# Made once, so that every version of the network can start in the same place.
start = [
    (first_table(64, 32), np.zeros(32, "float32")),  # W1 and b1
    (first_table(32, 10), np.zeros(10, "float32")),  # W2 and b2
]
print(f"{len(X_train)} pictures to train on, {len(X_held)} held out")
# endregion

# %%
# region batches
examples = tf.data.Dataset.from_tensor_slices((X_train, y_train))


def shuffled_batches():
    mixed = examples.shuffle(len(X_train), seed=8)  # every call repeats the same orders
    return mixed.batch(32).prefetch(tf.data.AUTOTUNE)  # the next one waits, ready


batches = shuffled_batches()  # a new order each time you loop over it
sizes = [len(y_batch) for X_batch, y_batch in batches]
print(
    f"{len(batches)} batches: {sizes.count(32)} of 32 rows, the last one of {sizes[-1]}"
)


def read_digit(path):
    """Opens one picture, at the moment when the pipeline asks for it."""
    pixels = tf.io.decode_png(tf.io.read_file(path), channels=1)
    label = tf.strings.to_number(tf.strings.substr(path, -5, 1), tf.int64)  # 0003_7.png
    return tf.reshape(tf.cast(pixels, tf.float32) / 255, [64]), label


folder = Path(tempfile.mkdtemp())
for i in range(20):
    pixels = np.rint(X_train[i].reshape(8, 8, 1) * 255).astype("uint8")
    path = folder / f"{i:04d}_{y_train[i]}.png"
    tf.io.write_file(str(path), tf.io.encode_png(pixels))

paths = sorted(str(path) for path in folder.glob("*.png"))
files = tf.data.Dataset.from_tensor_slices(paths).map(read_digit)
X_files, y_files = next(iter(files.batch(8)))
gap_files = np.abs(X_files - X_train[:8]).max()
labels = y_files.numpy().tolist()
print(f"{len(files)} files, first batch {tuple(X_files.shape)}, labels {labels}")
print(f"largest difference from the original pixels: {gap_files:.4f}")
# endregion


# %%
# region module
class DigitNet(keras.Model):
    def __init__(self):
        super().__init__()  # lets the model notice the layers below
        self.hidden = keras.layers.Dense(32, activation="relu", name="hidden")
        self.out = keras.layers.Dense(10, name="out")

    def call(self, X):
        return self.out(self.hidden(X))  # raw scores


def fresh_model():
    """A new DigitNet with the first weights from NumPy."""
    model = DigitNet()
    model(X_train[:1])  # Keras creates the weights when it sees its first input
    for layer, (W, b) in zip((model.hidden, model.out), start):
        layer.set_weights([W, b])  # Dense stores (in, out), like NumPy here
    return model


model = fresh_model()
for w in model.trainable_variables:
    print(f"{w.path.split('/', 1)[1]:14s} {tuple(w.shape)}")
print("parameters:", model.count_params())
# endregion

# %%
# region train_step
loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)


def train_step(model, optimiser, X_batch, y_batch):
    with tf.GradientTape() as tape:  # 1. a new, empty tape: nothing to clear
        scores = model(X_batch)  # 2. predict, while the tape records
        loss = loss_fn(y_batch, scores)  # 3. measure. Keras wants the target first
    grads = tape.gradient(loss, model.trainable_variables)  # 4. walk back
    optimiser.apply_gradients(zip(grads, model.trainable_variables))  # 5. move
    return loss


optimiser = keras.optimizers.SGD(learning_rate=0.1)
X_batch, y_batch = tf.constant(X_train[:32]), tf.constant(y_train[:32])
before = model.hidden.kernel.numpy()

print(f"a clueless model scores about ln(10) = {np.log(10):.3f}")
for step in range(1, 4):
    if step == 1:
        with tf.GradientTape() as tape:  # measured apart, for the comparison below
            first_loss = loss_fn(y_batch, model(X_batch))
        by_hand = -0.1 * tape.gradient(first_loss, model.hidden.kernel).numpy()
    loss = train_step(model, optimiser, X_batch, y_batch)
    print(f"step {step}: loss {loss:.3f}")
    if step == 1:
        change = model.hidden.kernel.numpy() - before
        gap_step = np.abs(change - by_hand).max()
        changed = np.sum(change != 0)
blank = np.sum(np.all(X_batch == 0, axis=0))
print(f"step 1 was -0.1 x gradient, within {gap_step:.0e}")
print(f"it moved {changed:,} of the {change.size:,} weights of the first layer")
print(f"pixels that are blank in all 32 pictures: {blank}")

try:
    tape.gradient(first_loss, model.hidden.kernel)  # the tape is empty after one use
except RuntimeError as error:
    second_call = str(error).split(" (")[0]
    print("gradient again:", second_call)
# endregion


# %%
# region train
def train(model, batches, epochs, step_fn=train_step, rate=0.1):
    optimiser = keras.optimizers.SGD(learning_rate=rate)
    optimiser.build(model.trainable_variables)
    fast_step = tf.function(step_fn)  # traces the Python once for each new shape
    losses = []
    for epoch in range(epochs):
        for X_batch, y_batch in batches:
            losses.append(fast_step(model, optimiser, X_batch, y_batch).numpy())
    traces.append(fast_step.experimental_get_tracing_count())
    return losses


traces = []
whole = examples.batch(len(X_train))  # one batch with every row
model = fresh_model()


def loss_over_all_rows(model):
    return float(loss_fn(y_train, model(X_train)))  # no tape, so nothing is recorded


print(
    f"five passes over the data   steps   loss at first {loss_over_all_rows(model):.2f}"
)
after = {}
for name, feed in (("one batch with every row", whole), ("batches of 32", batches)):
    model = fresh_model()
    losses = train(model, feed, epochs=5)
    after[name] = loss_over_all_rows(model)
    print(f"{name:27s} {len(losses):5d}   loss at the end {after[name]:.2f}")
print("times that the Python code of the step was traced:", *traces)
print("the weights are on", model.hidden.kernel.value.device.split("/")[-1])
# endregion


# %%
# region matches_numpy
def numpy_step(params, X, y, rate=0.1):
    """Lesson 7 in one function: forward, backward by hand, and the update."""
    W1, b1, W2, b2 = params
    z1 = X @ W1 + b1
    a1 = np.maximum(z1, 0)
    scores = a1 @ W2 + b2
    powers = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs = powers / powers.sum(axis=1, keepdims=True)
    rows = np.arange(len(y))
    loss = -np.log(probs[rows, y]).mean()

    grad_scores = probs.copy()
    grad_scores[rows, y] -= 1
    grad_scores /= len(y)
    grad_z1 = (grad_scores @ W2.T) * (z1 > 0)
    grads = X.T @ grad_z1, grad_z1.sum(0), a1.T @ grad_scores, grad_scores.sum(0)
    return [w - rate * grad for w, grad in zip(params, grads)], loss


cuts = range(32, 1257, 32)
pieces = [rows for _ in range(3) for rows in np.split(rng.permutation(1257), cuts)]
params = [w for pair in start for w in pair]
same = fresh_model()
optimiser = keras.optimizers.SGD(learning_rate=0.1)
gaps = []
print("step    NumPy  TensorFlow")
for step, rows in enumerate(pieces[:100], start=1):
    X_batch, y_batch = X_train[rows], y_train[rows]
    params, by_hand = numpy_step(params, X_batch, y_batch)
    ours = train_step(same, optimiser, tf.constant(X_batch), tf.constant(y_batch))
    gaps.append(abs(float(ours) - by_hand))
    if step in (1, 2, 10, 100):
        print(f"{step:4d} {by_hand:8.5f} {ours:8.5f}")
print(f"largest gap in 100 steps: {max(gaps):.0e}")
# endregion

# %%
# Drawing helper. The lesson page leaves it out: it teaches no new idea.
RED, BLUE = "#bd3216", "#0b5f8f"
plt.rcParams.update({"figure.figsize": (6.4, 4), "font.size": 12})


def draw_losses(cleared, piled):
    fig, ax = plt.subplots()
    ax.plot(range(1, len(piled) + 1), piled, color=RED, linewidth=1.5)
    ax.plot(range(1, len(cleared) + 1), cleared, color=BLUE, linewidth=2)
    ax.set(xlabel="step", ylabel="loss of the batch", ylim=(0, 6))
    ax.set_title("Without clearing, the loss soon jumps up")
    arrow = {"arrowstyle": "-", "color": "#46554d"}
    note = {"textcoords": "data", "arrowprops": arrow}
    peak = int(np.argmax(np.array(piled) > 4))
    ax.annotate("never cleared", (peak + 1, piled[peak]), (62, 5.2), color=RED, **note)
    ax.annotate("cleared each time", (12, cleared[11]), (12, 3.3), color=BLUE, **note)
    fig.set_label(
        "One line sinks steadily. The other falls faster at first, then "
        "jumps up again and again. The chart ends at a loss of 6."
    )
    plt.show()


# %%
# region stale_gradients
w = tf.Variable(3.0)
pile = tf.Variable(0.0)
seen = []
for time in range(3):
    with tf.GradientTape() as tape:
        loss = w**2
    pile.assign_add(tape.gradient(loss, w))  # the slope of w * w is 2w, so 6
    seen.append(float(pile))
pile.assign(0.0)
with tf.GradientTape() as tape:
    loss = w**2
pile.assign_add(tape.gradient(loss, w))
print("the slope is 6, and the pile says", *seen, "| after clearing:", float(pile))


# A tape forgets by itself, so this step has to pile up its gradients on purpose.
def make_careless_step(model):
    piles = [tf.Variable(tf.zeros(w.shape)) for w in model.trainable_variables]

    def careless_step(model, optimiser, X_batch, y_batch):
        with tf.GradientTape() as tape:
            loss = loss_fn(y_batch, model(X_batch))
        grads = tape.gradient(loss, model.trainable_variables)
        for pile, grad in zip(piles, grads):
            pile.assign_add(grad)  # adds to everything that the pile still holds
        optimiser.apply_gradients(zip(piles, model.trainable_variables))
        return loss

    return careless_step


losses_cleared = train(fresh_model(), shuffled_batches(), epochs=5)
piled_model = fresh_model()  # the same start and the same batches
careless_step = make_careless_step(piled_model)
losses_piled = train(piled_model, shuffled_batches(), epochs=5, step_fn=careless_step)
for name, record in (("cleared", losses_cleared), ("never cleared", losses_piled)):
    last = np.mean(record[-10:])
    print(f"{name:14s} lowest loss {min(record):.2f}, last ten steps {last:.2f}")
draw_losses(losses_cleared, losses_piled)  # defined in the full file
# endregion


# %%
# region evaluate
def evaluate(model, batches):
    total, right, rows = 0.0, 0, 0
    for X_batch, y_batch in batches:  # no tape, so nothing is recorded
        # Some layers of later lessons behave differently when training is False.
        scores = model(X_batch, training=False)
        total += float(loss_fn(y_batch, scores)) * len(y_batch)  # undo the average
        right += np.sum(np.argmax(scores, axis=1) == y_batch)
        rows += len(y_batch)
    return total / rows, right / rows


held = tf.data.Dataset.from_tensor_slices((X_held, y_held))
held_batches = held.batch(32)
before = model.get_weights()
loss_held, score_held = evaluate(model, held_batches)
_, score_piled = evaluate(piled_model, held_batches)
moved = sum(np.sum(w != old) for w, old in zip(model.get_weights(), before))

at_once, _ = evaluate(model, held.batch(len(X_held)))
print(f"held-out loss {loss_held:.4f} in batches, {at_once:.4f} with all rows at once")
print(f"held-out accuracy {score_held:.2f}, never cleared {score_piled:.2f}")
print("weights that moved during evaluation:", moved)


class DeeperNet(DigitNet):  # the change request: one more layer
    def __init__(self):
        super().__init__()
        self.middle = keras.layers.Dense(32, activation="relu", name="middle")

    def call(self, X):
        return self.out(self.middle(self.hidden(X)))


keras.utils.set_random_seed(8)
deeper = DeeperNet()
deeper(X_train[:1])
train(deeper, shuffled_batches(), epochs=20)  # the same loop, not one line changed
_, score_deeper = evaluate(deeper, held_batches)
print(f"one more layer, 20 epochs: held-out accuracy {score_deeper:.2f}")
# endregion

# %%
# region save_load
path = folder / "digits.weights.h5"  # Keras wants this ending
model.save_weights(path)  # names and numbers, not your Python class

restored = DigitNet()
wanted = model(X_held).numpy()
before_loading = restored(X_held).numpy()  # creates new random weights
print("same scores before loading:", np.array_equal(before_loading, wanted))
restored.load_weights(path)
exact = np.array_equal(restored(X_held), wanted)
print("same scores after loading: ", exact)
print("in the file:", *(w.path.split("/", 1)[1] for w in model.weights))
# endregion

# %%
# region checks
assert sizes == [32] * 39 + [9], "1,257 rows should give 39 full batches and one of 9"
assert gap_files < 0.003, "8-bit files should keep the pixels within half a level"
assert np.array_equal(y_files, y_train[:8]), "each file should keep its own label"
assert gap_step < 1e-6, "SGD should take the step from lesson 4"
assert blank * 32 <= change.size - changed < 1000, "a blank pixel moves no weight"
assert moved == 0, "evaluation should not touch the weights"
assert "one set of gradients" in second_call, "the tape should be empty after one use"
assert max(gaps) < 1e-4, "both versions should follow the same losses"
assert seen == [6, 12, 18] and pile == 6, "gradients should add up until cleared"
assert abs(loss_held - at_once) < 1e-4, "a short last batch should not change the loss"
assert exact, "a reloaded model should give the very same scores"
assert after["batches of 32"] < after["one batch with every row"] / 2, "more steps win"
assert traces[:2] == [1, 2], "one trace for each shape of batch"
assert score_held > 0.8, "five epochs should read most digits"
assert score_piled < score_held - 0.1, "old gradients should leave a worse model"
assert score_deeper > 0.8, "one more layer should train with the same loop"
print("All checks passed.")
# endregion
