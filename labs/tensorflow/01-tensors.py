# %% [markdown]
# # Digits as tensors, and a bug that stays quiet
# You load real images as TensorFlow tensors, reshape and combine them, replace a loop
# with one matrix product, then meet a shape mistake that gives a wrong number and no
# error.

# %%
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hides start-up messages

# %%
# region data
import time

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_digits

plt.rcParams.update({"figure.figsize": (6.4, 4), "font.size": 12})

digits = load_digits()
images = tf.constant(digits.images, dtype=tf.float32)
labels = tf.constant(digits.target)

print("images:", images.shape, images.dtype)
print("labels:", labels.shape, labels.dtype)
smallest, largest = tf.reduce_min(images), tf.reduce_max(images)
print(f"pixel values from {smallest:.0f} to {largest:.0f}")
# endregion


# %%
# Drawing and timing helpers. The lesson page leaves them out: they teach no new idea.
def draw_digit(image, label):
    """One image, with the number that is stored for each pixel."""
    fig, ax = plt.subplots(figsize=(4.6, 4.8))
    ax.imshow(image, cmap="Greys", vmin=0, vmax=22)
    for row in range(8):
        for column in range(8):
            ax.text(column, row, f"{image[row, column]:.0f}", ha="center", va="center")
    ax.set(xticks=range(8), yticks=range(8), xlabel="axis 1: column")
    ax.set(ylabel="axis 0: row", title=f"This {label} is a table of 8 x 8 numbers")
    fig.set_label("A handwritten 0. Dark pixels hold numbers up to 15, empty ones 0.")
    plt.show()


def draw_photos(rows_of_photos):
    """Images 800 to 804 for each name, one row of the figure for each entry."""
    fig, axes = plt.subplots(len(rows_of_photos), 5, figsize=(6.4, 3.4))
    for line, (name, photos) in zip(axes, rows_of_photos.items(), strict=True):
        for ax, photo in zip(line, photos[800:805], strict=True):
            ax.imshow(photo, cmap="Greys", vmin=0, vmax=16)
            ax.set(xticks=[], yticks=[])
        line[0].set_title(name, loc="left")
    fig.set_label(
        "Swapping the axes gives five clear digits. Reshaping gives five "
        "patches of random grey."
    )
    fig.tight_layout()
    plt.show()


def timed(function, *arguments):
    """The answer, and the shortest of seven run times in milliseconds."""
    times = []
    for _ in range(7):
        start = time.perf_counter()
        answer = function(*arguments)
        times.append(1000 * (time.perf_counter() - start))
    return answer, min(times)


# %%
# region create
number = tf.constant(7.0)
row = tf.constant([1.0, 2.0, 3.0])
table = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
for name, x in (("number", number), ("row", row), ("table", table)):
    print(f"{name:6s} axes: {x.ndim}, shape: {tuple(x.shape)}")

# Every index uses up one axis, from the left. A colon keeps the whole axis.
print("one image:         ", tuple(images[0].shape))
print("one row of it:     ", tuple(images[0, 2].shape))
print("one pixel of it:   ", float(images[0, 2, 1]))
print("that pixel, always:", tuple(images[:, 2, 1].shape))

# The axis you name is the one that disappears.
print("sum over axis 0:", tf.reduce_sum(table, axis=0).numpy().tolist())
print("sum over axis 1:", tf.reduce_sum(table, axis=1).numpy().tolist())

try:
    row[0] = 9.0
except TypeError:
    print("a TensorFlow tensor cannot be changed in place")
row = tf.Variable(row)  # a Variable can
row[0].assign(9.0)
print("changed row:", row.numpy().tolist())

draw_digit(images[0], labels[0])  # defined in the full file
# endregion

# %%
# region reshape
x = tf.reshape(tf.range(12), (2, 6))
print("x, shape (2, 6):", x.numpy().tolist())
print("x reshaped to (6, 2):", tf.reshape(x, (6, 2)).numpy().tolist())
print("x transposed, (6, 2):", tf.transpose(x).numpy().tolist())

# A batch of images becomes a table with one image in each row.
rows = tf.reshape(images, (len(images), 64))  # -1 would work the 64 out for you
print("rows:", tuple(rows.shape))

# Some programs count the images on the last axis. Two ways to bring it to the front:
stack = tf.constant(np.stack(digits.images, axis=-1), dtype=tf.float32)
reshaped = tf.reshape(stack, (len(images), 8, 8))
swapped = tf.transpose(stack, (2, 0, 1))
print("stack:", tuple(stack.shape))
for name, result in (("reshaped", reshaped), ("swapped", swapped)):
    intact = np.sum(tf.reduce_all(result == images, axis=(1, 2)))
    print(f"{name}: {tuple(result.shape)}, {intact} of {len(images)} images intact")

draw_photos({"transpose: axes swapped": swapped, "reshape: scrambled": reshaped})
# endregion

# %%
# region broadcast
tens = tf.constant([[10], [20], [30]])
ones = tf.constant([1, 2, 3, 4])
print(f"{tuple(tens.shape)} + {tuple(ones.shape)} gives", tuple((tens + ones).shape))
print((tens + ones).numpy().tolist())

scaled = rows / 16  # one number is stretched over all the pixels
pixel_mean = tf.reduce_mean(rows, axis=0)  # the average image, one number per pixel
centred = rows - pixel_mean
print("rows - pixel_mean:", tuple(rows.shape), tuple(pixel_mean.shape), end=" ")
print("gives", tuple(centred.shape))

darkest = tf.reduce_max(rows, axis=1)  # one number for each image
try:
    rows / darkest
except tf.errors.InvalidArgumentError as error:
    print("rows / darkest:", error.message.split("}} ")[-1])
darkest = tf.reduce_max(rows, axis=1, keepdims=True)  # keeps the axis, with size 1
print("with keepdims:", tuple(rows.shape), tuple(darkest.shape), end=" ")
print("gives", tuple((rows / darkest).shape))
# endregion

# %%
# region matmul
# Four tiny pictures of three pixels, and two sets of three multipliers in columns.
X = tf.constant([[2.0, 0.0, 3.0], [1.0, 4.0, 1.0], [5.0, 0.0, 0.0], [0.0, 2.0, 2.0]])
W = tf.constant([[1.0, 1.0], [1.0, 0.0], [1.0, -1.0]])
by_hand, built_in = tf.reduce_sum(X[0] * W[:, 1]), tf.tensordot(X[0], W[:, 1], 1)
print("one dot product:", float(by_hand), "or", float(built_in))
print("X @ W:", tuple(X.shape), "@", tuple(W.shape), "gives", tuple((X @ W).shape))
print((X @ W).numpy().tolist())

# The same for real images. Column 0 adds up the ink. Column 1 is the upper half of the
# picture minus the lower half.
upper_minus_lower = tf.concat([tf.ones(32), -tf.ones(32)], axis=0)
W = tf.stack([tf.ones(64), upper_minus_lower], axis=1)


def scores_with_loops(rows, W):
    scores = []
    for pixels in rows:
        for j in range(W.shape[1]):
            scores.append(tf.reduce_sum(pixels * W[:, j]))
    return tf.reshape(scores, (len(rows), W.shape[1]))


slow, slow_ms = timed(scores_with_loops, rows, W)  # defined in the full file
scores, fast_ms = timed(tf.matmul, rows, W)
same = bool(tf.reduce_all(slow == scores))
print("scores:", tuple(scores.shape), "same as the loops:", same)
print(f"loops {slow_ms:.2f} ms, matrix product {fast_ms:.2f} ms")

for digit in (6, 9, 0):
    balance = tf.boolean_mask(scores, labels == digit)[:, 1]
    share = tf.reduce_mean(tf.cast(balance > 0, tf.float32))
    average = tf.reduce_mean(balance)
    print(f"digit {digit}: average {average:6.1f}, above 0 in {share:.0%}")
# endregion

# %%
# region dtypes
halves = np.array([0.5, 1.5])
print("NumPy:", halves.dtype, "| from NumPy:", tf.constant(halves).dtype.name)
print("from a Python list:", tf.constant([0.5, 1.5]).dtype.name)

rows64 = tf.cast(rows, tf.float64)
size64, size32 = rows64.numpy().nbytes, rows.numpy().nbytes
print(f"all images: {size64} bytes as float64, {size32} as float32")
third32, third64 = tf.constant(1.0) / 3, tf.constant(1.0, dtype=tf.float64) / 3
print(f"a third: {third32:.12f} and {third64:.12f}")

try:
    rows64 @ tf.ones((64, 1))
except tf.errors.InvalidArgumentError as error:
    print("float64 @ float32:", error.message.split("}} ")[-1])
print("after converting:", (tf.cast(rows64, tf.float32) @ tf.ones((64, 1))).dtype.name)

# Photos are often stored as uint8: whole numbers from 0 to 255, and nothing above.
print("250 + 10 as uint8:", int((tf.constant([250], dtype=tf.uint8) + 10)[0]))
# endregion

# %%
# region silent_bug
ink = tf.reduce_sum(rows, axis=1)  # the right answers, one for each image
multipliers = tf.ones(64)  # with these, every score should equal the ink


def error_with_a_loop(rows, multipliers, target):
    total = 0.0
    for pixels, answer in zip(rows, target, strict=True):
        total += (tf.reduce_sum(pixels * multipliers) - answer) ** 2
    return total / len(rows)


def error_in_one_line(rows, multipliers, target):
    return tf.reduce_mean((rows @ tf.reshape(multipliers, (64, 1)) - target) ** 2)


for function in (error_with_a_loop, error_in_one_line):
    answer, ms = timed(function, rows, multipliers, ink)
    print(f"{function.__name__}: {answer:.1f} in {ms:.2f} ms")

pred = rows @ tf.reshape(multipliers, (64, 1))
print("shapes:", tuple(pred.shape), "-", tuple(ink.shape), end=" ")
print("gives", tuple((pred - ink).shape))
lazy = tf.fill((len(rows), 1), tf.reduce_mean(ink))  # the same score for every image
print(f"score the average every time: {tf.reduce_mean((lazy - ink) ** 2):.1f}")


def mean_squared_error(pred, target):
    if pred.shape != target.shape:
        shapes = f"{tuple(pred.shape)} and {tuple(target.shape)}"
        raise ValueError(f"pred and target have different shapes: {shapes}")
    return tf.reduce_mean((pred - target) ** 2)


try:
    mean_squared_error(pred, ink)
except ValueError as error:
    print("guarded:", error)
right, right_ms = timed(
    lambda: mean_squared_error(tf.linalg.matvec(rows, multipliers), ink)
)
print(f"repaired: {right:.1f} in {right_ms:.2f} ms")
print(f"the average every time, repaired: {mean_squared_error(lazy[:, 0], ink):.1f}")
# endregion

# %%
# region checks
buggy = error_in_one_line(rows, multipliers, ink)
right = mean_squared_error(tf.linalg.matvec(rows, multipliers), ink)
assert same, "loops and matrix product should agree"
assert error_with_a_loop(rows, multipliers, ink) == 0, "the loop should find no error"
assert buggy > 100, "the quiet bug should give a perfect prediction a large error"
assert tf.reduce_mean((lazy - ink) ** 2) < buggy, (
    "the bug should prefer the lazy answer"
)
assert right == 0, "repaired, the error is 0"
assert mean_squared_error(lazy[:, 0], ink) > 100, "repaired, the lazy answer loses"
assert tf.reduce_all(swapped == images), "swapping axes should keep every image"
survivors = tf.reduce_all(reshaped == images, axis=(1, 2))
assert not tf.reduce_any(survivors), "reshape should scramble every image"
assert np.allclose(tf.reduce_mean(centred, axis=0), 0, atol=1e-4)
assert size32 * 2 == size64, "float32 needs half the memory"
print("All checks passed.")
# endregion
