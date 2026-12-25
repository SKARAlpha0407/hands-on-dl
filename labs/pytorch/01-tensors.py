# %% [markdown]
# # Digits as tensors, and a bug that stays quiet
# You load real images as PyTorch tensors, reshape and combine them, replace a loop with
# one matrix product, then meet a shape mistake that gives a wrong number and no error.

# %%
# region data
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import load_digits

plt.rcParams.update({"figure.figsize": (6.4, 4), "font.size": 12})

digits = load_digits()
images = torch.tensor(digits.images, dtype=torch.float32)
labels = torch.tensor(digits.target)

print("images:", images.shape, images.dtype)
print("labels:", labels.shape, labels.dtype)
print(f"pixel values from {images.min():.0f} to {images.max():.0f}")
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
number = torch.tensor(7.0)
row = torch.tensor([1.0, 2.0, 3.0])
table = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
for name, x in (("number", number), ("row", row), ("table", table)):
    print(f"{name:6s} axes: {x.ndim}, shape: {tuple(x.shape)}")

# Every index uses up one axis, from the left. A colon keeps the whole axis.
print("one image:         ", tuple(images[0].shape))
print("one row of it:     ", tuple(images[0, 2].shape))
print("one pixel of it:   ", images[0, 2, 1].item())
print("that pixel, always:", tuple(images[:, 2, 1].shape))

# The axis you name is the one that disappears.
print("sum over axis 0:", table.sum(dim=0).tolist())
print("sum over axis 1:", table.sum(dim=1).tolist())

row[0] = 9.0  # a PyTorch tensor can be changed in place
print("changed row:", row.tolist())

draw_digit(images[0], labels[0])  # defined in the full file
# endregion

# %%
# region reshape
x = torch.arange(12).reshape(2, 6)
print("x, shape (2, 6):", x.tolist())
print("x reshaped to (6, 2):", x.reshape(6, 2).tolist())
print("x transposed, (6, 2):", x.T.tolist())

# A batch of images becomes a table with one image in each row.
rows = images.reshape(len(images), 64)  # -1 instead of 64 would work it out for you
print("rows:", tuple(rows.shape))

# Some programs count the images on the last axis. Two ways to bring it to the front:
stack = torch.tensor(np.stack(digits.images, axis=-1), dtype=torch.float32)
reshaped = stack.reshape(len(images), 8, 8)
swapped = stack.permute(2, 0, 1)
print("stack:", tuple(stack.shape))
for name, result in (("reshaped", reshaped), ("swapped", swapped)):
    intact = (result == images).all(dim=(1, 2)).sum().item()
    print(f"{name}: {tuple(result.shape)}, {intact} of {len(images)} images intact")

draw_photos({"permute: axes swapped": swapped, "reshape: scrambled": reshaped})
# endregion

# %%
# region broadcast
tens = torch.tensor([[10], [20], [30]])
ones = torch.tensor([1, 2, 3, 4])
print(f"{tuple(tens.shape)} + {tuple(ones.shape)} gives", tuple((tens + ones).shape))
print((tens + ones).tolist())

scaled = rows / 16  # one number is stretched over all the pixels
pixel_mean = rows.mean(dim=0)  # the average image, one number for each pixel
centred = rows - pixel_mean
print("rows - pixel_mean:", tuple(rows.shape), tuple(pixel_mean.shape), end=" ")
print("gives", tuple(centred.shape))

darkest = rows.amax(dim=1)  # one number for each image
try:
    rows / darkest
except RuntimeError as error:
    print("rows / darkest:", error)
darkest = rows.amax(dim=1, keepdim=True)  # keeps the axis, with size 1
print("with keepdim:", tuple(rows.shape), tuple(darkest.shape), end=" ")
print("gives", tuple((rows / darkest).shape))
# endregion

# %%
# region matmul
# Four tiny pictures of three pixels, and two sets of three multipliers in columns.
X = torch.tensor([[2.0, 0.0, 3.0], [1.0, 4.0, 1.0], [5.0, 0.0, 0.0], [0.0, 2.0, 2.0]])
W = torch.tensor([[1.0, 1.0], [1.0, 0.0], [1.0, -1.0]])
print("one dot product:", (X[0] * W[:, 1]).sum().item(), "or", (X[0] @ W[:, 1]).item())
print("X @ W:", tuple(X.shape), "@", tuple(W.shape), "gives", tuple((X @ W).shape))
print((X @ W).tolist())

# The same for real images. Column 0 adds up the ink. Column 1 is the upper half of the
# picture minus the lower half.
upper_minus_lower = torch.cat([torch.ones(32), -torch.ones(32)])
W = torch.stack([torch.ones(64), upper_minus_lower], dim=1)


def scores_with_loops(rows, W):
    scores = torch.zeros(len(rows), W.shape[1])
    for i, pixels in enumerate(rows):
        for j in range(W.shape[1]):
            scores[i, j] = (pixels * W[:, j]).sum()
    return scores


slow, slow_ms = timed(scores_with_loops, rows, W)  # defined in the full file
scores, fast_ms = timed(torch.matmul, rows, W)
print("scores:", tuple(scores.shape), "same as the loops:", torch.equal(slow, scores))
print(f"loops {slow_ms:.2f} ms, matrix product {fast_ms:.2f} ms")

for digit in (6, 9, 0):
    balance = scores[labels == digit, 1]
    share = (balance > 0).float().mean()
    print(f"digit {digit}: average {balance.mean():6.1f}, above 0 in {share:.0%}")
# endregion

# %%
# region dtypes
halves = np.array([0.5, 1.5])
print("NumPy:", halves.dtype, "| from NumPy:", torch.tensor(halves).dtype)
print("from a Python list:", torch.tensor([0.5, 1.5]).dtype)

rows64 = rows.double()
print(f"all images: {rows64.nbytes} bytes as float64, {rows.nbytes} as float32")
third32, third64 = torch.tensor(1.0) / 3, torch.tensor(1.0, dtype=torch.float64) / 3
print(f"a third: {third32.item():.12f} and {third64.item():.12f}")

try:
    rows64 @ torch.ones(64, 1)
except RuntimeError as error:
    print("float64 @ float32:", error)
print("after converting:", (rows64.float() @ torch.ones(64, 1)).dtype)

# Photos are often stored as uint8: whole numbers from 0 to 255, and nothing above.
print("250 + 10 as uint8:", (torch.tensor([250], dtype=torch.uint8) + 10).item())
# endregion

# %%
# region silent_bug
ink = rows.sum(dim=1)  # the right answers, one for each image
multipliers = torch.ones(64)  # with these, every score should equal the ink


def error_with_a_loop(rows, multipliers, target):
    total = 0.0
    for pixels, answer in zip(rows, target, strict=True):
        total += ((pixels * multipliers).sum() - answer) ** 2
    return total / len(rows)


def error_in_one_line(rows, multipliers, target):
    return ((rows @ multipliers.reshape(64, 1) - target) ** 2).mean()


for function in (error_with_a_loop, error_in_one_line):
    answer, ms = timed(function, rows, multipliers, ink)
    print(f"{function.__name__}: {answer:.1f} in {ms:.2f} ms")

pred = rows @ multipliers.reshape(64, 1)
print("shapes:", tuple(pred.shape), "-", tuple(ink.shape), end=" ")
print("gives", tuple((pred - ink).shape))
lazy = torch.full((len(rows), 1), ink.mean().item())  # the same score for every image
print(f"score the average every time: {((lazy - ink) ** 2).mean():.1f}")


def mean_squared_error(pred, target):
    if pred.shape != target.shape:
        shapes = f"{tuple(pred.shape)} and {tuple(target.shape)}"
        raise ValueError(f"pred and target have different shapes: {shapes}")
    return ((pred - target) ** 2).mean()


try:
    mean_squared_error(pred, ink)
except ValueError as error:
    print("guarded:", error)
right, right_ms = timed(lambda: mean_squared_error(rows @ multipliers, ink))
print(f"repaired: {right:.1f} in {right_ms:.2f} ms")
print(f"the average every time, repaired: {mean_squared_error(lazy[:, 0], ink):.1f}")
# endregion

# %%
# region checks
buggy = error_in_one_line(rows, multipliers, ink)
assert torch.equal(slow, scores), "loops and matrix product should agree"
assert error_with_a_loop(rows, multipliers, ink) == 0, "the loop should find no error"
assert buggy > 100, "the quiet bug should give a perfect prediction a large error"
assert ((lazy - ink) ** 2).mean() < buggy, "the bug should prefer the lazy answer"
assert mean_squared_error(rows @ multipliers, ink) == 0, "repaired, the error is 0"
assert mean_squared_error(lazy[:, 0], ink) > 100, "repaired, the lazy answer loses"
assert torch.equal(swapped, images), "swapping axes should keep every image"
assert not (reshaped == images).all(dim=(1, 2)).any(), "reshape should scramble all"
assert torch.allclose(centred.mean(dim=0), torch.zeros(64), atol=1e-4)
assert rows.nbytes * 2 == rows64.nbytes, "float32 needs half the memory"
print("All checks passed.")
# endregion
