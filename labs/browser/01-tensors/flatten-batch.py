"""
title: One image in each row
prompt: Finish `flatten`, which turns images shaped (n, 8, 8) into rows shaped (n, 64).
    Then finish `flatten_stack`. Its images are counted on the last axis, (8, 8, n),
    and it should return the same rows.
hint: Reshape keeps the reading order, and that is right only when the image number
    is the first axis. For the stack, first bring the axes into the order
    (image, row, column) with `np.transpose(stack, (2, 0, 1))`.
"""

# --- starter ---
import numpy as np

# The value names its place: 235 belongs to image 2, row 3, column 5.
image, row, column = np.indices((4, 8, 8))
images = 100 * image + 10 * row + column
stack = np.stack(images, axis=-1)


def flatten(images):
    return images  # your code here


def flatten_stack(stack):
    return stack.reshape(-1, 64)  # the right shape, but look at the values


print("images", images.shape, "-> rows", flatten(images).shape)
print("start of row 2 from the stack:", flatten_stack(stack)[2][:10])


# --- solution ---
import numpy as np

# The value names its place: 235 belongs to image 2, row 3, column 5.
image, row, column = np.indices((4, 8, 8))
images = 100 * image + 10 * row + column
stack = np.stack(images, axis=-1)


def flatten(images):
    return images.reshape(len(images), -1)


def flatten_stack(stack):
    return flatten(np.transpose(stack, (2, 0, 1)))


print("images", images.shape, "-> rows", flatten(images).shape)
print("start of row 2 from the stack:", flatten_stack(stack)[2][:10])


# --- tests ---
def test_flatten_gives_one_row_for_each_image():
    "Four images become a table of shape (4, 64)"
    shape = np.shape(flatten(images))
    assert shape != (64, 4), "This is (64, 4). The image number has to come first."
    assert shape == (4, 64), f"The shape should be (4, 64), but it is {shape}."


def test_flatten_keeps_every_image_together():
    "Row 2 holds the pixels of image 2, in reading order"
    result = flatten(images)
    assert np.shape(result) == (4, 64), "Get the shape (4, 64) first."
    assert (result // 100 == np.arange(4)[:, None]).all(), (
        "Some rows hold pixels of several images. Reshape once, and do not transpose."
    )
    assert (result[2] == images[2].ravel()).all(), "The pixels are out of order."


def test_flatten_works_for_other_batches():
    "It also works for a batch of one and a batch of seven"
    for n in (1, 7):
        shape = np.shape(flatten(np.zeros((n, 8, 8))))
        assert shape == (n, 64), f"{n} images should give ({n}, 64), not {shape}."


def test_flatten_stack_keeps_every_image_together():
    "The stack gives the same rows as the images"
    result = flatten_stack(stack)
    assert np.shape(result) == (4, 64), (
        f"The shape should be (4, 64), but it is {np.shape(result)}."
    )
    assert (result // 100 == np.arange(4)[:, None]).all(), (
        "The shape is right, but every row mixes several images. Swap the axes first."
    )
    assert (result == images.reshape(4, 64)).all(), (
        "Each row holds one image, but rows and columns are swapped. The new order of "
        "the axes is (2, 0, 1)."
    )
