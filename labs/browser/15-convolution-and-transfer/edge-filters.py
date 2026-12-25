"""
title: Edges, blur and a moved digit
prompt: A hand-drawn 7 meets three filters. Press Run, then change `shift` and watch
    where the bright cells of the maps go. Try your own nine numbers too.
"""

# --- starter ---
import matplotlib.pyplot as plt
import numpy as np

rows = "........ .######. .....##. ....##.. ...##... ...##... ...##... ........"
digit = np.array([[c == "#" for c in row] for row in rows.split()], float)
shift = 3  # cells to the right and down

filters = {
    "upright edge": np.array([[-1, 0, 1]] * 3),
    "flat edge": np.array([[-1, 0, 1]] * 3).T,
    "blur": np.ones((3, 3)) / 9,
}


def convolve(picture, filt):
    n = picture.shape[0] - 2
    return np.array(
        [
            [np.sum(picture[r : r + 3, c : c + 3] * filt) for c in range(n)]
            for r in range(n)
        ]
    )


canvas = np.zeros((14, 14))
canvas[1:9, 1:9] = digit
moved = np.roll(canvas, (shift, shift), (0, 1))

fig, axes = plt.subplots(2, 4, figsize=(7, 3.6), layout="constrained")
for row, picture in enumerate([canvas, moved]):
    axes[row, 0].imshow(picture, cmap="Greys")
    for column, (name, filt) in enumerate(filters.items(), 1):
        axes[row, column].imshow(
            convolve(picture, filt), cmap="RdBu_r", vmin=-3, vmax=3
        )
        axes[row, column].set_title(name)
for ax in axes.flat:
    ax.set(xticks=[], yticks=[])
plt.show()
