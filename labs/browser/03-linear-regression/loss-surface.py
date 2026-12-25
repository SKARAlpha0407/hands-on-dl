"""
title: Move the line, move on the map
prompt: This is Marta's line. Change `w` and `b` in the first two lines, run it again,
    and follow the red dot. Whole numbers are enough to get the loss below 17. Then
    try 16 and 34, which is Marta's pace together with Jonas's tea stop.
"""

# --- starter ---
w = 16.0  # minutes for each km
b = 23.0  # minutes for tea

import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(3)  # the same page of the log book as in the lab
km = rng.uniform(0.2, 3, size=40).round(1)
minutes = (12 * km + 30 + rng.normal(0, 4, size=40)).round()


def loss(w, b):
    guess = np.asarray(w)[..., None] * km + np.asarray(b)[..., None]
    return np.mean((guess - minutes) ** 2, axis=-1)


print(f"w = {w}, b = {b}, loss {loss(w, b):.1f}")

fig, (left, right) = plt.subplots(2, 1, figsize=(6, 8.4))
left.vlines(km, minutes, w * km + b, color="#c9a27e")
left.plot(km, minutes, "o", color="#46554d")
left.plot([0, 3], [b, 3 * w + b], color="#bd3216", linewidth=2.5)
left.set(title="Your line, and its misses", xlim=(0, 3.1), ylim=(0, 90))
left.set(xlabel="distance (km)", ylabel="time (minutes)")

grid_w, grid_b = np.meshgrid(np.linspace(0, 24, 80), np.linspace(10, 50, 80))
heights = [18, 24, 40, 80, 160, 320, 640, 1280]
right.contour(grid_w, grid_b, loss(grid_w, grid_b), levels=heights, colors="#c9a27e")
right.plot(w, b, "o", color="#bd3216", markersize=11)
right.set(title=f"Your place on the map: height {loss(w, b):.1f}")
right.set(xlabel="weight w (minutes per km)", ylabel="bias b (minutes)")
fig.tight_layout()
plt.show()
