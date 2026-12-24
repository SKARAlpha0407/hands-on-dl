"""
title: Turn the learning rate and watch the path
prompt: Run it, then change `rate` and run it again. Try 0.002, 0.2, 0.24 and 0.25. Find
    the largest rate at which the walk still ends lower than it began.
"""

# --- starter ---
import matplotlib.pyplot as plt
import numpy as np

rate = 0.1  # change me
steps = 40

rng = np.random.default_rng(4)
km = np.linspace(0.2, 3, 300)
minutes = 12 * km + 30 + rng.normal(0, 4, 300)


def loss(w, b):
    guess = np.asarray(w)[..., None] * km + np.asarray(b)[..., None]
    return np.mean((guess - minutes) ** 2, axis=-1)


w, b = 0.0, 0.0
path = [(w, b)]
for step in range(steps):
    miss = w * km + b - minutes
    w, b = w - rate * 2 * np.mean(miss * km), b - rate * 2 * np.mean(miss)
    path.append((w, b))

print(f"loss: {loss(0.0, 0.0):.0f} at the start, {loss(w, b):.4g} after {steps} steps")
print(f"the walk ended at w = {w:.4g}, b = {b:.4g}")

grid_w, grid_b = np.meshgrid(np.linspace(-15, 55, 80), np.linspace(-15, 55, 80))
fig, ax = plt.subplots(figsize=(6, 4.6))
heights = 2.0 ** np.arange(5, 14)
ax.contour(grid_w, grid_b, loss(grid_w, grid_b), levels=heights, colors="#c9a27e")
ax.plot(*np.array(path).T, "o-", color="#bd3216", markersize=4)
ax.plot(12, 30, "*", color="#0b5f8f", markersize=16)
ax.set(xlabel="weight (minutes per km)", ylabel="bias (minutes)")
ax.set(xlim=(-15, 55), ylim=(-15, 55), title=f"{steps} steps, learning rate {rate}")
plt.show()
