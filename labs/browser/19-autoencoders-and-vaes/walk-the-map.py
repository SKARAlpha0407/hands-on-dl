"""
title: Walk between two codes
prompt: A tiny decoder learns to draw an upright bar from two code numbers, position
    and width. Press Run, then change `start` and `end` and watch the walk between
    them.
hint: Codes run from -1 to 1. Try a walk that changes only the width.
"""

# --- starter ---
import matplotlib.pyplot as plt
import numpy as np


def bar(position, width):
    columns = np.linspace(-1, 1, 8)
    half = 0.2 + 0.3 * (width + 1)
    ink = np.clip((half - np.abs(columns - 0.7 * position)) * 3 + 0.5, 0, 1)
    return np.tile(ink, 8)


rng = np.random.default_rng(19)
codes = rng.uniform(-1, 1, (256, 2))
images = np.array([bar(p, w) for p, w in codes])
W1, b1 = rng.normal(0, 1, (2, 32)), np.zeros(32)
W2, b2 = rng.normal(0, 0.2, (32, 64)), np.zeros(64)
for step in range(3000):  # gradient descent on the squared error
    a1 = np.tanh(codes @ W1 + b1)
    miss = a1 @ W2 + b2 - images
    grad_W2, grad_b2 = a1.T @ miss / 256, miss.mean(axis=0)
    grad_z1 = (miss @ W2.T) * (1 - a1**2)
    W1 -= 0.05 * codes.T @ grad_z1 / 256
    b1 -= 0.05 * grad_z1.mean(axis=0)
    W2 -= 0.05 * grad_W2
    b2 -= 0.05 * grad_b2
print(f"mean squared error per pixel: {np.mean(miss**2):.4f}")

start = np.array([-0.8, -0.8])
end = np.array([0.8, 0.8])
fig, axes = plt.subplots(1, 5, figsize=(6, 1.6))
for ax, share in zip(axes, np.linspace(0, 1, 5)):
    code = start + share * (end - start)
    image = np.tanh(code @ W1 + b1) @ W2 + b2
    ax.imshow(image.reshape(8, 8), cmap="gray_r", vmin=0, vmax=1)
    ax.set_title(f"{share:.2f}")
    ax.axis("off")
plt.show()
