"""A small diffusion model, in TensorFlow.

Six islands lie in two rows of three. Write the five functions, and the given `train`
builds a denoiser with them. Noise levels run from 0 (almost clean) to STEPS - 1.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

STEPS = 100
CENTRES = np.array([[x, y] for y in (-1.0, 1.0) for x in (-2.0, 0.0, 2.0)])


def make_data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    points = CENTRES[rng.integers(0, len(CENTRES), n)] + rng.normal(0, 0.05, (n, 2))
    return points.astype("float32")


def make_schedule(steps=STEPS):
    """Return (beta, keep), two float32 NumPy arrays of length `steps`.

    beta goes in equal steps from 0.0001 to 0.1, both included. keep[t] is the product
    of (1 - beta) over the levels 0 to t, so keep[0] = 0.9999.
    """
    beta = np.linspace(0.0001, 0.1, steps).astype("float32")
    return beta, np.cumprod(1 - beta)


def add_noise(x, t, noise):
    """Jump from clean points to noise level t, with the schedule of make_schedule().

    x and noise are tensors (n, 2), t is an integer tensor (n,) with a level for each
    row. Returns sqrt(keep[t]) * x + sqrt(1 - keep[t]) * noise as a tensor (n, 2).
    """
    keep = tf.reshape(tf.gather(make_schedule()[1], t), (-1, 1))
    return tf.sqrt(keep) * x + tf.sqrt(1 - keep) * noise


def denoising_loss(model, x, t, noise):
    """Mean squared error, over all entries, between the noise and the model's guess.

    model(noisy, t) takes the noisy points (n, 2) and the levels (n,). Returns a
    scalar tensor that can be differentiated.
    """
    return tf.reduce_mean(tf.square(model(add_noise(x, t, noise), t) - noise))


def sample(model, n, seed):
    """Make n points by going from level STEPS - 1 down to 0. Returns NumPy (n, 2).

    Start from normal noise. At each level t, with guess = model(x, t):
        x = (x - beta[t] / sqrt(1 - keep[t]) * guess) / sqrt(1 - beta[t])
    and, for every level except 0, add sqrt(beta[t]) * fresh normal noise.
    All randomness comes from `seed`: the same seed gives the same points.
    """
    beta, keep = make_schedule()
    dice = tf.random.Generator.from_seed(seed)
    x = dice.normal((n, 2))
    for level in reversed(range(STEPS)):
        guess = model(x, tf.fill((n,), level))
        x = x - float(beta[level] / np.sqrt(1 - keep[level])) * guess
        x = x / float(np.sqrt(1 - beta[level]))
        if level > 0:
            x = x + float(np.sqrt(beta[level])) * dice.normal((n, 2))
    return x.numpy()


class Denoiser(keras.Model):
    def __init__(self):
        super().__init__()
        self.net = keras.Sequential(
            [
                keras.Input((9,)),
                layers.Dense(128, activation="relu"),
                layers.Dense(128, activation="relu"),
                layers.Dense(2),
            ]
        )

    def call(self, x, t):
        share = tf.cast(tf.reshape(t, (-1, 1)), tf.float32) / STEPS
        waves = [tf.sin(share * k * np.pi) for k in (1, 2, 4)]
        waves += [tf.cos(share * k * np.pi) for k in (1, 2, 4)]
        return self.net(tf.concat([x, share] + waves, axis=1))


def train(seed, steps=1500):
    """Train a denoiser with your denoising_loss. Given: you do not edit this."""
    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    data = make_data()
    model = Denoiser()
    optimiser = keras.optimizers.Adam(0.003)

    @tf.function
    def train_step(x, t, noise):
        with tf.GradientTape() as tape:
            loss = denoising_loss(model, x, t, noise)
        grads = tape.gradient(loss, model.trainable_variables)
        optimiser.apply_gradients(zip(grads, model.trainable_variables))

    # once without tf.function, so that a mistake gives a readable message
    denoising_loss(model, tf.constant(data[:2]), tf.constant([0, 0]), tf.zeros((2, 2)))

    for step in range(steps):
        x = tf.constant(data[rng.integers(0, len(data), 256)])
        t = tf.constant(rng.integers(0, STEPS, 256))
        noise = tf.constant(rng.standard_normal((256, 2)).astype("float32"))
        train_step(x, t, noise)
    return model


def mode_coverage(points, centres):
    """How many centres are reached. NumPy in, int out.

    A point is on an island if it is closer than 0.25 to a centre. A centre is reached
    if at least 1% of all the points are on its island.
    """
    away = np.linalg.norm(points[:, None] - centres[None], axis=2)
    return int(((away < 0.25).sum(axis=0) >= 0.01 * len(points)).sum())
