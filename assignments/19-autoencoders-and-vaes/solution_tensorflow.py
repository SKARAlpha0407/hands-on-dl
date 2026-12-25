"""A VAE with honest checks, in TensorFlow."""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def kl_loss(mean, logvar):
    """KL divergence of each cloud from the standard normal.

    mean and logvar have shape (n, d). Returns shape (n,): for each row, the sum over
    the d code numbers of 0.5 * (mean² + exp(logvar) - 1 - logvar).
    """
    return 0.5 * tf.reduce_sum(mean**2 + tf.exp(logvar) - 1 - logvar, axis=1)


def reparameterise(mean, logvar, noise):
    """A draw from the cloud: mean + spread * noise, where logvar is ln(spread²)."""
    return mean + tf.exp(0.5 * logvar) * noise


# A Layer, not a Model: a Keras Model already has an attribute called `loss`,
# which would hide the method that you write here.
class VAE(keras.layers.Layer):
    """Images of 64 pixels from 0 to 1, squeezed into `code_size` numbers.

    encode(x) takes (n, 64) and returns (mean, logvar), each of shape (n, code_size).
    decode(code) takes (n, code_size) and returns images (n, 64) between 0 and 1.
    loss(x, noise, pull) returns one number: the mean over the rows of
    (squared error added up over the 64 pixels) + pull * kl_loss. The image is
    rebuilt from reparameterise(mean, logvar, noise).
    """

    def __init__(self, code_size=2, hidden=128):
        super().__init__()
        self.encoder = keras.Sequential(
            [
                keras.Input((64,)),
                layers.Dense(hidden, "relu"),
                layers.Dense(2 * code_size),
            ]
        )
        self.decoder = keras.Sequential(
            [
                keras.Input((code_size,)),
                layers.Dense(hidden, "relu"),
                layers.Dense(64, "sigmoid"),
            ]
        )

    def encode(self, x):
        mean, logvar = tf.split(self.encoder(x), 2, axis=1)
        return mean, logvar

    def decode(self, code):
        return self.decoder(code)

    def loss(self, x, noise, pull=0.1):
        mean, logvar = self.encode(x)
        rebuilt = self.decode(reparameterise(mean, logvar, noise))
        squared_error = tf.reduce_sum((rebuilt - x) ** 2, axis=1)
        return tf.reduce_mean(squared_error + pull * kl_loss(mean, logvar))


def anomaly_scores(model, x):
    """One rebuilding error for each row, shape (n,): squared error added up over the
    pixels, rebuilt from the mean without noise.
    """
    mean, _ = model.encode(x)
    return tf.reduce_sum((model.decode(mean) - x) ** 2, axis=1)
