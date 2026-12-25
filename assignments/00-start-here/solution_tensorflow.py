"""Change one thing and measure it, in Keras: a finished answer.

Try the starter first. Yours may look different and still be right.
"""

import keras
import numpy as np
from keras import layers
from sklearn.datasets import load_digits

RATE = 0.1
BATCH_SIZE = 32


def load_data():
    """The split from the lesson: X_train, y_train, X_held, y_held. Use it as it is."""
    digits = load_digits()
    order = np.random.default_rng(0).permutation(len(digits.data))
    X = digits.data[order].astype("float32") / 16
    y = digits.target[order]
    return X[:1257], y[:1257], X[1257:], y[1257:]


def build_model(hidden):
    """A network with one hidden layer of `hidden` units.

    It takes rows of 64 numbers and gives 10 raw scores for each row, one per digit.
    """
    return keras.Sequential(
        [
            keras.Input((64,)),
            layers.Dense(hidden, activation="relu"),
            layers.Dense(10),
        ]
    )


def majority_baseline(train_labels, test_labels):
    """The accuracy on `test_labels` of always answering one digit.

    That digit is the most common one in `train_labels`. Returns a number from 0 to 1.
    """
    common = np.bincount(train_labels).argmax()
    return float(np.mean(test_labels == common))


def train_and_score(hidden, epochs, seed):
    """Train a new model on the training pictures, and return its held-out accuracy.

    - Set the seed first, so that the same seed gives the same model and the same order.
    - Take the pictures from load_data(), and the model from build_model(hidden).
    - Train with plain SGD, RATE and BATCH_SIZE, and a new random order in every epoch.
    - Returns the accuracy on the held-out pictures, from 0 to 1, as a Python float.
    """
    X_train, y_train, X_held, y_held = load_data()
    keras.utils.set_random_seed(seed)
    model = build_model(hidden)
    model.compile(
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        optimizer=keras.optimizers.SGD(learning_rate=RATE),
    )
    model.fit(X_train, y_train, batch_size=BATCH_SIZE, epochs=epochs, verbose=0)

    pred = model.predict(X_held, verbose=0).argmax(axis=1)
    return float(np.mean(pred == y_held))


if __name__ == "__main__":
    # Your experiment. Change one thing, and keep the rest.
    _, y_train, _, y_held = load_data()
    print(f"baseline {majority_baseline(y_train, y_held):.3f}")
    for hidden in (2, 8, 32, 128):
        scores = [train_and_score(hidden, epochs=20, seed=s) for s in (0, 1000, 2000)]
        print(f"hidden {hidden:3d}:", *(f"{score:.3f}" for score in scores))
