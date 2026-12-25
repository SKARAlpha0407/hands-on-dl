"""Change one thing and measure it, in PyTorch: a finished answer.

Try the starter first. Yours may look different and still be right.
"""

import numpy as np
import torch
from sklearn.datasets import load_digits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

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
    return nn.Sequential(nn.Linear(64, hidden), nn.ReLU(), nn.Linear(hidden, 10))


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
    torch.manual_seed(seed)
    model = build_model(hidden)
    loss_fn = nn.CrossEntropyLoss()
    optimiser = torch.optim.SGD(model.parameters(), lr=RATE)

    examples = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    for epoch in range(epochs):
        for X_batch, y_batch in DataLoader(examples, BATCH_SIZE, shuffle=True):
            loss = loss_fn(model(X_batch), y_batch)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

    with torch.inference_mode():
        pred = model(torch.from_numpy(X_held)).argmax(dim=1).numpy()
    return float(np.mean(pred == y_held))


if __name__ == "__main__":
    # Your experiment. Change one thing, and keep the rest.
    _, y_train, _, y_held = load_data()
    print(f"baseline {majority_baseline(y_train, y_held):.3f}")
    for hidden in (2, 8, 32, 128):
        scores = [train_and_score(hidden, epochs=20, seed=s) for s in (0, 1000, 2000)]
        print(f"hidden {hidden:3d}:", *(f"{score:.3f}" for score in scores))
