"""A trainer you can trust, in PyTorch.

Write the model, one pass of training and an honest evaluation. `batches` is always
something to loop over once, such as a DataLoader or a list. Each item is a pair
(X_batch, y_batch) of float32 pictures (rows, 64) and int64 labels (rows,). Batches can
have different sizes. The loss is cross-entropy on raw scores.
"""

import torch  # noqa: F401  (you will need it)
from torch import nn


class DigitNet(nn.Module):
    """64 inputs, 32 hidden units with ReLU, and 10 raw scores: 2,410 parameters."""

    def __init__(self):
        super().__init__()
        raise NotImplementedError(
            "Create the two layers, nn.Linear(64, 32) and nn.Linear(32, 10), and keep "
            "them in self."
        )

    def forward(self, X):
        raise NotImplementedError(
            "Send X through the hidden layer, ReLU and the last layer. No softmax."
        )


def train_epoch(model, batches, optimiser, accumulate=1):
    """Train on every batch once. Returns the average loss of a row, as a float.

    The optimiser takes one step for every `accumulate` batches. That step uses the
    average gradient over all rows of those batches, so four batches of 16 move the
    weights like one batch of 64. When the batches run out in the middle of a group, the
    rows of the short group still get their step.

    The returned loss counts every row once, with the weights at the time of its batch.
    The model is in training mode, and gradients from earlier code play no part.
    """
    raise NotImplementedError(
        "Clear the gradients. For each batch: predict, measure, go backward. After "
        "`accumulate` batches, step and clear. Get accumulate=1 right first."
    )


def evaluate(model, batches):
    """Measure without training. Returns (loss, accuracy), both as floats.

    Both are averages over rows, not over batches. The model is in evaluation mode while
    it predicts, nothing is recorded for gradients, and no weight changes. Afterwards
    the model is back in the mode that it came in.
    """
    raise NotImplementedError(
        "Switch the mode, turn recording off, and add up the losses and the right "
        "answers of all rows. Divide by the number of rows at the end."
    )
