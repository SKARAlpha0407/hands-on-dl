# %% [markdown]
# # Open the box called fit
# You write a small `Trainer` with `compile`, `fit` and callbacks, the same names as in
# Keras. It shows what a `fit` method has to do.

# %%
# region data
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import load_digits
from torch import nn

SEED = 9
digits = load_digits()
rng = np.random.default_rng(SEED)
order = rng.permutation(len(digits.target))
X = digits.data[order].astype("float32") / 16  # ink: 0 is white, 1 is black
y = digits.target[order].astype("int64")
X, y = torch.from_numpy(X), torch.from_numpy(y)
X_train, y_train, X_valid, y_valid = X[:1257], y[:1257], X[1257:], y[1257:]


def first_weights(width):
    """First weights made in NumPy, so that both frameworks start in the same place."""
    W1 = rng.normal(0, 0.1, (64, width)).astype("float32")
    W2 = rng.normal(0, 0.1, (width, 10)).astype("float32")
    return [W1, np.zeros(width, "float32"), W2, np.zeros(10, "float32")]


start, wide_start = first_weights(32), first_weights(128)
print(f"{len(X_train)} pictures to train on, {len(X_valid)} for validation")
# endregion


# %%
def make_net(weights):
    """A 64-width-10 network that holds a copy of the given first weights."""
    width = len(weights[1])
    net = nn.Sequential(nn.Linear(64, width), nn.ReLU(), nn.Linear(width, 10))
    with torch.no_grad():
        for p, w in zip(net.parameters(), weights, strict=True):
            p.copy_(torch.from_numpy(w.T.copy()))  # nn.Linear stores (out, in)
    return net


# %%
# region averaging_bug
loss_fn = nn.CrossEntropyLoss()  # the mean over the rows it is given
model = make_net(start)
optimiser = torch.optim.SGD(model.parameters(), lr=0.1)
for epoch in range(5):
    for first in range(0, 1257, 32):
        optimiser.zero_grad()
        batch = slice(first, first + 32)
        loss_fn(model(X_train[batch]), y_train[batch]).backward()
        optimiser.step()

with torch.no_grad():  # the weights stand still from here on
    batch_means, sizes = [], []
    for first in range(0, 1257, 32):
        batch = slice(first, first + 32)
        batch_means.append(loss_fn(model(X_train[batch]), y_train[batch]).item())
        sizes.append(len(y_train[batch]))
    reference = loss_fn(model(X_train), y_train).item()

naive = sum(batch_means) / len(batch_means)  # every batch counts the same
fair = sum(m * n for m, n in zip(batch_means, sizes, strict=True)) / sum(sizes)
print(f"{len(sizes)} batches, the last one of {sizes[-1]} rows")
print(f"loss of the last batch:         {batch_means[-1]:.4f}")
print(f"average of the batch averages:  {naive:.4f}")
print(f"average over the rows:          {fair:.4f}")
print(f"all 1257 rows in one go:        {reference:.4f}")
# endregion


# %%
# region build
class Net(nn.Module):
    """The subclass style: you write the forward pass yourself."""

    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(64, 32)
        self.out = nn.Linear(32, 10)

    def forward(self, X):
        return self.out(torch.relu(self.hidden(X)))  # raw scores


sequential = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
subclass = Net()
subclass.hidden.load_state_dict(sequential[0].state_dict())
subclass.out.load_state_dict(sequential[2].state_dict())

with torch.no_grad():
    gap_styles = (sequential(X_valid) - subclass(X_valid)).abs().max().item()
print(f"largest difference between the two styles: {gap_styles:.6f}")
# endregion


# %%
# region summary
def summary(net):
    """One line for each layer that has parameters."""
    total = 0
    for name, layer in net.named_children():
        count = sum(p.numel() for p in layer.parameters())
        if count:
            print(f"layer {name}: {str(layer):45} {count:>6}")
            total += count
    print(f"total parameters: {total}")
    return total


reported = summary(sequential)

by_hand = (64 * 32 + 32) + (32 * 10 + 10)  # weights and biases of two layers
print(f"by hand: (64 * 32 + 32) + (32 * 10 + 10) = {by_hand}")
# endregion


# %%
# region compile
class Callback:
    """Does nothing. A real callback overrides the moments it cares about."""

    def on_train_begin(self):
        pass

    def on_epoch_end(self, epoch, logs):
        pass

    def on_train_end(self):
        pass


class Trainer:
    def __init__(self, model):
        self.model = model

    def compile(self, optimiser, loss_fn):
        self.optimiser, self.loss_fn = optimiser, loss_fn  # nothing runs yet

    def evaluate(self, X, y):
        self.model.eval()
        with torch.no_grad():
            scores = self.model(X)
            right = (scores.argmax(1) == y).float().mean().item()
            return self.loss_fn(scores, y).item(), right

    def fit(self, X, y, epochs, batch_size=32, validation_data=None, callbacks=()):
        history, self.stop_training = {}, False
        for cb in callbacks:
            cb.trainer = self
            cb.on_train_begin()
        for epoch in range(epochs):
            self.model.train()
            total, right = 0.0, 0
            for first in range(0, len(y), batch_size):
                X_batch = X[first : first + batch_size]
                y_batch = y[first : first + batch_size]
                self.optimiser.zero_grad()
                scores = self.model(X_batch)
                loss = self.loss_fn(scores, y_batch)
                loss.backward()
                self.optimiser.step()
                total += loss.item() * len(y_batch)  # weigh by rows, not by batches
                right += (scores.argmax(1) == y_batch).sum().item()
            logs = {"loss": total / len(y), "accuracy": right / len(y)}
            if validation_data is not None:
                val_loss, val_accuracy = self.evaluate(*validation_data)
                logs |= {"val_loss": val_loss, "val_accuracy": val_accuracy}
            for key, value in logs.items():
                history.setdefault(key, []).append(value)
            for cb in callbacks:
                cb.on_epoch_end(epoch, logs)
            if self.stop_training:
                break
        for cb in callbacks:
            cb.on_train_end()
        return history


model = make_net(start)
trainer = Trainer(model)
trainer.compile(torch.optim.SGD(model.parameters(), lr=0.1), nn.CrossEntropyLoss())

# Class numbers and one-hot rows are two ways to write the same labels.
with torch.no_grad():
    scores = model(X_valid)
    one_hot = nn.functional.one_hot(y_valid, 10).float()
    loss_numbers = nn.CrossEntropyLoss()(scores, y_valid).item()
    loss_one_hot = nn.CrossEntropyLoss()(scores, one_hot).item()
print(f"labels as class numbers, {tuple(y_valid.shape)}: loss {loss_numbers:.4f}")
print(f"labels as one-hot rows, {tuple(one_hot.shape)}: loss {loss_one_hot:.4f}")
# endregion

# %%
# region fit
history = trainer.fit(
    X_train, y_train, epochs=20, batch_size=32, validation_data=(X_valid, y_valid)
)
final_train = trainer.evaluate(X_train, y_train)[0]

print("epoch    loss  val_loss  val_accuracy")
for e in (0, 1, 4, 9, 19):
    print(
        f"{e + 1:5} {history['loss'][e]:7.4f} {history['val_loss'][e]:9.4f} "
        f"{history['val_accuracy'][e]:13.3f}"
    )
print(f"training loss, measured again after epoch 20: {final_train:.4f}")
# endregion


# %%
def draw_record(record, best_epoch):
    fig, ax = plt.subplots(figsize=(4.3, 3.6))
    epochs_run = len(record["val_loss"])
    xs = np.arange(1, epochs_run + 1)
    ax.plot(xs, record["val_loss"], color="#0b5f8f")
    ax.plot(xs, record["loss"], color="#bd3216")
    for key, name in (("val_loss", "validation"), ("loss", "training")):
        ax.text(epochs_run, record[key][-1] + 0.12, name, ha="right", size=14)
    ax.axvline(best_epoch, color="#23702f", linestyle="--")
    ax.text(best_epoch - 1, 1.3, f"best: {best_epoch}", ha="right", size=14)
    ax.set_ylim(0, 1.6)
    ax.set_xlabel("epoch", size=14)
    ax.set_ylabel("loss", size=14)
    ax.set_title("Training loss keeps falling,\nvalidation loss levels off", size=14)
    ax.tick_params(labelsize=14)
    fig.set_label(f"Validation loss is lowest at epoch {best_epoch}, then stays flat")
    fig.tight_layout()
    plt.show()


# %%
# region callbacks
class BestWeights(Callback):
    """Keeps the weights of the best epoch, and writes them to a file."""

    def __init__(self, path):
        self.path = path

    def on_train_begin(self):
        self.best, self.best_epoch = float("inf"), None

    def on_epoch_end(self, epoch, logs):
        if logs["val_loss"] < self.best:
            self.best, self.best_epoch = logs["val_loss"], epoch
            torch.save(self.trainer.model.state_dict(), self.path)

    def on_train_end(self):
        self.trainer.model.load_state_dict(torch.load(self.path))


class EarlyStopping(Callback):
    def __init__(self, patience, min_delta=0.0):
        self.patience, self.min_delta = patience, min_delta

    def on_train_begin(self):
        self.best, self.waited = float("inf"), 0

    def on_epoch_end(self, epoch, logs):
        if logs["val_loss"] < self.best - self.min_delta:
            self.best, self.waited = logs["val_loss"], 0
        else:
            self.waited += 1
            if self.waited >= self.patience:
                self.trainer.stop_training = True


model = make_net(wide_start)  # 128 hidden units
trainer = Trainer(model)
trainer.compile(torch.optim.SGD(model.parameters(), lr=0.5), nn.CrossEntropyLoss())
best_file = Path(tempfile.mkdtemp()) / "best.pt"
record = trainer.fit(
    X_train[:200],  # few pictures, so that the network can learn them by heart
    y_train[:200],
    epochs=150,
    validation_data=(X_valid, y_valid),
    callbacks=[BestWeights(best_file), EarlyStopping(patience=10)],
)
restored = trainer.evaluate(X_valid, y_valid)[0]

epochs_run = len(record["val_loss"])
best_epoch = int(np.argmin(record["val_loss"])) + 1
print(f"stopped after epoch {epochs_run} of 150")
print(f"best epoch: {best_epoch}, validation loss {min(record['val_loss']):.4f}")
print(f"at the last epoch run: {record['val_loss'][-1]:.4f}")
print(f"after restoring the best weights: {restored:.4f}")
print(f"training loss at the end: {record['loss'][-1]:.4f}")
draw_record(record, best_epoch)
# endregion

# %%
# region defaults
weight_layer = nn.Linear(64, 32)
print("SGD learning rate:", torch.optim.SGD([weight_layer.weight]).defaults["lr"])
print("Adam eps:", torch.optim.Adam([weight_layer.weight]).defaults["eps"])
print(f"largest first weight of Linear(64, 32): {weight_layer.weight.abs().max():.3f}")
print(f"largest first bias: {weight_layer.bias.abs().max():.3f}")
loader = torch.utils.data.DataLoader(X_train)
print("DataLoader batch size:", loader.batch_size)
print("DataLoader shuffles:", "Random" in type(loader.sampler).__name__)
# endregion

# %%
# region checks
assert abs(fair - reference) < 1e-5, "weighted by rows, the loss should be exact"
assert abs(naive - reference) > 1e-4, "the average of averages should be off"
assert gap_styles < 1e-5, "the same weights should give the same scores"
assert reported == by_hand == 2410, "the summary should match the count by hand"
assert abs(loss_numbers - loss_one_hot) < 1e-5, "both label forms mean the same"
assert history["val_accuracy"][-1] > 0.9, "far above the 0.1 of guessing"
assert abs(history["loss"][-1] - final_train) > 1e-3, "a running average differs"
assert epochs_run < 150, "early stopping should end the run before the last epoch"
assert epochs_run == best_epoch + 10, "it should stop 10 epochs after the best one"
assert abs(restored - min(record["val_loss"])) < 1e-5, "the best weights are back"
assert record["loss"][-1] < record["val_loss"][-1] / 5, "200 pictures learnt by heart"
assert best_file.exists(), "the checkpoint should be on disk"
print("All checks passed.")
# endregion
