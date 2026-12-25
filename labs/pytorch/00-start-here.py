# %% [markdown]
# # A digit reader in a few lines
# You train a small network on handwritten digits in PyTorch, compare it with guessing
# and with hand-written rules, and look at the pictures it gets wrong.

# %%
# region setup
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import load_digits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

print("PyTorch", torch.__version__, "is ready")
print("its first sum: 1 + 2 =", torch.tensor([1, 2]).sum().item())
# endregion

# %%
import os

SMOKE = os.environ.get("HODL_SMOKE") == "1"
plt.rcParams.update({"font.size": 12})


# Drawing helpers. The lesson page leaves them out: they teach no new idea.
def draw_pictures(pictures, captions, title, finding):
    """Up to ten digits in two rows, each with a caption below it."""
    fig, axes = plt.subplots(2, 5, figsize=(6.4, 3.6))
    for ax in axes.flat:
        ax.axis("off")
    for ax, picture, caption in zip(axes.flat, pictures, captions, strict=False):
        ax.imshow(picture.reshape(8, 8), cmap="gray_r", vmin=0, vmax=1)
        ax.set_title(caption, fontsize=12, y=-0.28)
    fig.suptitle(title)
    fig.set_label(finding)
    plt.show()


def draw_losses(losses):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(range(1, len(losses) + 1), losses, "o-", color="#0b5f8f", markersize=4)
    ax.set(xlabel="epoch", ylabel="average loss", ylim=(0, None), xticks=(1, 5, 10, 20))
    ax.set_title("The loss falls fast at first, then slowly")
    fig.set_label("The loss drops steeply for five epochs and then levels off.")
    plt.show()


# %%
# region data
digits = load_digits()
rng = np.random.default_rng(0)
order = rng.permutation(len(digits.data))  # mix the pictures before the split
X = digits.data[order].astype("float32") / 16  # ink: 0 is white, 1 is black
y = digits.target[order]  # the labels, from 0 to 9

X_train, y_train = X[:1257], y[:1257]
X_held, y_held = X[1257:], y[1257:]  # training never sees these

print(f"{len(X_train)} pictures to train on, {len(X_held)} held out")
print("one picture is", X.shape[1], "numbers, and its label is one more:", y[0])
print("pictures that occur twice:", len(X) - len(np.unique(X, axis=0)))

draw_pictures(  # defined in the full file
    X_train[:10],
    [f"label {label}" for label in y_train[:10]],
    "Ten examples: a picture and its label",
    "Ten small grey pictures of handwritten digits, each with the right answer.",
)
# endregion


# %%
# region baseline
def accuracy(pred, target):
    return np.mean(pred == target)


common = np.bincount(y_train).argmax()  # the digit that comes up most in training
baseline = accuracy(np.full(len(y_held), common), y_held)
print(f"always answer {common}: accuracy {baseline:.3f} on held-out pictures")


# The two hand-written rules for a 3 or an 8, from the start of the lesson.
def first_rule(X):
    ink = 16 * X.reshape(-1, 8, 8)
    return np.where(ink[:, 5, 2] > 4, 8, 3)


def second_rule(X):
    ink = 16 * X.reshape(-1, 8, 8)
    return np.where((ink[:, 5, 2] > 4) & (ink[:, 4, 3] > 8), 8, 3)


in_train, in_held = np.isin(y_train, (3, 8)), np.isin(y_held, (3, 8))
rule_right = {}
for rule in (first_rule, second_rule):
    right = rule(X_train[in_train]) == y_train[in_train]
    held = rule(X_held[in_held]) == y_held[in_held]
    rule_right[rule] = held.sum()
    print(f"{rule.__name__}: first mistake at picture {right.argmin() + 1}")
    print(
        f"  {right.sum()} of {len(right)} right, held-out {held.sum()} of {len(held)}"
    )
# endregion


# %%
# region model
def build(hidden=32, rate=0.1, seed=0):
    torch.manual_seed(seed)  # the same seed gives the same random numbers
    model = nn.Sequential(
        nn.Linear(64, hidden),  # 64 squares in, 32 weighted sums out
        nn.ReLU(),  # keeps positive sums, turns negative ones into 0
        nn.Linear(hidden, 10),  # one score for each digit
    )
    loss_fn = nn.CrossEntropyLoss()  # how wrong are the scores?
    optimiser = torch.optim.SGD(model.parameters(), lr=rate)  # moves the numbers
    return model, loss_fn, optimiser


def predict(model, X):
    with torch.inference_mode():
        scores = model(torch.from_numpy(X))
    return scores.argmax(dim=1).numpy()  # the digit with the highest score


model, loss_fn, optimiser = build()
count = sum(numbers.numel() for numbers in model.parameters())
untrained = accuracy(predict(model, X_held), y_held)
print(f"the model holds {count} numbers, all random for now")
print(f"accuracy on held-out pictures before training: {untrained:.3f}")
# endregion


# %%
# region train
def train(model, loss_fn, optimiser, epochs=20):
    examples = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    batches = DataLoader(examples, batch_size=32, shuffle=True)
    losses = []
    for epoch in range(epochs):
        total = 0.0
        for X_batch, y_batch in batches:
            loss = loss_fn(model(X_batch), y_batch)  # predict, then compare
            optimiser.zero_grad()  # forget the last correction
            loss.backward()  # find out which way each number should move
            optimiser.step()  # move every number a little
            total += loss.item() * len(y_batch)
        losses.append(total / len(y_train))
    return losses


losses = train(model, loss_fn, optimiser, epochs=20)
for epoch in (1, 2, 5, 10, 20):
    print(f"epoch {epoch:2d}: loss {losses[epoch - 1]:.2f}")

score_train = accuracy(predict(model, X_train), y_train)
score_held = accuracy(predict(model, X_held), y_held)
print(f"accuracy: training {score_train:.3f}, held-out {score_held:.3f}")
print(f"baseline: {baseline:.3f}")
draw_losses(losses)  # defined in the full file
# endregion

# %%
# region predict
pred = predict(model, X_held)
print("first ten answers:", *pred[:10])
print("first ten labels: ", *y_held[:10])

wrong = np.flatnonzero(pred != y_held)
print(f"mistakes: {len(wrong)} in {len(y_held)} held-out pictures")

network_right = np.sum(pred[in_held] == y_held[in_held])
print(f"held-out 3s and 8s, right out of {in_held.sum()}:")
print(f"  first rule {rule_right[first_rule]}, second rule {rule_right[second_rule]}")
print(f"  network {network_right}, although it has all ten digits to choose from")

draw_pictures(  # defined in the full file
    X_held[wrong],
    [f"{y_held[i]}, said {pred[i]}" for i in wrong],
    "Ten mistakes: the label, and what the network said",
    "Ten held-out digits that the network got wrong. Several are hard to read.",
)
# endregion


# %%
# region checks
def score(epochs=20, **changes):
    model, loss_fn, optimiser = build(**changes)
    losses = train(model, loss_fn, optimiser, epochs)
    return losses, [
        accuracy(predict(model, X_train), y_train),
        accuracy(predict(model, X_held), y_held),
    ]


again, _ = score()
assert np.allclose(again, losses, atol=1e-3), "the same seed should repeat the run"
assert losses[-1] < losses[0] / 2, "the loss should fall"
assert score_held > 0.85 > baseline + 0.5, "the network should beat the baseline"
print("Same seed, same losses. The network beats the baseline.")

if not SMOKE:
    print("change one number   training  held-out")
    results = {"nothing": [score_train, score_held]}
    for name, change in {
        "epochs=1": {"epochs": 1},
        "epochs=100": {"epochs": 100},
        "hidden=4": {"hidden": 4},
        "rate=3.0": {"rate": 3.0},
    }.items():
        _, results[name] = score(**change)
    for name, (on_train, on_held) in results.items():
        print(f"{name:20s}{on_train:8.3f}{on_held:10.3f}")

    assert results["epochs=1"][1] < score_held - 0.1, "one epoch should be too short"
    assert results["hidden=4"][1] < score_held - 0.02, "4 units should be too few"
    assert results["rate=3.0"][1] < 0.5, "a rate of 3 should ruin the run"
    assert results["epochs=100"][0] > 0.98, "100 epochs should fit the examples"
print("All checks passed.")
# endregion
