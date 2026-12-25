# %% [markdown]
# # One explicit loop, three matching results
# You train the digit network of lesson 7 without writing a backward pass. Every step
# of the loop is visible, and the losses match a version written in NumPy.

# %%
# region data
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.datasets import load_digits
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

digits = load_digits()
rng = np.random.default_rng(8)
order = rng.permutation(len(digits.target))
X = digits.data[order].astype("float32") / 16  # ink: 0 is white, 1 is black
y = digits.target[order]
X_train, y_train, X_held, y_held = X[:1257], y[:1257], X[1257:], y[1257:]


def first_table(d, width):
    return rng.normal(0, 0.2, (d, width)).astype("float32")


# Made once, so that every version of the network can start in the same place.
start = [
    (first_table(64, 32), np.zeros(32, "float32")),  # W1 and b1
    (first_table(32, 10), np.zeros(10, "float32")),  # W2 and b2
]
print(f"{len(X_train)} pictures to train on, {len(X_held)} held out")
# endregion

# %%
# region batches
examples = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))


def shuffled_batches():
    dice = torch.Generator().manual_seed(8)  # every call repeats the same orders
    return DataLoader(examples, batch_size=32, shuffle=True, generator=dice)


batches = shuffled_batches()  # a new order each time you loop over it
sizes = [len(y_batch) for X_batch, y_batch in batches]
print(
    f"{len(batches)} batches: {sizes.count(32)} of 32 rows, the last one of {sizes[-1]}"
)


class DigitFiles(Dataset):
    """Pictures that stay in their files until somebody asks for one."""

    def __init__(self, folder):
        self.paths = sorted(Path(folder).glob("*.png"))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as picture:
            pixels = np.array(picture, dtype="float32") / 255
        label = int(self.paths[i].stem.split("_")[1])  # 0003_7.png holds a 7
        return torch.from_numpy(pixels.reshape(64)), label


folder = Path(tempfile.mkdtemp())
for i in range(20):
    pixels = np.rint(X_train[i].reshape(8, 8) * 255).astype("uint8")
    Image.fromarray(pixels).save(folder / f"{i:04d}_{y_train[i]}.png")

files = DigitFiles(folder)
X_files, y_files = next(iter(DataLoader(files, batch_size=8)))
gap_files = np.abs(X_files.numpy() - X_train[:8]).max()
print(
    f"{len(files)} files, first batch {tuple(X_files.shape)}, labels {y_files.tolist()}"
)
print(f"largest difference from the original pixels: {gap_files:.4f}")
# endregion


# %%
# region module
class DigitNet(nn.Module):
    def __init__(self):
        super().__init__()  # lets the module notice the layers below
        self.hidden = nn.Linear(64, 32)
        self.out = nn.Linear(32, 10)

    def forward(self, X):
        return self.out(torch.relu(self.hidden(X)))  # raw scores


def fresh_model():
    """A new DigitNet with the first weights from NumPy."""
    model = DigitNet()
    with torch.no_grad():  # copying is not a calculation to learn from
        for layer, (W, b) in zip((model.hidden, model.out), start):
            layer.weight.copy_(torch.from_numpy(W.T))  # Linear stores (out, in)
            layer.bias.copy_(torch.from_numpy(b))
    return model


model = fresh_model()
for name, w in model.named_parameters():
    print(f"{name:14s} {tuple(w.shape)}")
print("parameters:", sum(w.numel() for w in model.parameters()))
# endregion

# %%
# region train_step
loss_fn = nn.CrossEntropyLoss()  # takes raw scores and class numbers


def train_step(model, optimiser, X_batch, y_batch):
    optimiser.zero_grad()  # 1. clear the gradients of the last step
    scores = model(X_batch)  # 2. predict, while autograd records
    loss = loss_fn(scores, y_batch)  # 3. measure
    loss.backward()  # 4. walk back through the record and fill w.grad
    optimiser.step()  # 5. move every weight against its gradient
    return loss.detach()  # the number alone, without its record


optimiser = torch.optim.SGD(model.parameters(), lr=0.1)
X_batch, y_batch = torch.from_numpy(X_train[:32]), torch.from_numpy(y_train[:32])
before = model.hidden.weight.detach().clone()

print(f"a clueless model scores about ln(10) = {np.log(10):.3f}")
for step in range(1, 4):
    loss = train_step(model, optimiser, X_batch, y_batch)
    print(f"step {step}: loss {loss:.3f}")
    if step == 1:
        change = model.hidden.weight.detach() - before
        by_hand = -0.1 * model.hidden.weight.grad
        gap_step = (change - by_hand).abs().max().item()
        changed = (change != 0).sum().item()
blank = (X_batch == 0).all(dim=0).sum().item()
print(f"step 1 was -0.1 x gradient, within {gap_step:.0e}")
print(f"it moved {changed:,} of the {change.numel():,} weights of the first layer")
print(f"pixels that are blank in all 32 pictures: {blank}")

record = loss_fn(model(X_batch), y_batch)
record.backward()
try:
    record.backward()  # the record is gone after one use
except RuntimeError as error:
    second_call = str(error).split(" (")[0]
    print("backward again:", second_call)
# endregion


# %%
# region train
device = torch.device("cpu")  # on a graphics card: "cuda", or "mps" on a Mac


def train(model, batches, epochs, step_fn=train_step, rate=0.1):
    model.to(device)  # the weights move once
    optimiser = torch.optim.SGD(model.parameters(), lr=rate)
    losses = []
    for epoch in range(epochs):
        for X_batch, y_batch in batches:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            losses.append(step_fn(model, optimiser, X_batch, y_batch).item())
    return losses


whole = DataLoader(examples, batch_size=len(examples))  # one batch with every row
model = fresh_model()
every_row = next(iter(whole))


def loss_over_all_rows(model):
    with torch.no_grad():  # only a look, so record nothing
        return loss_fn(model(every_row[0]), every_row[1]).item()


print(
    f"five passes over the data   steps   loss at first {loss_over_all_rows(model):.2f}"
)
after = {}
for name, feed in (("one batch with every row", whole), ("batches of 32", batches)):
    model = fresh_model()
    losses = train(model, feed, epochs=5)
    after[name] = loss_over_all_rows(model)
    print(f"{name:27s} {len(losses):5d}   loss at the end {after[name]:.2f}")
# endregion


# %%
# region matches_numpy
def numpy_step(params, X, y, rate=0.1):
    """Lesson 7 in one function: forward, backward by hand, and the update."""
    W1, b1, W2, b2 = params
    z1 = X @ W1 + b1
    a1 = np.maximum(z1, 0)
    scores = a1 @ W2 + b2
    powers = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs = powers / powers.sum(axis=1, keepdims=True)
    rows = np.arange(len(y))
    loss = -np.log(probs[rows, y]).mean()

    grad_scores = probs.copy()
    grad_scores[rows, y] -= 1
    grad_scores /= len(y)
    grad_z1 = (grad_scores @ W2.T) * (z1 > 0)
    grads = X.T @ grad_z1, grad_z1.sum(0), a1.T @ grad_scores, grad_scores.sum(0)
    return [w - rate * grad for w, grad in zip(params, grads)], loss


cuts = range(32, 1257, 32)
pieces = [rows for _ in range(3) for rows in np.split(rng.permutation(1257), cuts)]
params = [w for pair in start for w in pair]
same = fresh_model()
optimiser = torch.optim.SGD(same.parameters(), lr=0.1)
gaps = []
print("step    NumPy  PyTorch")
for step, rows in enumerate(pieces[:100], start=1):
    X_batch, y_batch = X_train[rows], y_train[rows]
    params, by_hand = numpy_step(params, X_batch, y_batch)
    ours = train_step(
        same, optimiser, torch.from_numpy(X_batch), torch.from_numpy(y_batch)
    )
    gaps.append(abs(ours.item() - by_hand))
    if step in (1, 2, 10, 100):
        print(f"{step:4d} {by_hand:8.5f} {ours:8.5f}")
print(f"largest gap in 100 steps: {max(gaps):.0e}")
# endregion

# %%
# Drawing helper. The lesson page leaves it out: it teaches no new idea.
RED, BLUE = "#bd3216", "#0b5f8f"
plt.rcParams.update({"figure.figsize": (6.4, 4), "font.size": 12})


def draw_losses(cleared, piled):
    fig, ax = plt.subplots()
    ax.plot(range(1, len(piled) + 1), piled, color=RED, linewidth=1.5)
    ax.plot(range(1, len(cleared) + 1), cleared, color=BLUE, linewidth=2)
    ax.set(xlabel="step", ylabel="loss of the batch", ylim=(0, 6))
    ax.set_title("Without clearing, the loss soon jumps up")
    arrow = {"arrowstyle": "-", "color": "#46554d"}
    note = {"textcoords": "data", "arrowprops": arrow}
    peak = int(np.argmax(np.array(piled) > 4))
    ax.annotate("never cleared", (peak + 1, piled[peak]), (62, 5.2), color=RED, **note)
    ax.annotate("cleared each time", (12, cleared[11]), (12, 3.3), color=BLUE, **note)
    fig.set_label(
        "One line sinks steadily. The other falls faster at first, then "
        "jumps up again and again. The chart ends at a loss of 6."
    )
    plt.show()


# %%
# region stale_gradients
w = torch.tensor(3.0, requires_grad=True)
seen = []
for time in range(3):
    (w**2).backward()  # the slope of w * w is 2w, so 6
    seen.append(w.grad.item())
w.grad = None  # what zero_grad() does for every weight
(w**2).backward()
print("the slope is 6, and w.grad says", *seen, "| after clearing:", w.grad.item())


def careless_step(model, optimiser, X_batch, y_batch):
    loss = loss_fn(model(X_batch), y_batch)
    loss.backward()  # adds to everything that w.grad still holds
    optimiser.step()
    return loss.detach()


losses_cleared = train(fresh_model(), shuffled_batches(), epochs=5)
piled_model = fresh_model()  # the same start and the same batches
losses_piled = train(piled_model, shuffled_batches(), epochs=5, step_fn=careless_step)
for name, record in (("cleared", losses_cleared), ("never cleared", losses_piled)):
    last = np.mean(record[-10:])
    print(f"{name:14s} lowest loss {min(record):.2f}, last ten steps {last:.2f}")
draw_losses(losses_cleared, losses_piled)  # defined in the full file
# endregion


# %%
# region evaluate
def evaluate(model, batches):
    model.eval()  # some layers of later lessons behave differently now
    total, right, rows = 0.0, 0, 0
    with torch.inference_mode():  # record nothing
        for X_batch, y_batch in batches:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            scores = model(X_batch)
            total += loss_fn(scores, y_batch).item() * len(y_batch)  # undo the average
            right += (scores.argmax(dim=1) == y_batch).sum().item()
            rows += len(y_batch)
    model.train()  # back to training mode
    return total / rows, right / rows


held = TensorDataset(torch.from_numpy(X_held), torch.from_numpy(y_held))
held_batches = DataLoader(held, batch_size=32)
before = [w.detach().clone() for w in model.parameters()]
loss_held, score_held = evaluate(model, held_batches)
_, score_piled = evaluate(piled_model, held_batches)
moved = sum((w != old).sum().item() for w, old in zip(model.parameters(), before))

at_once, _ = evaluate(model, DataLoader(held, batch_size=len(held)))
print(f"held-out loss {loss_held:.4f} in batches, {at_once:.4f} with all rows at once")
print(f"held-out accuracy {score_held:.2f}, never cleared {score_piled:.2f}")
print("weights that moved during evaluation:", moved)


class DeeperNet(DigitNet):  # the change request: one more layer
    def __init__(self):
        super().__init__()
        self.middle = nn.Linear(32, 32)

    def forward(self, X):
        return self.out(torch.relu(self.middle(torch.relu(self.hidden(X)))))


torch.manual_seed(8)
deeper = DeeperNet()
train(deeper, shuffled_batches(), epochs=20)  # the same loop, not one line changed
_, score_deeper = evaluate(deeper, held_batches)
print(f"one more layer, 20 epochs: held-out accuracy {score_deeper:.2f}")
# endregion

# %%
# region save_load
path = folder / "digits.pt"
torch.save(model.state_dict(), path)  # names and numbers, not your Python class

restored = DigitNet()  # the class builds the shapes, with new random weights
X_look = torch.from_numpy(X_held)
with torch.inference_mode():
    wanted = model(X_look)
    print("same scores before loading:", torch.equal(restored(X_look), wanted))
    restored.load_state_dict(torch.load(path, map_location=device))
    exact = torch.equal(restored(X_look), wanted)
    print("same scores after loading: ", exact)
print("in the file:", *model.state_dict())
# endregion

# %%
# region checks
assert sizes == [32] * 39 + [9], "1,257 rows should give 39 full batches and one of 9"
assert gap_files < 0.003, "8-bit files should keep the pixels within half a level"
assert np.array_equal(y_files, y_train[:8]), "each file should keep its own label"
assert gap_step < 1e-6, "SGD should take the step from lesson 4"
assert blank * 32 <= change.numel() - changed < 1000, "a blank pixel moves no weight"
assert moved == 0, "evaluation should not touch the weights"
assert "second time" in second_call, "the record should be gone after one backward"
assert max(gaps) < 1e-4, "both versions should follow the same losses"
assert seen == [6, 12, 18] and w.grad == 6, "gradients should add up until cleared"
assert abs(loss_held - at_once) < 1e-4, "a short last batch should not change the loss"
assert exact, "a reloaded model should give the very same scores"
assert after["batches of 32"] < after["one batch with every row"] / 2, "more steps win"
assert score_held > 0.8, "five epochs should read most digits"
assert score_piled < score_held - 0.1, "old gradients should leave a worse model"
assert score_deeper > 0.8, "one more layer should train with the same loop"
print("All checks passed.")
# endregion
