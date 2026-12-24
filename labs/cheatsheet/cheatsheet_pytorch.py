# %% [markdown]
# # The PyTorch half of the cheatsheet
# Every block between "region" and "endregion" is on the
# cheatsheet page, next to its twin in cheatsheet_tensorflow.py.
# After a change, run labs/cheatsheet/run.py.

# %%
# region imports
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

print(torch.__version__)
# endregion

# %%
import os
import tempfile

os.chdir(
    tempfile.mkdtemp()
)  # the files saved below go here

# %%
# region seed
torch.manual_seed(0)  # weights, dropout, shuffling
np.random.seed(0)  # whatever NumPy draws

print(torch.rand(2))
# endregion

# %%
# region device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Move the model and every batch yourself.
layer = nn.Linear(4, 1).to(device)
batch = torch.zeros(2, 4, device=device)
print(layer(batch).shape)
# endregion

# %%
# region create
x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
zeros = torch.zeros(2, 3)
steps = torch.arange(0, 10, 2)

print(x.shape, x.dtype)
print(steps, steps.dtype)
# endregion

# %%
# region reshape
x = torch.arange(6.0).reshape(2, 3)

print(x.reshape(-1).shape)  # flatten
print(x.unsqueeze(0).shape)  # add an axis
print(x.mT.shape)  # swap the last two axes
print(torch.cat([x, x], dim=0).shape)  # join rows
# endregion

# %%
# region reduce
x = torch.tensor([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]])

print(x.sum(dim=0))  # one number per column
print(x.mean(dim=1, keepdim=True).shape)
print(x.argmax(dim=1))  # position of the largest
# endregion

# %%
# region convert
array = np.array([1, 2, 3])  # int64
x = torch.from_numpy(array).float()

print(x.dtype)
print(x.numpy())  # on the CPU, without a gradient
print(x.sum().item())  # one plain Python number
# endregion

# %%
# region gradient
w = torch.tensor(3.0, requires_grad=True)
loss = (w - 1) ** 2

loss.backward()  # adds the slope to w.grad
print(w.grad)
w.grad = None  # clear it before the next backward
# endregion

# %%
# region sequential
model = nn.Sequential(
    nn.Linear(4, 16),  # inputs, outputs
    nn.ReLU(),
    nn.Linear(16, 3),  # raw scores for 3 classes
)

print(model(torch.zeros(2, 4)).shape)
print(sum(p.numel() for p in model.parameters()))
# endregion


# %%
# region model-class
class Net(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()  # must come first
        self.hidden = nn.Linear(4, hidden)
        self.out = nn.Linear(hidden, 3)

    def forward(self, x):
        return self.out(F.relu(self.hidden(x)))


model = Net()
print(model(torch.zeros(2, 4)).shape)
# endregion

# %%
# region batches
from torch.utils.data import DataLoader, TensorDataset

rng = np.random.default_rng(0)
features = rng.normal(size=(600, 4)).astype("float32")
labels = features[:, :3].argmax(axis=1)  # 0, 1 or 2

data = TensorDataset(
    torch.tensor(features), torch.tensor(labels)
)
loader = DataLoader(data, batch_size=32, shuffle=True)

xb, yb = next(iter(loader))
print(xb.shape, yb.dtype, len(loader))
# endregion

# %%
# region loss-classes
scores = torch.tensor([[2.0, 0.0, -1.0]])
answer = torch.tensor([0])  # class numbers

# Takes raw scores and applies softmax itself.
loss_fn = nn.CrossEntropyLoss()
print(round(loss_fn(scores, answer).item(), 4))
# endregion

# %%
# region loss-yes-no
score = torch.tensor([1.5, -0.5])
answer = torch.tensor([1.0, 0.0])  # floats, same shape

loss_fn = nn.BCEWithLogitsLoss()
print(round(loss_fn(score, answer).item(), 4))
# endregion

# %%
# region loss-number
prediction = torch.tensor([2.0, 4.0])
answer = torch.tensor([3.0, 2.0])

print(nn.MSELoss()(prediction, answer))
print(nn.L1Loss()(prediction, answer))
# endregion

# %%
# region train
torch.manual_seed(0)
model = nn.Sequential(
    nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 3)
)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(5):
    model.train()
    for xb, yb in loader:
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
    print(epoch + 1, round(loss.item(), 3))  # last batch
# endregion

# %%
# region evaluate
test_x = torch.tensor(
    rng.normal(size=(200, 4)).astype("float32")
)
test_y = test_x[:, :3].argmax(dim=1)

model.eval()  # dropout off, batch norm frozen
with torch.inference_mode():  # no gradients kept
    scores = model(test_x)

print(
    f"{(scores.argmax(dim=1) == test_y).float().mean():.2f}"
)
# endregion

# %%
# region predict
with torch.inference_mode():
    chances = model(test_x[:1]).softmax(dim=1)

print(chances.sum().item() > 0.999)  # they add up to 1
print(chances.argmax(dim=1).shape)  # one class per row
# endregion

# %%
# region dropout
torch.manual_seed(0)
drop = nn.Dropout(0.5)  # a new layer is in training mode

print(drop(torch.ones(6)))
drop.eval()
print(drop(torch.ones(6)))
# endregion

# %%
# region weight-decay
optimizer = torch.optim.AdamW(
    model.parameters(), lr=1e-3, weight_decay=0.01
)

print(optimizer.defaults["weight_decay"])
# endregion

# %%
# region schedule
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=100
)

for step in range(50):
    optimizer.step()
    schedule.step()  # after optimizer.step()
print(round(schedule.get_last_lr()[0], 3))
# endregion

# %%
# region clip
loss_fn = nn.CrossEntropyLoss()
loss_fn(100 * model(xb), yb).backward()

# Between backward() and step(). Returns the old length.
before = nn.utils.clip_grad_norm_(
    model.parameters(), max_norm=1.0
)
after = nn.utils.get_total_norm(
    [p.grad for p in model.parameters()]
)
print(bool(before > 1), round(after.item(), 2))
# endregion

# %%
# region early-stopping
best, waited, patience = float("inf"), 0, 2

for epoch, loss in enumerate([0.9, 0.7, 0.8, 0.75, 0.6]):
    if loss < best:
        best, waited = loss, 0
        torch.save(model.state_dict(), "best.pt")
    else:
        waited += 1
        if waited == patience:
            break
print("stopped after epoch", epoch + 1, "best", best)
# endregion

# %%
# region convolution
images = torch.zeros(
    2, 3, 32, 32
)  # batch, channels, h, w

conv = nn.Conv2d(3, 8, kernel_size=3, padding="same")
pool = nn.MaxPool2d(2)
print(pool(F.relu(conv(images))).shape)
# endregion

# %%
# region embedding
words = torch.tensor(
    [[1, 2, 3], [4, 5, 0]]
)  # 0 is padding

embed = nn.Embedding(num_embeddings=10, embedding_dim=8)
print(embed(words).shape)  # batch, words, features
# endregion

# %%
# region lstm
sequence = torch.zeros(2, 5, 8)  # batch, steps, features

lstm = nn.LSTM(
    8, 16, batch_first=True
)  # default: steps first
every_step, (last, cell) = lstm(sequence)
print(every_step.shape, last[-1].shape)
# endregion

# %%
# region attention
tokens = torch.randn(1, 4, 8)
may_look = torch.ones(4, 4, dtype=torch.bool).tril()

attention = nn.MultiheadAttention(8, 2, batch_first=True)
out, weights = attention(
    tokens, tokens, tokens, attn_mask=~may_look
)  # here True means blocked
print(out.shape, weights[0, 0, 1:].sum().item())
# endregion

# %%
# region save
torch.save(model.state_dict(), "model.pt")  # weights only

copy = nn.Sequential(
    nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 3)
)
copy.load_state_dict(torch.load("model.pt"))
copy.eval()

print(torch.equal(copy(test_x), model(test_x)))
# endregion

# %%
# region freeze
for p in model[0].parameters():
    p.requires_grad = False

# Give the optimiser only what is left to train.
left = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.Adam(left)
print(sum(p.numel() for p in left))
# endregion

# %%
# region defaults
import inspect


def default(function, name):
    return (
        inspect.signature(function)
        .parameters[name]
        .default
    )


print("Whole numbers:", torch.tensor([1]).dtype)
sizes = nn.Conv2d(3, 8, 1)(torch.zeros(1, 3, 5, 6)).shape
print("Image layout:", {8: "channels first"}[sizes[1]])
bias = nn.Linear(4, 4).bias
print(
    "Starting bias:", "random" if bias.any() else "zeros"
)
print("Batch size:", default(DataLoader, "batch_size"))
print(
    "Shuffling:",
    "on" if default(DataLoader, "shuffle") else "off",
)
print("Batch norm momentum:", nn.BatchNorm1d(1).momentum)
print("Layer norm epsilon:", nn.LayerNorm(1).eps)
print(
    "SGD learning rate:", default(torch.optim.SGD, "lr")
)
print("Adam epsilon:", default(torch.optim.Adam, "eps"))
print(
    "AdamW weight decay:",
    default(torch.optim.AdamW, "weight_decay"),
)
print("LeakyReLU slope:", nn.LeakyReLU().negative_slope)
steps = len(nn.LSTM(1, 1)(torch.zeros(3, 1))[0])
print("LSTM returns:", {3: "every step"}[steps])
spread = torch.tensor([1.0, 2.0, 3.0, 4.0]).std()
print(
    "Standard deviation of 1, 2, 3, 4:", f"{spread:.3f}"
)
# endregion

# %%
# region checks
assert (
    scores.argmax(dim=1) == test_y
).float().mean() > 0.85
assert best == 0.7
# endregion
