# %% [markdown]
# # Thirty layers deep
# A deep digit network with a poor start stays at chance. You measure why, then repair
# it with better first weights, batch norm and skip connections.

# %%
# region data
import copy

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import load_digits
from torch import nn

digits = load_digits()
rng = np.random.default_rng(13)
order = rng.permutation(len(digits.target))
X = digits.data[order].astype("float32") / 16
y = digits.target[order]
X_train, y_train, X_held, y_held = X[:1257], y[:1257], X[1257:], y[1257:]

DEPTH, WIDTH = 30, 64
# Standard normal numbers, made once. Each start only multiplies them by its spread,
# so every network in this lab begins from the same dice.
draws = [rng.standard_normal((WIDTH, WIDTH)).astype("float32") for _ in range(31)]
last_draw = rng.standard_normal((WIDTH, 10)).astype("float32")
orders = [rng.permutation(len(X_train)) for _ in range(10)]  # 10 epochs
print(f"{len(X_train)} pictures to train on, {len(X_held)} held out")
# endregion


# %%
# region plain_deep_net
def linear(draw, spread):
    """A layer whose weights are the given dice times `spread`, with zero biases."""
    layer = nn.Linear(*draw.shape)
    with torch.no_grad():
        layer.weight.copy_(torch.from_numpy(draw.T * spread))  # stored (out, in)
        layer.bias.zero_()
    return layer


class Block(nn.Module):
    def __init__(self, draw, spread, norm, skip):
        super().__init__()
        self.linear = linear(draw, spread)
        self.norm = nn.BatchNorm1d(WIDTH) if norm else nn.Identity()
        self.skip = skip

    def forward(self, a):
        out = torch.relu(self.norm(self.linear(a)))
        return a + out if self.skip else out  # the skip adds the input back


def build(start="poor", norm=False, skip=False):
    """64 pictures values, then DEPTH blocks of WIDTH neurons, then 10 raw scores."""
    spread = 0.02 if start == "poor" else np.sqrt(2 / WIDTH).astype("float32")
    first = nn.Sequential(linear(draws[0], spread), nn.ReLU())
    blocks = [Block(d, spread, norm, skip) for d in draws[1 : DEPTH + 1]]
    return nn.Sequential(first, *blocks, linear(last_draw, spread))


loss_fn = nn.CrossEntropyLoss()


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        right = model(torch.from_numpy(X)).argmax(1).numpy() == y
    model.train()
    return right.mean()


def train(model):
    optimiser = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    for order in orders:
        for start in range(0, len(order), 64):
            rows = order[start : start + 64]
            optimiser.zero_grad()
            scores = model(torch.from_numpy(X_train[rows]))
            loss_fn(scores, torch.from_numpy(y_train[rows])).backward()
            optimiser.step()
    return accuracy(model, X_held, y_held)


plain = build()
score = train(plain)
print("parameters:", f"{sum(w.numel() for w in plain.parameters()):,}")
print(f"poor start, 10 epochs of Adam: held-out accuracy {score:.2f}")
print(f"chance with 10 digits: {1 / 10:.2f}")
# endregion


# %%
# Drawing helper. The lesson page leaves it out: it teaches no new idea.
RED, BLUE, GREEN = "#bd3216", "#0b5f8f", "#23702f"
plt.rcParams.update({"figure.figsize": (4.3, 3.6), "font.size": 14})


def draw_signals(act, grad, title, label):
    fig, axes = plt.subplots(2, 1, figsize=(4.3, 5.6), sharex=True)
    for ax, values, name, colour in zip(
        axes, (act, grad), ("spread of activations", "gradient arriving"), (BLUE, RED)
    ):
        ax.semilogy(range(1, len(values) + 1), values, color=colour, linewidth=2.5)
        ax.set_title(name)
    axes[1].set_xlabel("layer")
    fig.suptitle(title, fontsize=14)
    fig.set_label(label)
    fig.tight_layout()
    plt.show()


# %%
# region signals
def measure(model):
    """Three sizes for each block: signal up, gradient down, gradient of the weights."""
    model = copy.deepcopy(model)  # batch norm would remember this batch
    a, seen = torch.from_numpy(X_train[:256]), []
    for layer in model[:-1]:  # the first layer and the 30 blocks
        a = layer(a)
        a.retain_grad()  # keep the gradient that arrives here on the way back
        seen.append(a)
    loss_fn(model[-1](a), torch.from_numpy(y_train[:256])).backward()

    def size(g):  # float32 would round 1e-30 squared to 0
        return g.double().norm().item()

    act = [a.double().std().item() for a in seen[1:]]
    down = [size(a.grad) for a in seen[1:]]
    return act, down, [size(block.linear.weight.grad) for block in model[1:-1]]


act_poor, down_poor, grad_poor = measure(build())
print("layer   signal up   gradient down   weight gradient")
for i in (0, 4, 9, 19, 29):
    print(f"{i + 1:5d} {act_poor[i]:11.1e} {down_poor[i]:15.1e} {grad_poor[i]:17.1e}")
draw_signals(  # defined in the full file
    act_poor,
    down_poor,
    "The signal fades going up,\nthe gradient going down",
    "With the poor start, the activations shrink from layer 1 to layer 30, and the "
    "gradient shrinks from layer 30 to layer 1, each by more than 20 powers of ten",
)
# endregion


# %%
# region initialise
def spread_after(scale, activation, layers=30):
    """Send 256 pictures through `layers` random layers and measure what arrives."""
    a = X_train[:256]
    dice = np.random.default_rng(1)
    for layer in range(layers):
        a = activation(a @ (dice.standard_normal((64, 64)) * scale))
    return a.std()


print("spread after 30 layers of 64 inputs")
print("start                  ReLU      tanh")
for name, scale in (
    ("poor, spread 0.02", 0.02),
    ("Xavier, var 1/64", np.sqrt(2 / (64 + 64))),
    ("He, var 2/64", np.sqrt(2 / 64)),
):
    relu = spread_after(scale, lambda z: np.maximum(z, 0))
    print(f"{name:18s} {relu:9.1e} {spread_after(scale, np.tanh):9.1e}")

he_net = build(start="he")
act, down, _ = measure(he_net)
print(f"He network: spread {act[0]:.2f} at layer 1, {act[-1]:.2f} at layer 30")
print(f"He network: gradient {down[0]:.1e} at layer 1, {down[-1]:.1e} at layer 30")
he_score = train(he_net)
print(f"He start, trained: held-out accuracy {he_score:.2f}")
# endregion


# %%
# region normalise
table = torch.tensor([[1.0, 10.0, 100.0], [3.0, 30.0, 500.0]])  # 2 rows, 3 features
batch = nn.BatchNorm1d(3, affine=False)(table)  # down each column
layer = nn.LayerNorm(3, elementwise_affine=False)(table)  # along each row
for name, out in (("batch norm", batch), ("layer norm", layer)):
    print(name, np.round(out.numpy().astype(float), 2).tolist())

norm_net = build(norm=True)
norm_act, norm_down, _ = measure(norm_net)
print(f"poor start with batch norm: spread {norm_act[-1]:.2f} at layer 30")
print(f"gradient {norm_down[0]:.1e} at layer 1, {norm_down[-1]:.1e} at layer 30")
norm_score = train(norm_net)
print(f"trained: held-out accuracy {norm_score:.2f}")
# endregion


# %%
# region skip
skip_net = build(skip=True)
skip_act, skip_down, _ = measure(skip_net)
print(f"poor start with skips: gradient {skip_down[0]:.1e} at layer 1")
skip_score = train(skip_net)
print(f"trained: held-out accuracy {skip_score:.2f}")

he_skip = build(start="he", skip=True)
he_skip_act, _, _ = measure(he_skip)
print("He start with skips, before training")
for layer in (1, 10, 20, 30):
    print(f"  layer {layer:2d}: spread {he_skip_act[layer - 1]:9.1e}")
held_act, _, _ = measure(build(start="he", norm=True, skip=True))
print(f"with batch norm as well: spread {held_act[-1]:.1f} at layer 30")

probe = copy.deepcopy(he_skip)
loss_fn(
    probe(torch.from_numpy(X_train[:64])), torch.from_numpy(y_train[:64])
).backward()
before = nn.utils.clip_grad_norm_(probe.parameters(), max_norm=1.0)
after = torch.cat([w.grad.flatten() for w in probe.parameters()]).norm()
print(f"clipping: whole gradient {before:.1e} long, after clipping {after:.2f}")
he_skip_score = train(he_skip)
print(f"He start with skips, trained: held-out accuracy {he_skip_score:.2f}")
# endregion

# %%
# region compare
poor_score = accuracy(plain, X_held, y_held)
results = {("poor", "plain"): poor_score, ("he", "plain"): he_score}
results["poor", "norm"] = norm_score
results["poor", "skip"] = skip_score
results["he", "skip"] = he_skip_score
for start in ("poor", "he"):
    net = build(start=start, norm=True, skip=True)
    results[start, "both"] = train(net)
    if start == "he":
        best = net  # kept for the next section

print("held-out accuracy     poor start   He start")
for key, name in (
    ("plain", "plain"),
    ("norm", "batch norm"),
    ("skip", "skips"),
    ("both", "batch norm and skips"),
):
    he = results.get(("he", key))
    he = "not run" if he is None else f"{he:.2f}"
    print(f"{name:21s} {results['poor', key]:10.2f} {he:>10s}")
# endregion


# %%
# region mode_mistake
def accuracy_in_batches(model, rows, training):
    """Accuracy over batches of 54 rows, in the order `rows` gives."""
    model = copy.deepcopy(model)  # training mode changes the stored averages
    model.train(training)
    right = 0
    with torch.no_grad():
        for part in np.split(rows, 10):
            guess = model(torch.from_numpy(X_held[part])).argmax(1).numpy()
            right += (guess == y_held[part]).sum()
    return right / len(rows)


mixed = np.arange(540)  # already in random order
by_digit = np.argsort(y_held, kind="stable")  # all the 0s first, then the 1s
right = {}
for mode, training in (("evaluation", False), ("training", True)):
    for kind, rows in (("mixed", mixed), ("sorted", by_digit)):
        right[f"{mode} mode, {kind}"] = accuracy_in_batches(best, rows, training)
for name, value in right.items():
    print(f"{name:24s} {value:.2f}")
# endregion

# %%
# region checks
assert results["poor", "plain"] < 0.2, "the poor start should stay near chance"
assert results["poor", "norm"] < 0.85, "batch norm alone should not be enough"
assert results["poor", "skip"] > results["poor", "norm"], "skips should do more"
assert results["poor", "skip"] > 0.85, "skips should rescue the poor start"
assert results["he", "both"] > 0.85, "He, batch norm and skips should work"
assert results["he", "plain"] > 0.5, "He alone should learn"
assert results["he", "skip"] < 0.7, "He with skips and no norm should fail"
assert he_skip_act[-1] > 1000 * he_skip_act[0], "the signal should blow up"
assert right["evaluation mode, sorted"] > 0.85
assert right["training mode, sorted"] < 0.6, "one digit per batch should hurt"
assert down_poor[0] < 1e-6 * down_poor[-1], "the gradient should vanish"
print("all checks passed")
# endregion
