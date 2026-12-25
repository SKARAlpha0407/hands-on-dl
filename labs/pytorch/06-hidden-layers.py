# %% [markdown]
# # From XOR to two moons
# You watch straight boundaries fail on a small pattern, put one bend between two
# layers in PyTorch, look at the folded space inside, and try several widths.

# %%
import os

SMOKE = os.environ.get("HODL_SMOKE") == "1"

# %%
# region data
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.datasets import make_moons
from torch import nn

plt.rcParams.update({"figure.figsize": (6.4, 4), "font.size": 12})
torch.set_num_threads(1)  # networks this small train faster on one core
rng = np.random.default_rng(6)


def to_tensors(X, y):
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y)


def make_xor(n):
    """Points in a square of four tiles, one tile around each corner of the puzzle."""
    X = rng.uniform(-0.5, 1.5, size=(n, 2))
    right, top = X[:, 0] > 0.5, X[:, 1] > 0.5
    return to_tensors(X, (right != top).astype(int))  # 1 if exactly one is true


X_train, y_train = make_xor(800)
X_held, y_held = make_xor(800)
for name, y in (("training", y_train), ("held-out", y_held)):
    print(f"{name}: {len(y)} points, {y.sum()} of them in class 1")
# endregion

# %%
# Drawing helpers. The lesson page leaves them out: they teach no new idea.
RED, BLUE, INK = "#bd3216", "#0b5f8f", "#17231e"


def draw_points(ax, X, y):
    for label, color, marker in ((0, BLUE, "o"), (1, RED, "^")):
        spots = np.asarray(X)[np.asarray(y) == label]
        ax.scatter(*spots.T, s=11, c=color, marker=marker)


def draw_choices(ax, model, X, y, title):
    """The class that the model picks at every place, with the points on top."""
    X = np.asarray(X)
    low, high = X.min(axis=0) - 0.1, X.max(axis=0) + 0.1
    grid = np.meshgrid(np.linspace(low[0], high[0], 200), np.linspace(low[1], high[1]))
    places = torch.tensor(np.stack(grid, axis=-1).reshape(-1, 2), dtype=torch.float32)
    with torch.no_grad():
        scores = model(places).numpy()
    lead = (scores[:, 1] - scores[:, 0]).reshape(grid[0].shape)
    ax.contourf(*grid, lead, levels=[-1e9, 0, 1e9], colors=["#dcecf5", "#fbe5df"])
    ax.contour(*grid, lead, levels=[0], colors=INK, linewidths=2)
    draw_points(ax, X, y)
    ax.set_title(title, fontsize=12)


def draw_xor(line, bent):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.2), layout="constrained")
    draw_choices(axes[0], line, X_held, y_held, "One layer: a straight cut")
    draw_choices(axes[1], bent, X_held, y_held, "With 16 hidden units: a bent one")
    for ax in axes:
        ax.set(xlabel="first input", ylabel="second input", aspect="equal")
    fig.set_label(
        "On the left a straight line cuts through all four tiles. On the right a bent "
        "boundary follows the edges of the tiles."
    )
    plt.show()


def draw_fold(X, y, a1):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.2), layout="constrained")
    draw_points(axes[0], X, y)
    draw_points(axes[1], a1, y)
    ends = np.array([-0.3, 1.3])
    axes[0].plot(ends, ends, "--", color=INK)
    axes[0].text(0.5, 0.56, "fold here", rotation=45, ha="center", va="center")
    axes[1].plot([0, 0.5], [0.5, 0], color=INK, linewidth=2)
    axes[1].text(0.3, 0.3, "one straight cut")
    axes[0].set(xlabel="first input", ylabel="second input", title="Before the fold")
    axes[1].set(xlabel="unit 1", ylabel="unit 2", title="What the hidden layer sees")
    for ax in axes:
        ax.set_aspect("equal")
    fig.set_label(
        "On the left, two classes sit on opposite corners. On the right, the fold has "
        "brought one class to the origin and spread the other along two arms, and a "
        "straight line separates them."
    )
    plt.show()


def draw_widths(tried):
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6), layout="constrained")
    for ax, width in zip(axes.flat, (1, 2, 4, 16)):
        # Choosing by the held-out points would make the picture too kind.
        on_training = [accuracy(m, X_moons[:500], y_moons[:500]) for m in tried[width]]
        model = tried[width][np.argmax(on_training)]
        units = "1 hidden unit" if width == 1 else f"{width} hidden units"
        draw_choices(ax, model, X_moons[500:], y_moons[500:], units)
    fig.set_label(
        "Two moons with the boundary of four networks. One hidden unit gives a "
        "straight line, two give a line with a bend, and 4 and 16 follow the gap "
        "between the moons."
    )
    plt.show()


# %%
# region one_layer_fails
def train(model, X, y, rate=0.3, size=32, epochs=5 if SMOKE else 120):
    weights = list(model.parameters())
    for epoch in range(epochs):
        for rows in torch.tensor(rng.permutation(len(y))).split(size):
            loss = F.cross_entropy(model(X[rows]), y[rows])
            slopes = torch.autograd.grad(loss, weights)  # the calculator of lesson 2
            with torch.no_grad():
                for w, slope in zip(weights, slopes):
                    w -= rate * slope  # the step of lesson 4
    return model


def accuracy(model, X, y):
    return (model(X).argmax(dim=1) == y).float().mean().item()


def try_starts(name, build, seeds=(0, 1000, 2000, 3000, 4000, 5000)):
    models = []
    for seed in seeds:
        torch.manual_seed(seed)  # decides the weights that it starts from
        models.append(train(build(), X_train, y_train))
    scores = [accuracy(model, X_held, y_held) for model in models]
    print(f"{name}:", " ".join(f"{score:.2f}" for score in scores))
    return models, scores


lines, line_scores = try_starts("one layer, six starts", lambda: nn.Linear(2, 2))

# Is the training to blame? Try 180 directions, with 200 places to cut in each.
angles = np.linspace(0, np.pi, 180, endpoint=False)
along = X_held.numpy() @ np.stack([np.cos(angles), np.sin(angles)])
above = along[..., None] > np.linspace(-2, 2.5, 200)
right = (above == y_held.numpy()[:, None, None]).mean(axis=0)
best_line = max(right.max(), 1 - right.min())
print(f"the best of 36,000 straight lines: {best_line:.2f}")
# endregion


# %%
# region stacked_linear_fails
def linear_stack():
    return nn.Sequential(
        nn.Linear(2, 16), nn.Linear(16, 16), nn.Linear(16, 16), nn.Linear(16, 2)
    )


stacks, stack_scores = try_starts("four layers, six starts", linear_stack)

# Multiply the four tables of weights, and carry the biases along.
W, b = torch.eye(2), torch.zeros(2)
for layer in stacks[0]:
    W1 = layer.weight.T  # PyTorch stores (out, in), and we write (in, out)
    W, b = W @ W1, b @ W1 + layer.bias

gap = (stacks[0](X_held) - (X_held @ W + b)).abs().max().item()
size = sum(w.numel() for w in stacks[0].parameters())
print(f"{size} parameters, and one layer with {W.numel() + b.numel()} does the same")
print("its scores differ by less than 0.0001:", gap < 0.0001)
# endregion

# %%
# region see_the_fold
# Units 1 and 2 fold along one diagonal, units 3 and 4 along the other.
W1 = torch.tensor([[1.0, -1.0, 1.0, -1.0], [-1.0, 1.0, 1.0, -1.0]])
b1 = torch.tensor([0.0, 0.0, -1.0, 1.0])


def folded(X):
    return F.relu(X @ W1 + b1)


corners = torch.tensor([[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
print("corner      the four hidden units")
for corner, a1 in zip(corners.tolist(), folded(corners).tolist()):
    print(f"{corner}  {a1}")

a1 = folded(X_held)
one_fold = a1[:, 0] + a1[:, 1]  # class 1 if this is above 0.5
two_folds = one_fold - a1[:, 2] - a1[:, 3]  # class 1 if this is above 0
near = (X_held - X_held.round()).abs().amax(dim=1) < 0.25  # close to a corner

hit = ((one_fold > 0.5) == y_held).float()
hit_two = ((two_folds > 0) == y_held).float()
print(f"one fold: {hit[near].mean():.2f} near the corners, {hit.mean():.2f} overall")
print(f"two folds: {hit_two.mean():.2f} overall")

draw_fold(X_held[near], y_held[near], a1[near][:, :2])  # defined in the full file
# endregion


# %%
# region hidden_layer
def mlp(width):
    return nn.Sequential(nn.Linear(2, width), nn.ReLU(), nn.Linear(width, 2))


_, few_scores = try_starts(" 4 hidden units, six starts", lambda: mlp(4))
bent, bent_scores = try_starts("16 hidden units, six starts", lambda: mlp(16))

for name, w in bent[0].named_parameters():
    print(f"{name:8s} {tuple(w.shape)}")
print("parameters:", sum(w.numel() for w in bent[0].parameters()))

draw_xor(lines[0], bent[0])
# endregion

# %%
# region activations
z = torch.tensor([-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0], requires_grad=True)
bends = {
    "sigmoid": torch.sigmoid,
    "tanh": torch.tanh,
    "relu": F.relu,
    "gelu": F.gelu,
}
print("z            ", " ".join(f"{value:6.0f}" for value in z.tolist()))
for name, bend in bends.items():
    a = bend(z)
    (slope,) = torch.autograd.grad(a.sum(), z)
    print(f"{name:7s} value", " ".join(f"{value:6.2f}" for value in a.tolist()))
    print("        slope", " ".join(f"{value:6.2f}" for value in slope.tolist()))
# endregion

# %%
# region equal_start
twins = mlp(16)
with torch.no_grad():
    for w in twins.parameters():
        w.fill_(0.1)  # every weight and every bias, the same number
train(twins, X_train, y_train)

units = twins[0].weight.detach()  # one row for each hidden unit
twin_gap = (units - units[0]).abs().max().item()
twin_score = accuracy(twins, X_held, y_held)
print("weights of unit 1: ", units[0].numpy().round(3))
print("weights of unit 16:", units[15].numpy().round(3))
print(f"largest difference between any two units: {twin_gap:.4f}")
print(f"held-out accuracy: {twin_score:.2f}")
# endregion

# %%
# region width
X_moons, y_moons = to_tensors(*make_moons(1000, noise=0.2, random_state=6))


def train_moons(width, seed):
    torch.manual_seed(seed)
    model = mlp(width) if width else nn.Linear(2, 2)
    return train(model, X_moons[:500], y_moons[:500])  # the other 500 are held out


tried, moon_scores = {}, {}
print("hidden units  parameters  held-out accuracy from six starts")
for width in (0, 1, 2, 4, 16, 64):
    models = [train_moons(width, seed) for seed in range(0, 6000, 1000)]
    tried[width] = models
    scores = [accuracy(model, X_moons[500:], y_moons[500:]) for model in models]
    moon_scores[width] = scores
    size = sum(w.numel() for w in models[0].parameters())
    print(f"{width:12d}  {size:10d}  ", " ".join(f"{score:.2f}" for score in scores))

draw_widths(tried)  # for each width, the start that did best in training
# endregion

# %%
# region checks
assert best_line < 0.75, "no straight line should come near 0.75"
assert max(line_scores) < 0.75, "one layer should fail on XOR"
assert max(stack_scores) < 0.75, "four linear layers should fail as well"
assert gap < 1e-4, "the stack should equal the single layer made from it"
assert hit[near].all(), "one fold should be right near every corner"
assert hit_two.all(), "two folds should be right in the whole square"
assert twin_gap < 1e-3, "units that start equal should stay equal"
assert twin_score < 0.8, "16 equal units should do no better than one"
if SMOKE:
    print("Smoke run: the checks that need full training are left out.")
else:
    assert min(bent_scores) > 0.95, "16 hidden units should solve XOR"
    assert min(few_scores) < 0.9, "4 units should get stuck from some start"
    margin = min(moon_scores[64]) - max(moon_scores[0])
    assert margin > 0.05, "64 units should beat a straight line from every start"
    assert max(moon_scores[16]) > 0.95, "16 units should follow the moons from some"
    for model, score in zip(tried[1], moon_scores[1]):
        if score < 0.6:
            assert (model[0](X_moons[:500]) <= 0).all(), (
                "it should be silent in training"
            )
print("All checks passed.")
# endregion
