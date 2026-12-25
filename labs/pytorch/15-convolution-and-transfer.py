# %% [markdown]
# # Shapes anywhere in the picture
# A dense network and a smaller convolutional one look at noisy shapes that move
# around. Then the trained body learns four new shapes from five labels each.

# %%
def draw_pictures():
    fig, axes = plt.subplots(2, 4, figsize=(4.3, 2.8), layout="constrained")
    for ax, (k, name) in zip(axes.flat, enumerate(OLD)):
        ax.imshow(X_train[y_train == k][0], cmap="Greys")
        ax.set_title(name, fontsize=14)
        ax.set(xticks=[], yticks=[])
    fig.set_label("One noisy picture of each of the eight shapes, at various places.")
    plt.show()


# %%
def draw_maps():
    fig, axes = plt.subplots(2, 2, figsize=(4.3, 4.6), layout="constrained")
    for row, (name, x) in enumerate([("plus", here), ("moved", there)]):
        axes[row, 0].imshow(x, cmap="Greys")
        axes[row, 0].set_title(name, fontsize=14)
        axes[row, 1].imshow(shown[row], cmap="Greys")
        axes[row, 1].set_title("its map", fontsize=14)
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
    fig.set_label("When the plus moves, the bright cells of its feature map move too.")
    plt.show()


# %%
# region data
import copy

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v2

torch.manual_seed(15)
rng = np.random.default_rng(15)


def stamp(rows):
    """A 7 by 7 shape written as text: # is ink."""
    return np.array([[c == "#" for c in row] for row in rows.split()], "float32")


OLD = {
    "plus": "...#... ...#... ...#... ####### ...#... ...#... ...#...",
    "cross": "#.....# .#...#. ..#.#.. ...#... ..#.#.. .#...#. #.....#",
    "square": "####### #.....# #.....# #.....# #.....# #.....# #######",
    "diamond": "...#... ..#.#.. .#...#. #.....# .#...#. ..#.#.. ...#...",
    "tee": "####### ...#... ...#... ...#... ...#... ...#... ...#...",
    "ell": "#...... #...... #...... #...... #...... #...... #######",
    "bars": "####### ....... ....... ####### ....... ....... #######",
    "slash": "......# .....#. ....#.. ...#... ..#.... .#..... #......",
}
NEW = {
    "aitch": "#.....# #.....# #.....# ####### #.....# #.....# #.....#",
    "cup": "#.....# #.....# #.....# #.....# #.....# #.....# #######",
    "zed": "####### .....#. ....#.. ...#... ..#.... .#..... #######",
    "arrow": "...#... ..###.. .#.#.#. #..#..# ...#... ...#... ...#...",
}


def make(shapes, per_class, low=0, high=13):
    """Noisy 20 by 20 pictures. The top left corner of a shape is in low..high."""
    stamps = [stamp(rows) for rows in shapes.values()]
    y = rng.permutation(np.repeat(np.arange(len(stamps)), per_class))
    X = rng.normal(0, 0.25, (len(y), 20, 20)).astype("float32")
    for picture, label in zip(X, y):
        row, column = rng.integers(low, high + 1, 2)
        picture[row : row + 7, column : column + 7] += stamps[label]
    return X, y


X_train, y_train = make(OLD, 500)  # shapes anywhere
X_test, y_test = make(OLD, 125)
X_corner, y_corner = make(OLD, 500, 0, 4)  # shapes near the top left only
X_near, y_near = make(OLD, 125, 0, 4)
X_far, y_far = make(OLD, 125, 9, 13)  # shapes near the bottom right
print(
    f"{len(y_train)} pictures of {len(OLD)} shapes to train on, {len(y_test)} to test"
)
draw_pictures()
# endregion


# %%
# region dense_baseline
def tensor(X):
    return torch.from_numpy(X).unsqueeze(1)  # (n, channels, rows, columns)


def train(model, X, y, epochs, rate, body=None):
    """Adam on batches of 64. A frozen body stays in evaluation mode."""
    weights = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.Adam(weights, lr=rate)
    X, y = tensor(X), torch.from_numpy(y)
    for epoch in range(epochs):
        model.train()
        if body is not None:
            body.eval()  # train() switched it back on, with its averages
        for rows in torch.randperm(len(y)).split(64):
            optimiser.zero_grad()
            F.cross_entropy(model(X[rows]), y[rows]).backward()
            optimiser.step()
    return model


def score(model, X, y):
    model.eval()
    with torch.no_grad():
        return float((model(tensor(X)).argmax(1).numpy() == y).mean())


def count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_dense():
    return nn.Sequential(
        nn.Flatten(), nn.Linear(400, 128), nn.ReLU(), nn.Linear(128, 8)
    )


corner = train(build_dense(), X_corner, y_corner, 10, 0.003)
dense_near = score(corner, X_near, y_near)
dense_far = score(corner, X_far, y_far)
dense = train(build_dense(), X_train, y_train, 15, 0.003)
dense_all = score(dense, X_test, y_test)
print(f"dense network, {count(dense):,} parameters")
print(f"trained top left, tested top left:     {dense_near:.2f}")
print(f"trained top left, tested bottom right: {dense_far:.2f}")
print(f"trained anywhere, tested anywhere:     {dense_all:.2f}")
# endregion

# %%
# region convolve_by_hand
picture = np.array([[0, 0, 1, 1, 1]] * 5, "float32")  # dark left, bright right
edge = np.array([[-1, 0, 1]] * 3, "float32")


def convolve(picture, filt):
    k = len(filt)
    out = np.zeros((len(picture) - k + 1, len(picture[0]) - k + 1), "float32")
    for row in range(out.shape[0]):
        for column in range(out.shape[1]):
            patch = picture[row : row + k, column : column + k]
            out[row, column] = np.sum(patch * filt)  # a dot product
    return out


by_loops = convolve(picture, edge)
by_library = F.conv2d(
    torch.from_numpy(picture)[None, None], torch.from_numpy(edge)[None, None]
)[0, 0].numpy()
print("feature map from the loops:")
print(by_loops.astype(int))
print("the library agrees:", np.array_equal(by_loops, by_library))
# endregion


# %%
# region cnn
def block(channels_in, channels_out):
    return [
        nn.Conv2d(channels_in, channels_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    ]


def build_cnn(classes=8):
    body = nn.Sequential(
        *block(1, 16),
        *block(16, 32),
        *block(32, 64),
        nn.AdaptiveMaxPool2d(1),  # the largest value of each map, wherever it is
        nn.Flatten(),
    )
    return nn.Sequential(body, nn.Linear(64, classes))


corner = train(build_cnn(), X_corner, y_corner, 10, 0.01)
cnn_near = score(corner, X_near, y_near)
cnn_far = score(corner, X_far, y_far)
cnn = train(build_cnn(), X_train, y_train, 12, 0.01)
cnn_all = score(cnn, X_test, y_test)
print(f"convolutional network, {count(cnn):,} parameters")
print(f"trained top left, tested top left:     {cnn_near:.2f}")
print(f"trained top left, tested bottom right: {cnn_far:.2f}")
print(f"trained anywhere, tested anywhere:     {cnn_all:.2f}")
print("shape of one batch:", tuple(tensor(X_test[:5]).shape))
# endregion

# %%
# region feature_maps
# One clean plus, and the same plus 4 cells further down and to the right.
here = np.zeros((20, 20), "float32")
here[5:12, 5:12] = stamp(OLD["plus"])
there = np.roll(here, (4, 4), (0, 1))
first_layer = cnn[0][:3]  # convolution, batch norm, ReLU
cnn.eval()
with torch.no_grad():
    maps = first_layer(tensor(np.stack([here, there])))
    features = cnn[0](tensor(np.stack([here, there])))
moved = torch.roll(maps[0], (4, 4), (1, 2))
map_gap = float((moved - maps[1])[:, 1:-1, 1:-1].abs().max())
change = float(abs(features[0] - features[1]).mean())
size = float(abs(features).mean())
print("maps of the first layer:", tuple(maps.shape[1:]))
print(f"moved maps minus maps of the moved picture: {map_gap:.4f}")
print(f"64 features: average size {size:.2f}, average change {change:.2f}")
strongest = int(maps[0].amax((1, 2)).argmax())
shown = [maps[0, strongest].numpy(), maps[1, strongest].numpy()]
draw_maps()
# endregion


# %%
# region freeze
X_shapes, y_shapes = make(NEW, 100)  # the new test set
draws = [make(NEW, 5) for draw in range(4)]  # 20 labels each


def replace_head(model, classes):
    body = copy.deepcopy(model[0])
    return nn.Sequential(body, nn.Linear(64, classes))


def freeze(model):
    for p in model[0].parameters():
        p.requires_grad = False


def snapshot(body):
    return [v.clone() for v in body.state_dict().values()]  # weights and averages


fresh, heads, models, body_change = [], [], [], 0.0
for X_few, y_few in draws:
    scratch = train(build_cnn(4), X_few, y_few, 120, 0.01)
    fresh.append(score(scratch, X_shapes, y_shapes))
    model = replace_head(cnn, 4)
    freeze(model)
    before = snapshot(model[0])
    train(model, X_few, y_few, 80, 0.01, body=model[0])
    after = snapshot(model[0])
    body_change += sum(float((a - b).abs().sum()) for a, b in zip(after, before))
    heads.append(score(model, X_shapes, y_shapes))
    models.append(model)

print(f"trainable with a frozen body: {count(models[0])}")
print("draw        fresh start   new head")
for i, (a, b) in enumerate(zip(fresh, heads)):
    print(f"{i + 1}           {a:.3f}         {b:.3f}")
print(f"average     {np.mean(fresh):.3f}         {np.mean(heads):.3f}")
print(f"change in the frozen body: {body_change:.1f}")

# The same frozen weights, but the body left in training mode.
leaky = replace_head(cnn, 4)
freeze(leaky)
averages = leaky[0][1].running_mean.clone()
train(leaky, *draws[0], 5, 0.01)
drift = float((leaky[0][1].running_mean - averages).abs().max())
print(f"in training mode a stored average moves by {drift:.3f}")
# endregion

# %%
# region fine_tune
tuned = []
for model, (X_few, y_few) in zip(models, draws):
    for p in model[0].parameters():
        p.requires_grad = True
    averages = model[0][1].running_mean.clone()
    train(model, X_few, y_few, 40, 0.0003, body=model[0])  # a far smaller rate
    assert torch.equal(averages, model[0][1].running_mean)
    tuned.append(score(model, X_shapes, y_shapes))

print(f"trainable after unfreezing: {count(models[0]):,}")
print(f"fresh start  {np.mean(fresh):.3f}")
print(f"new head     {np.mean(heads):.3f}")
print(f"fine-tuned   {np.mean(tuned):.3f}")
# endregion

# %%
# region real_backbone
backbone = mobilenet_v2(weights=None)  # the layout only: no trained weights
backbone.classifier[1] = nn.Linear(1280, 4)
for p in backbone.features.parameters():
    p.requires_grad = False

# What this backbone expects: 3 channels first, red green blue, scaled like ImageNet.
grey = torch.from_numpy(np.clip(X_shapes[:2], 0, 1)).unsqueeze(1)
big = F.interpolate(grey, size=(224, 224)).repeat(1, 3, 1, 1)
mean = torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
spread = torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
ready = (big - mean) / spread
backbone.eval()
with torch.no_grad():
    out = backbone(ready)
print("input:", tuple(ready.shape), f"from {ready.min():.2f} to {ready.max():.2f}")
print("output:", tuple(out.shape))
total = sum(p.numel() for p in backbone.parameters())
print(f"parameters: {total:,}, of which {count(backbone):,} still train")
# endregion

# %%
# region checks
assert dense_near - dense_far > 0.4, "the dense network should fail on moved shapes"
assert cnn_far > dense_far + 0.4, "the convolutional network should cope"
assert cnn_all > dense_all + 0.08 and count(cnn) < count(dense)
assert np.array_equal(by_loops, by_library)
assert map_gap < 1e-4 and change < 0.2 * size
assert body_change == 0 and drift > 0.001
assert np.mean(heads) > np.mean(fresh) + 0.03
assert np.mean(tuned) > np.mean(fresh) + 0.05
assert count(backbone) == 5124
print("All checks passed.")
# endregion
