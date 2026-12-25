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

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(15)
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
    return X[..., None]  # (n, rows, columns, channels)


def train(model, X, y, epochs, rate):
    """Adam on batches of 64. Compile reads `trainable`, so call it every time."""
    loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    model.compile(keras.optimizers.Adam(rate), loss)
    model.fit(tensor(X), y, batch_size=64, epochs=epochs, verbose=0)
    return model


def score(model, X, y):
    return float((model.predict(tensor(X), verbose=0).argmax(1) == y).mean())


def count(model):
    return sum(int(np.prod(w.shape)) for w in model.trainable_weights)


def build_dense():
    return keras.Sequential(
        [
            keras.Input((20, 20, 1)),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dense(8),
        ]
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
by_library = tf.nn.conv2d(
    picture[None, :, :, None], edge[:, :, None, None], strides=1, padding="VALID"
)[0, :, :, 0].numpy()
print("feature map from the loops:")
print(by_loops.astype(int))
print("the library agrees:", np.array_equal(by_loops, by_library))
# endregion


# %%
# region cnn
def block(channels):
    return [
        layers.Conv2D(channels, 3, padding="same", use_bias=False),
        layers.BatchNormalization(momentum=0.9),
        layers.ReLU(),
        layers.MaxPooling2D(2),
    ]


def assemble(body, classes, frozen=False):
    inputs = keras.Input((20, 20, 1))
    # training=False keeps batch norm on its stored averages.
    features = body(inputs, training=False) if frozen else body(inputs)
    return keras.Model(inputs, layers.Dense(classes)(features))


def build_cnn(classes=8):
    body = keras.Sequential(
        [
            keras.Input((20, 20, 1)),
            *block(16),
            *block(32),
            *block(64),
            layers.GlobalMaxPooling2D(),  # the largest value of each map
        ],
        name="body",
    )
    return assemble(body, classes)


corner = train(build_cnn(), X_corner, y_corner, 10, 0.01)
cnn_near = score(corner, X_near, y_near)
cnn_far = score(corner, X_far, y_far)
cnn = train(build_cnn(), X_train, y_train, 12, 0.01)
cnn_all = score(cnn, X_test, y_test)
print(f"convolutional network, {count(cnn):,} parameters")
print(f"trained top left, tested top left:     {cnn_near:.2f}")
print(f"trained top left, tested bottom right: {cnn_far:.2f}")
print(f"trained anywhere, tested anywhere:     {cnn_all:.2f}")
print("shape of one batch:", tensor(X_test[:5]).shape)
# endregion

# %%
# region feature_maps
# One clean plus, and the same plus 4 cells further down and to the right.
here = np.zeros((20, 20), "float32")
here[5:12, 5:12] = stamp(OLD["plus"])
there = np.roll(here, (4, 4), (0, 1))
body = cnn.get_layer("body")
# Convolution, batch norm, ReLU.
first_layer = keras.Sequential(body.layers[:3])
both = tensor(np.stack([here, there]))
maps = first_layer(both, training=False).numpy()
features = body(both, training=False).numpy()
moved = np.roll(maps[0], (4, 4), (0, 1))
map_gap = float(np.abs(moved - maps[1])[1:-1, 1:-1].max())
change = float(abs(features[0] - features[1]).mean())
size = float(abs(features).mean())
print("maps of the first layer:", maps.shape[1:])
print(f"moved maps minus maps of the moved picture: {map_gap:.4f}")
print(f"64 features: average size {size:.2f}, average change {change:.2f}")
strongest = int(maps[0].max((0, 1)).argmax())
shown = [maps[0, :, :, strongest], maps[1, :, :, strongest]]
draw_maps()
# endregion


# %%
# region freeze
X_shapes, y_shapes = make(NEW, 100)  # the new test set
draws = [make(NEW, 5) for draw in range(4)]  # 20 labels each


def replace_head(model, classes, frozen=True):
    body = keras.models.clone_model(model.get_layer("body"))
    body.set_weights(model.get_layer("body").get_weights())
    body.trainable = not frozen
    return assemble(body, classes, frozen)


def snapshot(model):
    return model.get_layer("body").get_weights()  # weights and averages


fresh, heads, models, body_change = [], [], [], 0.0
for X_few, y_few in draws:
    scratch = train(build_cnn(4), X_few, y_few, 120, 0.01)
    fresh.append(score(scratch, X_shapes, y_shapes))
    model = replace_head(cnn, 4)
    before = snapshot(model)
    train(model, X_few, y_few, 80, 0.01)
    after = snapshot(model)
    body_change += sum(float(np.abs(a - b).sum()) for a, b in zip(after, before))
    heads.append(score(model, X_shapes, y_shapes))
    models.append(model)

print(f"trainable with a frozen body: {count(models[0])}")
print("draw        fresh start   new head")
for i, (a, b) in enumerate(zip(fresh, heads)):
    print(f"{i + 1}           {a:.3f}         {b:.3f}")
print(f"average     {np.mean(fresh):.3f}         {np.mean(heads):.3f}")
print(f"change in the frozen body: {body_change:.1f}")

# The same frozen weights, but the body left in training mode.
leaky = replace_head(cnn, 4, frozen=False)
norm = leaky.get_layer("body").layers[1]
averages = norm.moving_mean.numpy()
for step in range(5):
    leaky(tensor(draws[0][0]), training=True)  # a forward pass is enough
drift = float(np.abs(norm.moving_mean.numpy() - averages).max())
print(f"in training mode a stored average moves by {drift:.3f}")
# endregion

# %%
# region fine_tune
tuned = []
for model, (X_few, y_few) in zip(models, draws):
    body = model.get_layer("body")
    body.trainable = True  # the call with training=False stays as it was
    averages = body.layers[1].moving_mean.numpy()
    train(model, X_few, y_few, 40, 0.0003)  # a far smaller rate
    assert np.array_equal(averages, body.layers[1].moving_mean.numpy())
    tuned.append(score(model, X_shapes, y_shapes))

print(f"trainable after unfreezing: {count(models[0]):,}")
print(f"fresh start  {np.mean(fresh):.3f}")
print(f"new head     {np.mean(heads):.3f}")
print(f"fine-tuned   {np.mean(tuned):.3f}")
# endregion

# %%
# region real_backbone
backbone = keras.applications.MobileNetV2(
    input_shape=(224, 224, 3), include_top=False, pooling="avg", weights=None
)  # the layout only: no trained weights
backbone.trainable = False
inputs = keras.Input((224, 224, 3))
new_head = layers.Dense(4)(backbone(inputs, training=False))
model = keras.Model(inputs, new_head)

# What this backbone expects: 3 channels last, red green blue, from -1 to 1.
grey = np.clip(X_shapes[:2], 0, 1)[..., None]
big = tf.image.resize(grey, (224, 224), method="nearest")
rgb = np.repeat(big.numpy(), 3, axis=-1) * 255
ready = keras.applications.mobilenet_v2.preprocess_input(rgb)
out = model.predict(ready, verbose=0)
print("input:", ready.shape, f"from {ready.min():.2f} to {ready.max():.2f}")
print("output:", out.shape)
print(f"parameters: {model.count_params():,}, of which {count(model):,} still train")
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
assert count(model) == 5124
print("All checks passed.")
# endregion
