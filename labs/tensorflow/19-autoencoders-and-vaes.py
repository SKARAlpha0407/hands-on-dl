# %% [markdown]
# # Fill the holes in the map
# You squeeze digit images into two numbers, draw new digits from random codes and
# count which digits come out. Then you train a variational autoencoder and count again.

# %%
# region data
import os

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from tensorflow import keras
from tensorflow.keras import layers

SEED, STEPS = 19, 2500
if os.environ.get("HODL_SMOKE") == "1":
    STEPS = 600  # a quick run for testing
digits = load_digits()
rng = np.random.default_rng(SEED)
order = rng.permutation(len(digits.target))
X = digits.data[order].astype("float32") / 16  # ink: 0 is white, 1 is black
y = digits.target[order]
X_train, y_train = X[:1257], y[:1257]
X_test, y_test = X[1527:], y[1527:]  # the 270 in between are not used here

# All chance is drawn here, so both frameworks see the same batches and noise.
draws = rng.standard_normal((2000, 2)).astype("float32")  # random codes, for later
batches = rng.integers(0, len(X_train), (STEPS, 64))
noises = rng.standard_normal((STEPS, 64, 2)).astype("float32")

# A separate classifier that says which digit a drawn image looks most like.
counter = LogisticRegression(max_iter=2000).fit(X_train, y_train)

average = X_train.mean(axis=0)
baseline = ((X_test - average) ** 2).sum(axis=1).mean()
print(f"{len(X_train)} images to train on, {len(X_test)} to test")
print(f"the counter reads {counter.score(X_test, y_test):.1%} of the test images")
print(f"always answering with the average image: error {baseline:.2f}")
# endregion


# %%
# region autoencoder
def build(code_outputs):
    """An encoder with `code_outputs` numbers at its end, and a decoder for 2."""
    encoder = keras.Sequential(
        [keras.Input((64,)), layers.Dense(128, "relu"), layers.Dense(code_outputs)]
    )
    decoder = keras.Sequential(
        [keras.Input((2,)), layers.Dense(128, "relu"), layers.Dense(64, "sigmoid")]
    )
    return encoder, decoder


def squared_error(rebuilt, images):
    return tf.reduce_sum((rebuilt - images) ** 2, axis=1)  # one number for each image


def train_autoencoder():
    keras.utils.set_random_seed(SEED)
    encoder, decoder = build(2)
    weights = encoder.trainable_variables + decoder.trainable_variables
    optimiser = keras.optimizers.Adam(learning_rate=0.002)

    @tf.function  # compiled once, then fast
    def step(images):
        with tf.GradientTape() as tape:
            code = encoder(images)  # 64 numbers in, 2 out: the bottleneck
            loss = tf.reduce_mean(squared_error(decoder(code), images))
        optimiser.apply(tape.gradient(loss, weights), weights)

    for rows in batches:
        step(tf.constant(X_train[rows]))  # the target is the input
    return encoder, decoder


def encode(encoder, images):
    return encoder(images).numpy()[:, :2]


def decode(decoder, codes):
    return decoder(codes.astype("float32")).numpy()


def errors(model, images):
    encoder, decoder = model
    rebuilt = decode(decoder, encode(encoder, images))
    return ((rebuilt - images) ** 2).sum(axis=1)


plain = train_autoencoder()
plain_error = errors(plain, X_test).mean()
print(f"autoencoder with 2 code numbers: error {plain_error:.2f}")
print(f"average image:                   error {baseline:.2f}")
# endregion


# %%
def show_rows(rows, names, title):
    fig, axes = plt.subplots(len(rows), 6, figsize=(4.3, 1.1 * len(rows) + 0.9))
    for line, images, name in zip(axes, rows, names):
        for ax, image in zip(line, images):
            ax.imshow(image.reshape(8, 8), cmap="gray_r", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
        line[0].set_ylabel(name, fontsize=14)
    fig.suptitle(title, fontsize=14)
    fig.set_label(title.replace("\n", " "))
    plt.show()


# %%
# region anomaly
damaged = X_test.copy()
damaged[:, 24:32] = 1.0  # the fourth row of the sensor is stuck at full brightness

alarm = np.percentile(errors(plain, X_train), 95)  # 5% of training images lie above
false_alarms = (errors(plain, X_test) > alarm).mean()
caught = (errors(plain, damaged) > alarm).mean()
print(f"alarm level: a rebuilding error above {alarm:.2f}")
print(f"clean test images flagged:   {false_alarms:.0%}")
print(f"damaged test images flagged: {caught:.0%}")

rebuilt = decode(plain[1], encode(plain[0], X_test[:6]))
rebuilt_damaged = decode(plain[1], encode(plain[0], damaged[:6]))
show_rows(
    [X_test[:6], rebuilt, damaged[:6], rebuilt_damaged],
    ["clean", "rebuilt", "broken", "rebuilt"],
    "A stuck row cannot be\nrebuilt, so its error is large",
)
# endregion


# %%
def draw_map(codes):
    fig, ax = plt.subplots(figsize=(4.3, 4.3))
    colours = plt.get_cmap("tab10")(y_train)
    ax.scatter(codes[:, 0], codes[:, 1], s=4, c=colours, alpha=0.5)
    for digit in range(10):
        x0, y0 = np.median(codes[y_train == digit], axis=0)
        box = {"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 1}
        ax.text(x0, y0, str(digit), fontsize=16, ha="center", va="center", bbox=box)
    for radius in (1, 2):
        ax.add_patch(plt.Circle((0, 0), radius, fill=False, color="black", lw=1.5))
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("first code number", fontsize=14)
    ax.set_ylabel("second code number", fontsize=14)
    ax.tick_params(labelsize=14)
    title = "Codes of the plain autoencoder\nand where random codes fall"
    ax.set_title(title, fontsize=14)
    fig.set_label("The digits sit far from the two circles where random codes fall")
    fig.tight_layout()
    plt.show()


# %%
# region holes
def tally(decoder, codes):
    """Draw one image for each code and count which digit each looks like."""
    said = counter.predict(decode(decoder, codes))
    return np.bincount(said, minlength=10) / len(codes)


codes = encode(plain[0], X_train)
low, high = codes.min(axis=0), codes.max(axis=0)
uniform = np.random.default_rng(1).random((2000, 2))
ways = {
    "standard normal draws": draws,
    "anywhere in the box": low + (high - low) * uniform,
    "normal fitted to codes": codes.mean(axis=0) + codes.std(axis=0) * draws,
}
print("2,000 random codes   share of each digit 0 to 9, in %")
for name, picks in ways.items():
    shares = tally(plain[1], picks)
    print(f"{name:22s}", " ".join(f"{100 * s:2.0f}" for s in shares))
plain_shares = tally(plain[1], draws)
print(f"commonest digit {plain_shares.max():.0%}, rarest {plain_shares.min():.1%}")
draw_map(codes)
# endregion

# %%
# region reparameterise
mean = tf.Variable(1.0)
logvar = tf.Variable(float(np.log(4.0)))  # spread 2
noise = 0.5  # drawn once, from a standard normal

with tf.GradientTape(persistent=True) as tape:
    # A draw made somewhere else: the tape has no record of where it came from.
    outside = tf.constant(np.random.default_rng(0).normal(1.0, 2.0))
    z = mean + tf.exp(0.5 * logvar) * noise  # the same kind of draw, written out
    loss = (z - 3) ** 2

flows = tape.gradient(outside, mean) is not None
print("slope can flow from a ready-made draw:", flows)
print(f"z = {z:.2f}, loss = {loss:.2f}")
print(f"slope for the mean   {tape.gradient(loss, mean):.2f}")
print(f"slope for the logvar {tape.gradient(loss, logvar):.2f}")
# endregion


# %%
# region vae
def kl_loss(mean, logvar):
    return 0.5 * tf.reduce_sum(mean**2 + tf.exp(logvar) - 1 - logvar, axis=1)


def train_vae(pull):
    keras.utils.set_random_seed(SEED)
    encoder, decoder = build(4)  # 2 means and 2 log-variances
    weights = encoder.trainable_variables + decoder.trainable_variables
    optimiser = keras.optimizers.Adam(learning_rate=0.002)

    @tf.function
    def step(images, noise):
        with tf.GradientTape() as tape:
            mean, logvar = tf.split(encoder(images), 2, axis=1)
            code = mean + tf.exp(0.5 * logvar) * noise
            rebuild = squared_error(decoder(code), images)
            loss = tf.reduce_mean(rebuild + pull * kl_loss(mean, logvar))
        optimiser.apply(tape.gradient(loss, weights), weights)

    for rows, noise in zip(batches, noises):
        step(tf.constant(X_train[rows]), tf.constant(noise))
    return encoder, decoder


vae = train_vae(pull=0.1)
vae_error = errors(vae, X_test).mean()  # rebuilt from the mean, without noise
mean, logvar = tf.split(vae[0](X_train), 2, axis=1)
print(f"VAE, pull 0.1: error {vae_error:.2f}")
print(f"typical spread of one cloud: {np.median(tf.exp(0.5 * logvar)):.2f}")
print(f"spread of the cloud centres: {np.std(mean):.2f}")
# endregion


# %%
def draw_tallies(first, second):
    fig, ax = plt.subplots(figsize=(4.3, 3.6))
    spots = np.arange(10)
    ax.bar(spots - 0.2, 100 * first, 0.4, color="#bd3216", label="plain")
    ax.bar(spots + 0.2, 100 * second, 0.4, color="#0b5f8f", label="VAE", hatch="//")
    ax.set_xticks(spots)
    ax.set_xlabel("digit", fontsize=14)
    ax.set_ylabel("share of samples, %", fontsize=14)
    ax.tick_params(labelsize=14)
    ax.legend(fontsize=14)
    title = "Same random codes:\nthe VAE leaves fewer digits out"
    ax.set_title(title, fontsize=14)
    fig.set_label(title.replace("\n", " "))
    fig.tight_layout()
    plt.show()


# %%
# region coverage
vae_shares = tally(vae[1], draws)
print("digit       " + " ".join(f"{d:3d}" for d in range(10)))
print("plain, %    " + " ".join(f"{100 * s:3.0f}" for s in plain_shares))
print("VAE, %      " + " ".join(f"{100 * s:3.0f}" for s in vae_shares))
print(f"commonest: plain {plain_shares.max():.0%}, VAE {vae_shares.max():.0%}")
print(f"rarest:    plain {plain_shares.min():.1%}, VAE {vae_shares.min():.1%}")
draw_tallies(plain_shares, vae_shares)
# endregion


# %%
def draw_sheets(pairs):
    steps = np.linspace(-1.6, 1.6, 7)
    fig, axes = plt.subplots(len(pairs), 1, figsize=(4.3, 4.4 * len(pairs)))
    for ax, (name, decoder) in zip(axes, pairs):
        codes = np.array([(a, b) for b in steps[::-1] for a in steps])
        images = decode(decoder, codes).reshape(7, 7, 8, 8)
        sheet = np.pad(images, ((0, 0), (0, 0), (1, 1), (1, 1)))
        sheet = sheet.transpose(0, 2, 1, 3).reshape(70, 70)
        ax.imshow(sheet, cmap="gray_r", vmin=0, vmax=1)
        ax.set_title(name, fontsize=14)
        ax.set_axis_off()
    fig.set_label("A walk across both maps: the strong pull gives fewer kinds of digit")
    fig.tight_layout()
    plt.show()


# %%
# region trade_off
strong = train_vae(pull=1.0)
strong_error = errors(strong, X_test).mean()
strong_shares = tally(strong[1], draws)
print("pull   error  commonest  rarest")
for pull, error, shares in [
    ("none", plain_error, plain_shares),
    (" 0.1", vae_error, vae_shares),
    (" 1.0", strong_error, strong_shares),
]:
    print(f"{pull}   {error:5.2f}  {shares.max():9.0%}  {shares.min():6.1%}")
draw_sheets([("pull 0.1", vae[1]), ("pull 1.0", strong[1])])
# endregion

# %%
# region checks
assert plain_error < 0.7 * baseline, "two numbers should beat the average image"
assert vae_error < 0.7 * baseline, "the VAE should beat the average image too"
assert caught > 0.8 > 0.2 > false_alarms, "the alarm should tell broken from clean"
assert errors(plain, damaged).mean() > 2 * errors(plain, X_test).mean()
if STEPS == 2500:  # these findings need the full training run
    assert plain_shares.max() > vae_shares.max() + 0.04, "plain map should lean harder"
    assert plain_shares.min() < 0.002 and plain_shares.min() < vae_shares.min(), (
        "a digit goes missing when plain"
    )
    assert strong_error > vae_error + 0.6, "a strong pull should cost rebuilding"
    assert strong_shares.min() < 0.01, "a strong pull should lose a digit again"
assert not flows and np.std(mean) < 2
print("All checks passed.")
# endregion
