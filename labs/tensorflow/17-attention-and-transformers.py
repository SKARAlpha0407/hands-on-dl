# %% [markdown]
# # Lookup beats memory
# A list says which guest has which room. A recurrent network and one attention layer
# learn to answer questions about it. Then attention is taken apart and built into a
# transformer block.

# %%
import os

# Quick mode for automatic tests: far fewer batches, and no checks on accuracy.
SMOKE = os.environ.get("HODL_SMOKE") == "1"
STEPS = 30 if SMOKE else 700

# %%
# region data
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 17
GUESTS, ROOMS, WIDTH = 16, 8, 32


def make_lists(rng, pairs, count):
    """Each row: a list of (guest, room) pairs, and one of its guests to ask about."""
    guests = rng.permuted(np.tile(np.arange(GUESTS), (count, 1)), axis=1)[:, :pairs]
    rooms = rng.integers(ROOMS, size=(count, pairs))  # guests can share a room
    where = rng.integers(pairs, size=count)
    rows = np.arange(count)
    return guests, rooms, guests[rows, where], rooms[rows, where]


guests, rooms, asked, answer = make_lists(np.random.default_rng(SEED), 6, 1)
print(
    "The list:", ", ".join(f"guest {g}: room {b}" for g, b in zip(guests[0], rooms[0]))
)
print(f"Which room has guest {asked[0]}? Answer: room {answer[0]}")
# endregion


# %%
# region fixed_memory
def table_of(count):
    # Keras would start embeddings about 35 times smaller, and the GRU then learns less.
    start = keras.initializers.RandomNormal(stddev=1)
    return layers.Embedding(count, WIDTH, embeddings_initializer=start)


class FixedMemory(keras.Model):
    """A GRU reads the list, then the question. One state has to hold everything."""

    def __init__(self):
        super().__init__()
        self.guest = table_of(GUESTS)
        self.room = table_of(ROOMS)
        self.gru = layers.GRU(64)  # returns the last state only
        self.out = layers.Dense(ROOMS)

    def call(self, inputs):
        guests, rooms, asked = inputs
        listed = tf.concat([self.guest(guests), self.room(rooms)], axis=2)
        question = self.guest(asked)
        question = tf.concat([question, tf.zeros_like(question)], axis=1)
        steps = tf.concat([listed, question[:, None]], axis=1)
        return self.out(self.gru(steps))  # raw scores, one per room


def built(kind):
    """Keras makes the weights on the first call, so call the model once."""
    model = kind()
    model([tf.zeros((1, 2), tf.int32)] * 2 + [tf.zeros((1,), tf.int32)])
    return model


print(f"GRU model: {built(FixedMemory).count_params():,} parameters")
# endregion


# %%
# region attention
def attention(q, k, v, mask=None):
    """Scaled dot-product attention. In mask, True means: may look."""
    scores = tf.matmul(q, k, transpose_b=True) / q.shape[-1] ** 0.5
    if mask is not None:
        scores = tf.where(mask, scores, float("-inf"))
    weights = tf.nn.softmax(scores, axis=-1)
    return weights @ v, weights


# By hand: one query, three keys, and a value of one number behind each key.
q = tf.constant([[2.0, 0.0]])
k = tf.constant([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
v = tf.constant([[10.0], [20.0], [30.0]])
out, weights = attention(q, k, v)
print("scores ", tf.matmul(q, k, transpose_b=True)[0].numpy().tolist())
print("weights", [round(w, 3) for w in weights[0].numpy().tolist()])
print(f"output  {float(out[0, 0]):.2f}")


class Lookup(keras.Model):
    """One attention layer: the asked guest is the query, the list holds the rest."""

    def __init__(self):
        super().__init__()
        self.guest = table_of(GUESTS)
        self.room = table_of(ROOMS)
        self.to_q = layers.Dense(WIDTH)
        self.to_k = layers.Dense(WIDTH)
        self.out = layers.Dense(ROOMS)

    def call(self, inputs, return_weights=False):
        guests, rooms, asked = inputs
        q = self.to_q(self.guest(asked))[:, None]  # (batch, 1, width)
        k = self.to_k(self.guest(guests))  # (batch, pairs, width)
        found, weights = attention(q, k, self.room(rooms))
        scores = self.out(found[:, 0])
        return (scores, weights[:, 0]) if return_weights else scores


print(f"attention model: {built(Lookup).count_params():,} parameters")
# endregion


# %%
# region train_lookup
def train(kind, pairs):
    keras.utils.set_random_seed(SEED)
    model = built(kind)
    optimiser = keras.optimizers.Adam(learning_rate=0.003)
    loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    @tf.function(reduce_retracing=True)
    def step(guests, rooms, asked, answer):
        with tf.GradientTape() as tape:
            loss = loss_fn(answer, model([guests, rooms, asked]))
        grads = tape.gradient(loss, model.trainable_variables)
        optimiser.apply_gradients(zip(grads, model.trainable_variables))

    rng = np.random.default_rng(SEED)  # both models see the same batches
    for _ in range(STEPS):
        step(*map(tf.constant, make_lists(rng, pairs, 128)))
    return model


def accuracy(model, pairs):
    lists = make_lists(np.random.default_rng(SEED + 1), pairs, 2000)  # fresh lists
    *inputs, answer = lists
    return float(np.mean(model(inputs).numpy().argmax(1) == answer))


PAIRS = [2, 6, 12]
results, lookups = {"GRU": [], "attention": []}, {}
print("pairs   GRU  attention")
for pairs in PAIRS:
    gru = train(FixedMemory, pairs)
    lookups[pairs] = train(Lookup, pairs)
    results["GRU"].append(accuracy(gru, pairs))
    results["attention"].append(accuracy(lookups[pairs], pairs))
    print(f"{pairs:5}  {results['GRU'][-1]:.2f}  {results['attention'][-1]:9.2f}")
# endregion

# %%
plt.rcParams.update({"figure.figsize": (4.3, 3.6), "font.size": 14})


def draw_accuracy(results):
    fig, ax = plt.subplots(layout="constrained")
    for name, colour in [("attention", "#0b5f8f"), ("GRU", "#bd3216")]:
        ax.plot(PAIRS, results[name], "o-", color=colour)
        ax.annotate(
            name,
            (PAIRS[-1], results[name][-1]),
            xytext=(0, -20),
            textcoords="offset points",
            ha="right",
            color=colour,
        )
    ax.set(xlabel="pairs in the list", ylabel="share right", ylim=(0, 1.08))
    ax.set_xticks(PAIRS)
    ax.set_title("The GRU fails as the\nlist gets longer")
    fig.set_label(
        "Accuracy of the GRU and of attention for lists of 2, 6 and 12 pairs: "
        + ", ".join(f"{a:.2f}" for a in results["GRU"])
        + " for the GRU and "
        + ", ".join(f"{a:.2f}" for a in results["attention"])
        + " for attention"
    )
    plt.show()


def draw_map(table, names):
    fig, ax = plt.subplots(layout="constrained", figsize=(4.3, 4.3))
    ax.imshow(table, cmap="Blues", vmin=0, vmax=1)
    for i, row in enumerate(table):
        for j, w in enumerate(row):
            ink = "white" if w > 0.5 else "black"
            ax.text(j, i, f"{w:.1f}", ha="center", va="center", color=ink, fontsize=14)
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set(xlabel="key: guest on the list", ylabel="query: guest asked about")
    ax.set_title("Each query puts its weight\non its own guest")
    fig.set_label("A table of attention weights, one row for each question")
    plt.show()


# %%
# region weights
guests, rooms, _, _ = make_lists(np.random.default_rng(SEED + 2), 6, 1)
# One list, asked six times: once about each guest on it.
again = [np.repeat(guests, 6, 0), np.repeat(rooms, 6, 0), guests[0]]
_, table = lookups[6](again, return_weights=True)
table = table.numpy()
print(f"each row adds up to {table.sum(1).min():.3f}")
print(f"smallest weight on the right guest: {table.diagonal().min():.2f}")
draw_accuracy(results)
draw_map(table, guests[0])
# endregion


# %%
# region match_library
def split_heads(x, heads):
    batch, time, width = x.shape
    x = tf.reshape(x, (batch, time, heads, width // heads))
    return tf.transpose(x, (0, 2, 1, 3))


rng = np.random.default_rng(SEED)
x = tf.constant(rng.standard_normal((2, 5, 8)).astype("float32"))
keras.utils.set_random_seed(SEED)
library = layers.MultiHeadAttention(num_heads=2, key_dim=4)  # key_dim is per head
theirs = library(x, x)

# Three kernels of shape (width, heads, head_width), then one for the output.
w_q, b_q, w_k, b_k, w_v, b_v, w_o, b_o = library.get_weights()
q = tf.einsum("btw,whd->bhtd", x, w_q) + b_q.reshape(1, 2, 1, 4)
k = tf.einsum("btw,whd->bhtd", x, w_k) + b_k.reshape(1, 2, 1, 4)
v = tf.einsum("btw,whd->bhtd", x, w_v) + b_v.reshape(1, 2, 1, 4)
found, weights = attention(q, k, v)
mine = tf.einsum("bhtd,hdw->btw", found, w_o) + b_o
# The library's layer without weights of its own does the middle part.
core = layers.Attention(use_scale=False)([q / 4**0.5, v, k])
print("q, k and v:", tuple(q.shape), "weights:", tuple(weights.shape))
gap_core = float(tf.reduce_max(tf.abs(found - core)))
gap_layer = float(tf.reduce_max(tf.abs(mine - theirs)))
print(f"largest gap to keras.layers.Attention: {gap_core:.0e}")
print(f"largest gap to keras.layers.MultiHeadAttention: {gap_layer:.0e}")
# endregion


# %%
# region scaling
rng = np.random.default_rng(SEED)
print("key size  spread of scores  largest of 8 weights: raw  scaled")
tops = {}
for d_k in [4, 64, 1024]:
    q = tf.constant(rng.standard_normal((1000, 1, d_k)))
    k = tf.constant(rng.standard_normal((1000, 8, d_k)))
    scores = tf.matmul(q, k, transpose_b=True)
    raw = float(tf.reduce_mean(tf.reduce_max(tf.nn.softmax(scores), -1)))
    soft = tf.nn.softmax(scores / d_k**0.5)
    scaled = float(tf.reduce_mean(tf.reduce_max(soft, -1)))
    tops[d_k] = (raw, scaled)
    spread = float(tf.math.reduce_std(scores))
    print(f"{d_k:8}  {spread:16.1f}  {raw:25.2f}  {scaled:6.2f}")
# endregion

# %%
# region positions
rng = np.random.default_rng(SEED)
x = tf.constant(rng.standard_normal((1, 5, 8)).astype("float32"))
order = [3, 0, 4, 1, 2]
positions = tf.constant(rng.standard_normal((5, 8)).astype("float32"))


def self_attention(x):
    return library(x, x)


def shuffled(x):
    return tf.gather(x, order, axis=1)


def gap(a, b):
    return float(tf.reduce_max(tf.abs(a - b)))


plain = gap(self_attention(shuffled(x)), shuffled(self_attention(x)))
placed = self_attention(shuffled(x) + positions)
placed_gap = gap(placed, shuffled(self_attention(x + positions)))
print(f"shuffled in, shuffled out, without positions: gap {plain:.0e}")
print(f"the same test with positions added:           gap {placed_gap:.2f}")
# endregion

# %%
# region mask
allowed = np.tril(np.ones((1, 5, 5), bool))  # True = may look
later = x.numpy()
later[0, -1] += 10  # change the last token only
later = tf.constant(later)


def leak(**how):
    """How far do the outputs for positions 0 to 3 move?"""
    moved = library(later, later, **how) - library(x, x, **how)
    return float(tf.reduce_max(tf.abs(moved[0, :-1])))


leaks = {
    "no mask": leak(),
    "causal mask": leak(attention_mask=allowed),  # this layer: True = may look
    "mask the wrong way round": leak(attention_mask=~allowed),
}
for name, moved in leaks.items():
    print(f"{name:25} earlier outputs move by {moved:.3f}")
# endregion


# %%
# region block
class Block(layers.Layer):
    def __init__(self, width=32, heads=4):
        super().__init__()
        self.norm1 = layers.LayerNormalization(epsilon=1e-5)
        self.attention = layers.MultiHeadAttention(heads, width // heads)
        self.norm2 = layers.LayerNormalization(epsilon=1e-5)
        self.mlp = keras.Sequential(
            [layers.Dense(4 * width, activation="gelu"), layers.Dense(width)]
        )

    def call(self, x):
        h = self.norm1(x)
        x = x + self.attention(h, h, use_causal_mask=True)
        return x + self.mlp(self.norm2(x))


keras.utils.set_random_seed(SEED)
blocks = keras.Sequential([Block(), Block()])
x = tf.constant(rng.standard_normal((2, 6, 32)).astype("float32"))
later = x.numpy()
later[:, -1] *= -1  # adding a constant would not do: layer norm removes it
block_leak = float(tf.reduce_max(tf.abs(blocks(later) - blocks(x))[:, :-1]))
with tf.GradientTape() as tape:
    out = blocks(x)
    loss = tf.reduce_mean(out**2)
grads = tape.gradient(loss, blocks.trainable_variables)
reached = sum(g is not None and bool(np.any(g.numpy() != 0)) for g in grads)
total = len(blocks.trainable_variables)
count = blocks.layers[0].count_params()
print("in", tuple(x.shape), "out", tuple(out.shape))
print(f"one block: {count:,} parameters")
print(f"two blocks, last token changed: earlier outputs move by {block_leak:.3f}")
print(f"gradient reaches {reached} of {total} parameter tensors")
# endregion

# %%
# region checks
assert out.shape[-1] == 32 and reached == total
assert gap_core < 1e-5, "own attention matches the library"
assert gap_layer < 1e-5, "own multi-head attention matches the library"
assert tops[1024][0] > 0.9 > 0.6 > tops[1024][1], "scaling keeps softmax soft"
assert plain < 1e-5 < 0.1 < placed_gap, "only positions make order count"
assert leaks["causal mask"] < 1e-6 and block_leak < 1e-6, "nothing leaks"
assert leaks["no mask"] > 0.1 and leaks["mask the wrong way round"] > 0.1
if not SMOKE:
    assert results["GRU"][0] > 0.75, "the GRU manages two pairs"
    assert results["GRU"][2] < 0.70, "the GRU fails at twelve pairs"
    assert min(results["attention"]) > 0.95, "attention keeps up"
    assert table.diagonal().min() > 0.5
print("all checks passed")
# endregion
