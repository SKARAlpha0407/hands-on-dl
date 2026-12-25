# %% [markdown]
# # Not bad, it was good
# Two reviews hold the same words in another order. An average of word vectors cannot
# tell them apart. A recurrent network can, and then you test how far back it can learn.

# %%
import os
import warnings

SMOKE = os.environ.get("HODL_SMOKE") == "1"
SEED = int(os.environ.get("HODL_SEED", "16"))

# %%
# Keras warns that a GRU does not pass its mask on. We read only its last state, and
# the checks prove that padding changes nothing, so the warning does not matter here.
warnings.filterwarnings("ignore", message=".*does not support masking.*")

# %%
# region tokens
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

GOOD = ["good", "great", "fine", "lovely", "nice", "splendid"]
BAD = ["bad", "awful", "poor", "dull", "grim", "dreadful"]
OPENERS = ["", "honestly", "well to be fair", "this time"]
THINGS = ["it", "the soup", "the bunk", "the view"]
TAILS = ["", "again", "for us", "at the hut today"]

first, second = "not bad it was good", "not good it was bad"
words = " ".join(GOOD + BAD + OPENERS + THINGS + TAILS + ["not was"]).split()
vocab = ["<pad>", "<unk>"] + sorted(set(words))
number = {word: i for i, word in enumerate(vocab)}


def encode(sentence):
    return [number.get(word, number["<unk>"]) for word in sentence.split()]


print(len(vocab), "tokens in the vocabulary")
for sentence in (first, second, "not bad it was superb"):
    print(f"{sentence:22s} {encode(sentence)}")
print("same words, counted:", sorted(encode(first)) == sorted(encode(second)))

one_hot = np.eye(len(vocab))
for a, b in [("good", "great"), ("good", "bad"), ("good", "the")]:
    gap = np.linalg.norm(one_hot[number[a]] - one_hot[number[b]])
    print(f"one-hot distance from {a} to {b}: {gap:.3f}")
# endregion


# %%
# region padding
def pad(rows, width=None):
    """Token numbers in one table, filled with 0, and the true length of each row."""
    lengths = np.array([len(row) for row in rows])
    table = np.zeros((len(rows), width or lengths.max()), dtype="int64")
    for i, row in enumerate(rows):
        table[i, : len(row)] = row
    return table, lengths


ids, lengths = pad([encode(first), encode("honestly not good it was bad again")])
print(ids)
print("lengths:", lengths.tolist())

keras.utils.set_random_seed(SEED)
embed = layers.Embedding(len(vocab), 8)
gru = layers.GRU(16)


def final_state(ids):
    """The state after the last real token. The mask says where the padding is."""
    return gru(embed(ids), mask=ids != 0)  # (batch, 16)


wider = np.pad(ids, ((0, 0), (0, 5)))  # five more <pad> in every row
right = np.abs(final_state(ids) - final_state(wider)).max()
careless = np.abs(gru(embed(ids)) - gru(embed(wider))).max()
print(f"state at the true length, largest change: {right:.6f}")
print(f"state at the last column, largest change: {careless:.6f}")
# endregion

# %%
# region bag
rng = np.random.default_rng(SEED)


def make_pair():
    """Two reviews with the same words. The word after "was" decides."""
    opener, thing, tail = (rng.choice(x) for x in (OPENERS, THINGS, TAILS))
    good, bad = rng.choice(GOOD), rng.choice(BAD)
    praise = f"{opener} not {bad} {thing} was {good} {tail}"
    blame = f"{opener} not {good} {thing} was {bad} {tail}"
    return " ".join(praise.split()), " ".join(blame.split())


pairs = {}  # a dict keeps each pair once, in the order in which it was made
while len(pairs) < 800:
    pairs[make_pair()] = True
sentences = [sentence for pair in pairs for sentence in pair]
X, X_lengths = pad([encode(s) for s in sentences])
y = np.array([1, 0] * len(pairs))  # 1 is praise
X_train, y_train = X[:1200], y[:1200]
X_held, y_held = X[1200:], y[1200:]
print(f"{len(y_train)} reviews to train on, {len(y_held)} held out")


def count_words(ids):
    """One row per review: how often each token occurs. Padding is not counted."""
    counts = tf.reduce_sum(tf.one_hot(ids, len(vocab)), axis=1)
    return counts * tf.constant([0.0] + [1.0] * (len(vocab) - 1))


class Bag(keras.Model):
    def __init__(self):
        super().__init__()
        self.table = self.add_weight(shape=(len(vocab), 8), initializer="random_normal")
        self.head = keras.Sequential(
            [layers.Dense(16, activation="relu"), layers.Dense(2)]
        )

    def call(self, ids):
        length = tf.reduce_sum(tf.cast(ids != 0, "float32"), axis=1, keepdims=True)
        average = tf.matmul(count_words(ids), self.table) / length
        return self.head(average)  # raw scores


def train(model, epochs):
    optimiser = keras.optimizers.Adam(learning_rate=0.01)
    loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    order_rng = np.random.default_rng(SEED + 1)

    @tf.function(reduce_retracing=True)
    def train_step(X_batch, y_batch):
        with tf.GradientTape() as tape:
            loss = loss_fn(y_batch, model(X_batch))
        grads = tape.gradient(loss, model.trainable_variables)
        optimiser.apply(grads, model.trainable_variables)

    for epoch in range(epochs):
        order = order_rng.permutation(len(y_train))
        for first_row in range(0, len(order), 64):
            rows = order[first_row : first_row + 64]
            train_step(X_train[rows], y_train[rows])


def accuracy(model):
    guess = np.argmax(model(X_held), axis=1)
    return float(np.mean(guess == y_held))


keras.utils.set_random_seed(SEED)
bag = Bag()
train(bag, 4 if SMOKE else 15)
bag_accuracy = accuracy(bag)
counts = count_words(X_held).numpy()
print("pairs with identical counts:", int((counts[0::2] == counts[1::2]).all(1).sum()))
print(f"bag of embeddings, held-out accuracy: {bag_accuracy:.2f}")
# endregion


# %%
# region recurrent
class Reader(keras.Model):
    def __init__(self):
        super().__init__()
        self.embed = layers.Embedding(len(vocab), 8)
        self.gru = layers.GRU(16)
        self.head = layers.Dense(2)

    def call(self, ids):
        # The mask stops the state from changing on <pad>. Pass it on by hand.
        # Keras warns that the GRU does not hand the mask on. We need only its state.
        state = self.gru(self.embed(ids), mask=ids != 0)
        return self.head(state)


keras.utils.set_random_seed(SEED)
reader = Reader()
train(reader, 4 if SMOKE else 15)
reader_accuracy = accuracy(reader)
short = keras.ops.softmax(reader(X_held))
long = keras.ops.softmax(reader(np.pad(X_held, ((0, 0), (0, 20)))))
padding_change = float(np.abs(short - long).max())
print(f"recurrent model, held-out accuracy: {reader_accuracy:.2f}")
print(f"20 extra <pad> change a probability by at most {padding_change:.6f}")
pair_ids = pad([encode(first), encode(second)])[0]
probs = keras.ops.softmax(reader(pair_ids))[:, 1].numpy()
for sentence, p in zip((first, second), probs.tolist()):
    print(f"{sentence:22s} probability of praise: {p:.2f}")
# endregion

# %%
# region embeddings
table = reader.embed.get_weights()[0]

# A lookup picks a row. A one-hot row times the table picks the same row.
ids = [number["good"], number["bad"]]
by_matrix = np.eye(len(vocab), dtype="float32")[ids] @ table
print("lookup equals one-hot times table:", np.array_equal(table[ids], by_matrix))


def cosine(a, b):
    u, v = table[number[a]], table[number[b]]
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


print("cosine similarity with 'good'")
for word in ["great", "lovely", "bad", "awful", "soup"]:
    print(f"  {word:8s} {cosine('good', word):6.2f}")
groups = [GOOD, BAD]
within = np.mean([cosine(a, b) for g in groups for a in g for b in g if a < b])
across = np.mean([cosine(a, b) for a in GOOD for b in BAD])
print(f"average, two words of one kind:   {within:5.2f}")
print(f"average, a good and a bad word:   {across:5.2f}")
# endregion

# %%
# region cell_by_hand
w, u = 1.0, 0.5  # one weight for the input, one for the old state


def read(inputs):
    state = 0.0
    for x in inputs:
        state = np.tanh(w * x + u * state)
    return state


for inputs in ([1, -1], [-1, 1], [1, 0, 0]):
    print(f"read {str(inputs):11s} state {read(inputs):7.4f}")

cell = layers.SimpleRNN(1)
cell.build((1, 2, 1))
cell.set_weights([np.array([[w]]), np.array([[u]]), np.zeros(1)])
library = float(cell(np.array([[[1.0], [-1.0]]], dtype="float32"))[0, 0])
print(f"SimpleRNN with the same weights: {library:7.4f}")

old, proposal = read([1]), np.tanh(-2.0)
for z in (0.0, 0.5, 0.9, 1.0):
    new = z * old + (1 - z) * proposal
    print(f"gate {z:.1f}: new state {new:7.4f}")
# endregion


# %%
def draw_reach(curves):
    colors = {"plain": "#bd3216", "orthogonal": "#000000"}
    colors |= {"GRU": "#0b5f8f", "keep GRU": "#23702f"}
    plt.rcParams.update({"font.size": 14})
    fig, ax = plt.subplots(figsize=(4.3, 4.0))
    for kind, curve in curves.items():
        style = "--" if kind == "orthogonal" else "-"  # it can lie near another
        ax.semilogy(curve, style, color=colors[kind], lw=2.5, label=kind)
    ax.set_xlabel("positions back")
    ax.set_ylabel("gradient left")
    ax.set_title("Two starts keep\nthe gradient alive")
    ax.legend(frameon=False, loc="lower left")
    fig.set_label(
        "After 40 positions, the orthogonal cell and the GRU that starts by keeping "
        "have more than a million times as much gradient left as the other two."
    )
    fig.tight_layout()
    plt.show()


# %%
# region gradient_reach
SYMBOLS, WIDTH = 8, 64
KINDS = ["plain", "orthogonal", "GRU", "keep GRU"]


def first_weights(kind, seed):
    """Start weights from NumPy, the same in both frameworks. Gates lie side by side
    in the order update, reset, proposal. A plain cell has one block only."""
    source = np.random.default_rng(seed)
    blocks = 3 if "GRU" in kind else 1

    def small(*shape):
        return source.uniform(-0.125, 0.125, shape).astype("float32")

    inputs = small(SYMBOLS, blocks * WIDTH)
    states = small(WIDTH, blocks * WIDTH)
    bias = small(blocks * WIDTH)
    if kind == "orthogonal":  # turns the old state around without shrinking it
        states = np.linalg.qr(source.standard_normal((WIDTH, WIDTH)))[0]
        states = states.astype("float32")
    if kind == "keep GRU":
        bias[:WIDTH] = 2.0  # the update gate starts at about sigmoid(2) = 0.88
    return inputs, states, bias


def build(kind, seed):
    """A recurrent layer of one of the four kinds, with those start weights."""
    inputs, states, bias = first_weights(kind, seed)
    layer = layers.GRU if "GRU" in kind else layers.SimpleRNN
    cell = layer(WIDTH, return_sequences=True)
    cell.build((None, None, SYMBOLS))
    if "GRU" in kind:  # Keras has a second bias, which we leave at 0
        bias = np.stack([bias, np.zeros_like(bias)])
    cell.set_weights([inputs, states, bias])
    return cell


def reach(kind):
    """Slope of the last state for an input d positions back, compared with d = 0."""
    probe = np.random.default_rng(SEED + 2)
    symbols = probe.integers(0, SYMBOLS, (32, 41))
    inputs = tf.constant(np.eye(SYMBOLS, dtype="float32")[symbols])
    direction = probe.standard_normal(WIDTH).astype("float32")
    cell = build(kind, SEED)
    with tf.GradientTape() as tape:
        tape.watch(inputs)
        total = tf.reduce_sum(cell(inputs)[:, -1] * direction)
    slope = tape.gradient(total, inputs)
    size = np.linalg.norm(slope, axis=2).mean(axis=0)[::-1]
    return size / size[0]


curves = {kind: reach(kind) for kind in ["plain", "orthogonal", "GRU", "keep GRU"]}
print("gradient left   " + "".join(f"{d:>9d}" for d in (10, 20, 40)))
for kind, curve in curves.items():
    print(f"{kind:15s}" + "".join(f"{curve[d]:9.0e}" for d in (10, 20, 40)))
draw_reach(curves)
# endregion

# %%
# region recall
BATCHES = 40 if SMOKE else 900


def symbols_batch(source, rows):
    """40 random symbols per row. The label is the first one."""
    symbols = source.integers(0, SYMBOLS, (rows, 40))
    inputs = np.eye(SYMBOLS, dtype="float32")[symbols]
    return inputs, symbols[:, 0]


def recall(kind, seed):
    cell = build(kind, seed)
    head = layers.Dense(SYMBOLS)
    head.build((None, WIDTH))
    params = cell.trainable_variables + head.trainable_variables
    # global_clipnorm limits the length of all slopes taken together
    optimiser = keras.optimizers.Adam(learning_rate=0.002, global_clipnorm=1.0)
    loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    @tf.function(jit_compile=False)
    def train_step(inputs, first_symbol):
        with tf.GradientTape() as tape:
            loss = loss_fn(first_symbol, head(cell(inputs)[:, -1]))
        optimiser.apply(tape.gradient(loss, params), params)

    source = np.random.default_rng(seed)
    for step in range(BATCHES):
        train_step(*symbols_batch(source, 64))
    inputs, first_symbol = symbols_batch(np.random.default_rng(seed + 1), 2000)
    guess = np.argmax(head(cell(inputs)[:, -1]), axis=1)
    return float(np.mean(guess == first_symbol))


seeds = [SEED] if SMOKE else [SEED, SEED + 1000, SEED + 2000]
results = {}
print("first of 40 symbols, guessing gets 0.125")
for kind in KINDS:
    results[kind] = [recall(kind, seed) for seed in seeds]
    print(f"{kind:11s}" + "".join(f"  {score:.2f}" for score in results[kind]))
# endregion

# %%
# region checks
assert encode("superb") == [number["<unk>"]]
assert right < 1e-6 < careless
assert padding_change < 1e-6, "padding changed a prediction"
assert np.array_equal(table[ids], by_matrix)
assert abs(read([1, -1]) - library) < 1e-5
assert curves["keep GRU"][40] > 50 * curves["plain"][40]
assert curves["keep GRU"][40] > 50 * curves["GRU"][40], "a gate alone is not enough"
if not SMOKE:
    assert abs(bag_accuracy - 0.5) < 0.005, "a bag should not beat chance here"
    assert reader_accuracy > 0.95
    assert within > across + 0.25, "words of one kind should lie closer"
    assert min(results["keep GRU"]) > 0.9
print("all checks passed")
# endregion
