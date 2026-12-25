# %% [markdown]
# # Not bad, it was good
# Two reviews hold the same words in another order. An average of word vectors cannot
# tell them apart. A recurrent network can, and then you test how far back it can learn.

# %%
import os

SMOKE = os.environ.get("HODL_SMOKE") == "1"
SEED = int(os.environ.get("HODL_SEED", "16"))

# %%
# region tokens
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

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
    return torch.from_numpy(table), torch.from_numpy(lengths)


ids, lengths = pad([encode(first), encode("honestly not good it was bad again")])
print(ids.numpy())
print("lengths:", lengths.tolist())

torch.manual_seed(SEED)
embed = nn.Embedding(len(vocab), 8, padding_idx=0)
gru = nn.GRU(8, 16, batch_first=True)


def final_state(ids, lengths):
    """The state after the last real token of each row."""
    packed = nn.utils.rnn.pack_padded_sequence(
        embed(ids), lengths, batch_first=True, enforce_sorted=False
    )
    return gru(packed)[1][0]  # (batch, 16)


wider = nn.functional.pad(ids, (0, 5))  # five more <pad> in every row
with torch.no_grad():
    right = (final_state(ids, lengths) - final_state(wider, lengths)).abs().max()
    careless = gru(embed(ids))[0][:, -1] - gru(embed(wider))[0][:, -1]
print(f"state at the true length, largest change: {right.item():.6f}")
print(f"state at the last column, largest change: {careless.abs().max().item():.6f}")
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
y = torch.tensor([1, 0] * len(pairs))  # 1 is praise
X_train, L_train, y_train = X[:1200], X_lengths[:1200], y[:1200]
X_held, L_held, y_held = X[1200:], X_lengths[1200:], y[1200:]
print(f"{len(y_train)} reviews to train on, {len(y_held)} held out")


def count_words(ids):
    """One row per review: how often each token occurs. Padding is not counted."""
    counts = nn.functional.one_hot(ids, len(vocab)).sum(dim=1).float()
    counts[:, 0] = 0
    return counts


class Bag(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Parameter(torch.randn(len(vocab), 8))
        self.head = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 2))

    def forward(self, ids, lengths):
        average = count_words(ids) @ self.table / lengths[:, None]
        return self.head(average)  # raw scores


def train(model, epochs):
    optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    order_rng = np.random.default_rng(SEED + 1)
    for epoch in range(epochs):
        order = torch.from_numpy(order_rng.permutation(len(y_train)))
        for rows in order.split(64):
            optimiser.zero_grad()
            loss = loss_fn(model(X_train[rows], L_train[rows]), y_train[rows])
            loss.backward()
            optimiser.step()


def accuracy(model):
    with torch.no_grad():
        guess = model(X_held, L_held).argmax(dim=1)
    return (guess == y_held).float().mean().item()


torch.manual_seed(SEED)
bag = Bag()
train(bag, 4 if SMOKE else 15)
bag_accuracy = accuracy(bag)
counts = count_words(X_held)
print("pairs with identical counts:", int((counts[0::2] == counts[1::2]).all(1).sum()))
print(f"bag of embeddings, held-out accuracy: {bag_accuracy:.2f}")
# endregion


# %%
# region recurrent
class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(len(vocab), 8, padding_idx=0)
        self.gru = nn.GRU(8, 16, batch_first=True)
        self.head = nn.Linear(16, 2)
        with torch.no_grad():  # small start values, as Keras uses
            self.embed.weight.uniform_(-0.05, 0.05)
            self.embed.weight[0].zero_()

    def forward(self, ids, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(
            self.embed(ids), lengths, batch_first=True, enforce_sorted=False
        )
        state = self.gru(packed)[1][0]  # after the last real token
        return self.head(state)


torch.manual_seed(SEED)
reader = Reader()
train(reader, 4 if SMOKE else 15)
reader_accuracy = accuracy(reader)
with torch.no_grad():
    short = reader(X_held, L_held).softmax(1)
    long = reader(nn.functional.pad(X_held, (0, 20)), L_held).softmax(1)
padding_change = (short - long).abs().max().item()
print(f"recurrent model, held-out accuracy: {reader_accuracy:.2f}")
print(f"20 extra <pad> change a probability by at most {padding_change:.6f}")
with torch.no_grad():
    probs = reader(*pad([encode(first), encode(second)])).softmax(1)[:, 1]
for sentence, p in zip((first, second), probs.tolist()):
    print(f"{sentence:22s} probability of praise: {p:.2f}")
# endregion

# %%
# region embeddings
table = reader.embed.weight.detach().numpy()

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

cell = nn.RNN(1, 1, batch_first=True)
with torch.no_grad():
    cell.weight_ih_l0.fill_(w)
    cell.weight_hh_l0.fill_(u)
    cell.bias_ih_l0.zero_()
    cell.bias_hh_l0.zero_()
    library = cell(torch.tensor([[[1.0], [-1.0]]]))[1].item()
print(f"nn.RNN with the same weights: {library:7.4f}")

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
    layer = nn.GRU if "GRU" in kind else nn.RNN
    cell = layer(SYMBOLS, WIDTH, batch_first=True)
    if "GRU" in kind:  # PyTorch keeps its blocks in the order reset, update, proposal
        order = np.r_[WIDTH : 2 * WIDTH, 0:WIDTH, 2 * WIDTH : 3 * WIDTH]
        inputs, states, bias = inputs[:, order], states[:, order], bias[order]
    with torch.no_grad():
        cell.weight_ih_l0.copy_(torch.from_numpy(inputs.T.copy()))  # (out, in)
        cell.weight_hh_l0.copy_(torch.from_numpy(states.T.copy()))
        cell.bias_ih_l0.copy_(torch.from_numpy(bias))
        cell.bias_hh_l0.zero_()  # PyTorch has a second bias, which we leave at 0
    return cell


def reach(kind):
    """Slope of the last state for an input d positions back, compared with d = 0."""
    probe = np.random.default_rng(SEED + 2)
    symbols = probe.integers(0, SYMBOLS, (32, 41))
    inputs = torch.from_numpy(np.eye(SYMBOLS, dtype="float32")[symbols])
    inputs.requires_grad_()
    direction = torch.from_numpy(probe.standard_normal(WIDTH).astype("float32"))
    states = build(kind, SEED)(inputs)[0]
    (states[:, -1] @ direction).sum().backward()
    size = inputs.grad.norm(dim=2).mean(dim=0).numpy()[::-1]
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
    return torch.from_numpy(inputs), torch.from_numpy(symbols[:, 0])


def recall(kind, seed):
    cell = build(kind, seed)
    head = nn.Linear(WIDTH, SYMBOLS)
    params = list(cell.parameters()) + list(head.parameters())
    optimiser = torch.optim.Adam(params, lr=0.002)
    loss_fn = nn.CrossEntropyLoss()
    source = np.random.default_rng(seed)
    for step in range(BATCHES):
        inputs, first_symbol = symbols_batch(source, 64)
        optimiser.zero_grad()
        loss_fn(head(cell(inputs)[0][:, -1]), first_symbol).backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        optimiser.step()
    inputs, first_symbol = symbols_batch(np.random.default_rng(seed + 1), 2000)
    with torch.no_grad():
        guess = head(cell(inputs)[0][:, -1]).argmax(dim=1)
    return (guess == first_symbol).float().mean().item()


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
assert right.item() < 1e-6 < careless.abs().max().item()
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
