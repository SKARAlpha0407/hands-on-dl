# %% [markdown]
# # A trail-log writer
# You train a small GPT on made-up trail logs, let it write new ones, and check by code
# how many of them follow the rules and how many are copied.

# %%
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

SMOKE = os.environ.get("HODL_SMOKE") == "1"

# %%
# region corpus
NAMES = "Ada Ben Cleo Dev Elif Finn Gus Hana Ines Juno Kofi Lena".split()
PLACES = ["Elk Lake", "Fox Pass", "Pine Ridge", "the old mill", "Owl Rock", "Red Ford"]
PLACES += ["the hut", "Bear Cave", "Long Bridge", "Ash Wood", "the tarn", "High Moor"]
WEATHER = ["sun", "rain", "fog", "snow", "wind", "hail"]


def grade(km):
    return "easy" if km < 5 else "fair" if km < 10 else "hard"


def log_line(rng):
    name, place = rng.choice(NAMES), rng.choice(PLACES)
    km, weather = int(rng.integers(1, 20)), rng.choice(WEATHER)
    return f"{name}: {km} km to {place} in {weather}, {grade(km)}."


rng = np.random.default_rng(18)
train_lines = [log_line(rng) for _ in range(1500)]
known = set(train_lines)
held_lines = []
while len(held_lines) < 300:  # held-out lines that training never shows
    line = log_line(rng)
    if line not in known:
        held_lines.append(line)

train_text = "\n".join(train_lines) + "\n"
held_text = "\n".join(held_lines) + "\n"
chars = sorted(set(train_text))
vocab = len(chars)
to_id = {c: i for i, c in enumerate(chars)}
train_ids = np.array([to_id[c] for c in train_text])
held_ids = np.array([to_id[c] for c in held_text])
print("\n".join(train_lines[:3]))
print(f"{len(train_ids):,} characters to train on, {len(held_ids):,} held out")
print(f"{vocab} different characters")
print(f"{len(NAMES) * 19 * len(PLACES) * len(WEATHER):,} different lines are possible")
# endregion

# %%
# region batches
CONTEXT = 64


def make_windows(ids, starts):
    x = np.stack([ids[s : s + CONTEXT] for s in starts])
    y = np.stack([ids[s + 1 : s + CONTEXT + 1] for s in starts])  # one step later
    return x, y


x, y = make_windows(train_ids, [0])
print("input: ", repr("".join(chars[i] for i in x[0, :24])))
print("target:", repr("".join(chars[i] for i in y[0, :24])))
x_held, y_held = make_windows(held_ids, range(0, len(held_ids) - CONTEXT - 1, CONTEXT))
print(f"one window holds {CONTEXT} examples, one at every position")
print(f"held-out text: {len(x_held)} windows, {y_held.size:,} characters to predict")
# endregion

# %%
# region baseline
counts = np.ones((vocab, vocab))  # start at 1, so that no pair is impossible
np.add.at(counts, (train_ids[:-1], train_ids[1:]), 1)
pair_probs = counts / counts.sum(axis=1, keepdims=True)

uniform_loss = np.log(vocab)
pair_loss = -np.log(pair_probs[x_held, y_held]).mean()
# Only name, distance, place and weather are chance. No model can predict them.
choices = np.log(len(NAMES) * 19 * len(PLACES) * len(WEATHER))
floor = len(held_lines) * choices / len(held_text)

dice = np.random.default_rng(1)
pair_lines = []
for _ in range(200):
    i, out = to_id["\n"], ""
    while len(out) < 50:
        i = dice.choice(vocab, p=pair_probs[i])
        if chars[i] == "\n":
            break
        out += chars[i]
    pair_lines.append(out)
print("\n".join(pair_lines[:3]))
print(f"loss of uniform guessing: {uniform_loss:.2f}")
print(f"loss of the pair model:   {pair_loss:.2f}")
print(f"lowest loss to hope for:  {floor:.2f}")
# endregion

# %%
# region model
WIDTH, HEADS = 96, 4


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH)
        self.attention = nn.MultiheadAttention(WIDTH, HEADS, batch_first=True)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.mlp = nn.Sequential(
            nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH)
        )

    def forward(self, h):
        t = h.shape[1]
        later = torch.ones(t, t, dtype=torch.bool).triu(1)  # True means blocked
        q = self.norm1(h)
        h = h + self.attention(q, q, q, attn_mask=later, need_weights=False)[0]
        return h + self.mlp(self.norm2(h))


class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(vocab, WIDTH)
        self.positions = nn.Embedding(CONTEXT, WIDTH)
        self.blocks = nn.Sequential(Block(), Block())
        self.norm = nn.LayerNorm(WIDTH)
        self.out = nn.Linear(WIDTH, vocab)
        for table in (self.tokens, self.positions):
            nn.init.normal_(table.weight, std=0.02)

    def forward(self, ids):  # (batch, time)
        h = self.tokens(ids) + self.positions(torch.arange(ids.shape[1]))
        return self.out(self.norm(self.blocks(h)))  # (batch, time, vocab)


torch.manual_seed(18)
model = TinyGPT()
print(f"{sum(p.numel() for p in model.parameters()):,} parameters")
print("scores for one window:", tuple(model(torch.from_numpy(x)).shape))


def next_scores(ids):
    with torch.no_grad():
        return model(torch.from_numpy(ids[:, -CONTEXT:]))[:, -1].numpy()


# endregion

# %%
# region causal_check
other = x.copy()
other[0, 40] = (other[0, 40] + 1) % vocab  # change one later character
with torch.no_grad():
    a, b = model(torch.from_numpy(x)), model(torch.from_numpy(other))
leak = (a - b)[0, :40].abs().max().item()
effect = (a - b)[0, 40:].abs().max().item()
print(f"change before position 40: {leak:.6f}")
print("position 40 onwards changed:", effect > 1e-3)
# endregion


# %%
def draw_losses(losses):
    fig, ax = plt.subplots(figsize=(4.3, 3.6), layout="constrained")
    ax.plot(losses, color="#0b5f8f")
    for value, name, colour in (
        (pair_loss, "pair model", "#bd3216"),
        (floor, "floor", "#23702f"),
    ):
        ax.axhline(value, color=colour, linestyle="--")
        ax.text(len(losses), value + 0.08, name, color=colour, ha="right")
    ax.set_xlabel("step")
    ax.set_ylabel("training loss")
    ax.set_title("The GPT passes\nthe pair model")
    fig.set_label("The training loss falls below the pair model towards the floor")
    plt.show()


# %%
# region train
STEPS = 100 if SMOKE else 600
loss_fn = nn.CrossEntropyLoss()
optimiser = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)


def rate_share(step):  # 50 steps of warm-up, then down along a cosine
    if step < 50:
        return step / 50
    return 0.5 * (1 + np.cos(np.pi * (step - 50) / max(1, STEPS - 50)))


schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, rate_share)
batch_rng = np.random.default_rng(18)
losses = []
for step in range(STEPS):
    starts = batch_rng.integers(0, len(train_ids) - CONTEXT - 1, size=32)
    X_batch, y_batch = map(torch.from_numpy, make_windows(train_ids, starts))
    scores = model(X_batch)
    loss = loss_fn(scores.reshape(-1, vocab), y_batch.reshape(-1))
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()
    schedule.step()
    losses.append(loss.item())

with torch.no_grad():
    scores = model(torch.from_numpy(x_held))
    held_loss = loss_fn(scores.reshape(-1, vocab), torch.from_numpy(y_held).reshape(-1))
held_loss = held_loss.item()
print(f"first loss {losses[0]:.2f}, ln({vocab}) = {np.log(vocab):.2f}")
print(f"held-out loss after {STEPS} steps: {held_loss:.2f}")
print(f"perplexity: {np.exp(held_loss):.2f}, pair model: {np.exp(pair_loss):.2f}")
draw_losses(losses)
# endregion


# %%
# region sample
def softmax(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def pick(scores, temperature, top_k, dice):
    scores = scores / temperature
    if top_k is not None:
        cut = np.sort(scores, axis=-1)[:, -top_k, None]  # the k-th best score
        scores = np.where(scores < cut, -np.inf, scores)
    running = softmax(scores).cumsum(axis=-1)
    draws = dice.random((len(scores), 1)) * running[:, -1:]
    return (running <= draws).sum(axis=-1)


def write_lines(n, temperature, top_k=None, seed=0):
    dice = np.random.default_rng(seed)
    ids = np.full((n, 1), to_id["\n"])  # every line starts after a line break
    for _ in range(50):
        new = pick(next_scores(ids), temperature, top_k, dice)
        ids = np.column_stack([ids, new])
    return ["".join(chars[i] for i in row[1:]).split("\n")[0] for row in ids]


print("\n".join(write_lines(5, temperature=0.8)))
# endregion

# %%
# region temperature
N_LINES = 40 if SMOKE else 200
SETTINGS = [(0.05, None), (0.5, None), (1.0, None), (1.2, None), (2.0, None), (2.0, 3)]
written = {}
for temperature, top_k in SETTINGS:
    label = f"{temperature}" if top_k is None else f"{temperature}, top-k {top_k}"
    written[label] = write_lines(N_LINES, temperature, top_k, seed=2)
    print(f"--- temperature {label}")
    print("\n".join(written[label][:3]))
# endregion


# %%
def draw_measure(table):
    temps = [k for k in table if "top" not in k]
    fig, ax = plt.subplots(figsize=(4.3, 3.6), layout="constrained")
    ax.plot(temps, [table[k][0] * 100 for k in temps], "o-", color="#0b5f8f")
    ax.set_ylim(0, 105)
    ax.set_xlabel("temperature")
    ax.set_ylabel("lines that obey the rules, %")
    ax.set_title("More temperature,\nmore broken lines")
    fig.set_label("The share of valid lines falls as the temperature rises")
    plt.show()


# %%
# region measure
PATTERN = re.compile(r"(\w+): (\d+) km to (.+) in (\w+), (\w+)\.")


def is_valid(line):
    m = PATTERN.fullmatch(line)
    if not m:
        return False
    name, km, place, weather, word = m.groups()
    known_words = name in NAMES and place in PLACES and weather in WEATHER
    return known_words and 1 <= int(km) <= 19 and word == grade(int(km))


def measure(lines):
    valid = np.mean([is_valid(s) for s in lines])
    copied = np.mean([s in known for s in lines])
    return valid, copied, len(set(lines))


table = {label: measure(lines) for label, lines in written.items()}
print(f"{'temperature':<14}{'valid':>7}{'copied':>8}{'different':>11}")
for label, (valid, copied, different) in table.items():
    print(f"{label:<14}{valid:>7.0%}{copied:>8.0%}{different:>11}")
pair_valid = measure(pair_lines)[0]
print(f"pair model: {pair_valid:.0%} of {len(pair_lines)} lines are valid")
print(f"each temperature wrote {N_LINES} lines")
draw_measure(table)
# endregion

# %%
# region checks
assert x_held.shape == y_held.shape and (x_held[0, 1:] == y_held[0, :-1]).all()
assert leak < 1e-5, "a later character changed an earlier output"
assert effect > 1e-3, "the changed character should matter from its place on"
assert pair_valid < 0.1, "the pair model should not follow the rules"
if not SMOKE:  # these need the full 600 steps
    assert held_loss < 0.5 * pair_loss, "the GPT should beat the pair model by far"
    assert held_loss > floor - 0.05, "a loss under the floor would mean a leak"
    assert table["0.5"][0] >= 0.8, "most lines should be valid at temperature 0.5"
    assert table["0.5"][0] > table["1.2"][0], "more temperature, more mistakes"
    assert table["2.0, top-k 3"][0] > table["2.0"][0], "top-k should cut mistakes"
    assert table["0.05"][2] < 0.6 * table["1.0"][2], "near 0 the lines should repeat"
    assert table["1.0"][1] < 0.25, "most lines should be new"
print("All checks passed.")
# endregion
