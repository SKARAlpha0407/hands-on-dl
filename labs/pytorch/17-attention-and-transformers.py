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
import torch
import torch.nn.functional as F
from torch import nn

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
class FixedMemory(nn.Module):
    """A GRU reads the list, then the question. One state has to hold everything."""

    def __init__(self):
        super().__init__()
        self.guest = nn.Embedding(GUESTS, WIDTH)  # starts with spread 1
        self.room = nn.Embedding(ROOMS, WIDTH)
        self.gru = nn.GRU(2 * WIDTH, 64, batch_first=True)
        self.out = nn.Linear(64, ROOMS)

    def forward(self, guests, rooms, asked):
        listed = torch.cat([self.guest(guests), self.room(rooms)], dim=2)
        question = self.guest(asked)
        question = torch.cat([question, torch.zeros_like(question)], dim=1)
        steps = torch.cat([listed, question[:, None]], dim=1)
        states, _ = self.gru(steps)
        return self.out(states[:, -1])  # raw scores, one per room


print(f"GRU model: {sum(p.numel() for p in FixedMemory().parameters()):,} parameters")
# endregion


# %%
# region attention
def attention(q, k, v, mask=None):
    """Scaled dot-product attention. In mask, True means: may look."""
    scores = q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return weights @ v, weights


# By hand: one query, three keys, and a value of one number behind each key.
q = torch.tensor([[2.0, 0.0]])
k = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
v = torch.tensor([[10.0], [20.0], [30.0]])
out, weights = attention(q, k, v)
print("scores ", (q @ k.T)[0].tolist())
print("weights", [round(w, 3) for w in weights[0].tolist()])
print(f"output  {out.item():.2f}")


class Lookup(nn.Module):
    """One attention layer: the asked guest is the query, the list holds the rest."""

    def __init__(self):
        super().__init__()
        self.guest = nn.Embedding(GUESTS, WIDTH)
        self.room = nn.Embedding(ROOMS, WIDTH)
        self.to_q = nn.Linear(WIDTH, WIDTH)
        self.to_k = nn.Linear(WIDTH, WIDTH)
        self.out = nn.Linear(WIDTH, ROOMS)

    def forward(self, guests, rooms, asked, return_weights=False):
        q = self.to_q(self.guest(asked))[:, None]  # (batch, 1, width)
        k = self.to_k(self.guest(guests))  # (batch, pairs, width)
        found, weights = attention(q, k, self.room(rooms))
        scores = self.out(found[:, 0])
        return (scores, weights[:, 0]) if return_weights else scores


print(f"attention model: {sum(p.numel() for p in Lookup().parameters()):,} parameters")
# endregion


# %%
# region train_lookup
def train(kind, pairs):
    torch.manual_seed(SEED)
    model = kind()
    optimiser = torch.optim.Adam(model.parameters(), lr=0.003)
    rng = np.random.default_rng(SEED)  # both models see the same batches
    for _ in range(STEPS):
        *inputs, answer = map(torch.from_numpy, make_lists(rng, pairs, 128))
        loss = F.cross_entropy(model(*inputs), answer)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return model


def accuracy(model, pairs):
    lists = make_lists(np.random.default_rng(SEED + 1), pairs, 2000)  # fresh lists
    *inputs, answer = map(torch.from_numpy, lists)
    with torch.no_grad():
        return (model(*inputs).argmax(1) == answer).float().mean().item()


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
with torch.no_grad():
    _, table = lookups[6](
        torch.from_numpy(guests).repeat(6, 1),
        torch.from_numpy(rooms).repeat(6, 1),
        torch.from_numpy(guests[0]),
        return_weights=True,
    )
print(f"each row adds up to {table.sum(1).min().item():.3f}")
print(f"smallest weight on the right guest: {table.diagonal().min().item():.2f}")
draw_accuracy(results)
draw_map(table.numpy(), guests[0])
# endregion


# %%
# region match_library
def split_heads(x, heads):
    batch, time, width = x.shape
    return x.reshape(batch, time, heads, width // heads).transpose(1, 2)


rng = np.random.default_rng(SEED)
x = torch.from_numpy(rng.standard_normal((2, 5, 8)).astype("float32"))
torch.manual_seed(SEED)
library = nn.MultiheadAttention(embed_dim=8, num_heads=2, batch_first=True)

with torch.no_grad():
    # The library keeps the three projections in one table, stored as (out, in).
    w_q, w_k, w_v = library.in_proj_weight.chunk(3)
    b_q, b_k, b_v = library.in_proj_bias.chunk(3)
    q = split_heads(x @ w_q.T + b_q, 2)  # (batch, heads, time, head_width)
    k = split_heads(x @ w_k.T + b_k, 2)
    v = split_heads(x @ w_v.T + b_v, 2)
    found, weights = attention(q, k, v)
    joined = found.transpose(1, 2).reshape(2, 5, 8)
    mine = library.out_proj(joined)
    theirs, _ = library(x, x, x)
    core = F.scaled_dot_product_attention(q, k, v)
print("q, k and v:", tuple(q.shape), "weights:", tuple(weights.shape))
gap_core = (found - core).abs().max().item()
gap_layer = (mine - theirs).abs().max().item()
print(f"largest gap to F.scaled_dot_product_attention: {gap_core:.0e}")
print(f"largest gap to nn.MultiheadAttention: {gap_layer:.0e}")
# endregion


# %%
# region scaling
rng = np.random.default_rng(SEED)
print("key size  spread of scores  largest of 8 weights: raw  scaled")
tops = {}
for d_k in [4, 64, 1024]:
    q = torch.from_numpy(rng.standard_normal((1000, 1, d_k)))
    k = torch.from_numpy(rng.standard_normal((1000, 8, d_k)))
    scores = q @ k.transpose(1, 2)
    raw = torch.softmax(scores, -1).max(-1).values.mean().item()
    scaled = torch.softmax(scores / d_k**0.5, -1).max(-1).values.mean().item()
    tops[d_k] = (raw, scaled)
    spread = scores.std(correction=0).item()
    print(f"{d_k:8}  {spread:16.1f}  {raw:25.2f}  {scaled:6.2f}")
# endregion

# %%
# region positions
rng = np.random.default_rng(SEED)
x = torch.from_numpy(rng.standard_normal((1, 5, 8)).astype("float32"))
order = torch.tensor([3, 0, 4, 1, 2])
positions = torch.from_numpy(rng.standard_normal((5, 8)).astype("float32"))


def self_attention(x):
    with torch.no_grad():
        return library(x, x, x)[0]


plain = (self_attention(x[:, order]) - self_attention(x)[:, order]).abs().max().item()
placed = self_attention(x[:, order] + positions)
placed_gap = (placed - self_attention(x + positions)[:, order]).abs().max().item()
print(f"shuffled in, shuffled out, without positions: gap {plain:.0e}")
print(f"the same test with positions added:           gap {placed_gap:.2f}")
# endregion

# %%
# region mask
allowed = torch.ones(5, 5, dtype=torch.bool).tril()  # True = may look
later = x.clone()
later[0, -1] += 10  # change the last token only


def leak(**how):
    """How far do the outputs for positions 0 to 3 move?"""
    with torch.no_grad():
        before, _ = library(x, x, x, **how)
        after, _ = library(later, later, later, **how)
    return (after - before)[0, :-1].abs().max().item()


leaks = {
    "no mask": leak(),
    "causal mask": leak(attn_mask=~allowed),  # this layer: True = blocked
    "mask the wrong way round": leak(attn_mask=allowed),
}
for name, moved in leaks.items():
    print(f"{name:25} earlier outputs move by {moved:.3f}")
# endregion


# %%
# region block
class Block(nn.Module):
    def __init__(self, width=32, heads=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, x):
        time = x.shape[1]
        blocked = torch.ones(time, time, dtype=torch.bool).triu(1)
        h = self.norm1(x)
        x = x + self.attention(h, h, h, attn_mask=blocked, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


torch.manual_seed(SEED)
blocks = nn.Sequential(Block(), Block())
x = torch.from_numpy(rng.standard_normal((2, 6, 32)).astype("float32"))
later = x.clone()
later[:, -1] *= -1  # adding a constant would not do: layer norm removes it
with torch.no_grad():
    block_leak = (blocks(later) - blocks(x))[:, :-1].abs().max().item()
out = blocks(x)
out.square().mean().backward()
reached = sum(p.grad is not None and bool(p.grad.any()) for p in blocks.parameters())
total = len(list(blocks.parameters()))
count = sum(p.numel() for p in Block().parameters())
print("in", tuple(x.shape), "out", tuple(out.shape))
print(f"one block: {count:,} parameters")
print(f"two blocks, last token changed: earlier outputs move by {block_leak:.3f}")
print(f"gradient reaches {reached} of {total} parameter tensors")
# endregion

# %%
# region checks
assert out.shape[-1] == 32 and reached == total
assert torch.allclose(found, core, atol=1e-5), "own attention matches the library"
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
