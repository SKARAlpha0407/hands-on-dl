"""Tests for the tiny GPT and its sampler, in either framework."""

import numpy as np
import pytest

CONFIG = {"vocab": 11, "context": 8, "width": 32, "heads": 4, "blocks": 2}


class Torch:
    def __init__(self):
        import torch

        self.torch = torch
        torch.manual_seed(18)

    def scores(self, model, ids):
        with self.torch.no_grad():
            return model(self.torch.from_numpy(np.asarray(ids))).numpy()

    def parameters(self, model):
        return sum(p.numel() for p in model.parameters())

    def fake(self, context, rule):
        """A model with known scores. `rule` maps a window of ids to (time, vocab)."""
        torch = self.torch

        class Fake(torch.nn.Module):
            def forward(self, ids):
                assert ids.shape[1] <= context, "the model saw more than its context"
                table = rule(ids[0].numpy()).astype("float32")
                return torch.from_numpy(table)[None]

        model = Fake()
        model.context = context
        return model

    def train(self, model, x, y):
        torch = self.torch
        optimiser = torch.optim.AdamW(model.parameters(), lr=0.003)
        loss_fn = torch.nn.CrossEntropyLoss()
        for first in range(0, len(x), 32):
            scores = model(torch.from_numpy(x[first : first + 32]))
            target = torch.from_numpy(y[first : first + 32])
            loss = loss_fn(scores.flatten(0, 1), target.flatten())
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()


class TensorFlow:
    def __init__(self):
        import tensorflow as tf

        self.tf = tf
        tf.keras.utils.set_random_seed(18)

    def scores(self, model, ids):
        return model(self.tf.constant(np.asarray(ids))).numpy()

    def parameters(self, model):
        return model.count_params()

    def fake(self, context, rule):
        """A model with known scores. `rule` maps a window of ids to (time, vocab)."""
        tf = self.tf

        class Fake(tf.keras.Model):
            def call(self, ids):
                assert ids.shape[1] <= context, "the model saw more than its context"
                table = rule(ids[0].numpy()).astype("float32")
                return tf.constant(table)[None]

        model = Fake()
        model.context = context
        return model

    def train(self, model, x, y):
        keras = self.tf.keras
        model.compile(
            optimizer=keras.optimizers.AdamW(0.003),
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        )
        model.fit(x, y, batch_size=32, shuffle=False, verbose=0)


@pytest.fixture
def fw(request):
    name = request.config.getoption("framework")
    return Torch() if name == "pytorch" else TensorFlow()


def ids_of(shape, seed=0):
    return np.random.default_rng(seed).integers(0, CONFIG["vocab"], size=shape)


def test_targets_are_one_step_later(impl):
    # by hand: 6 tokens and a context of 3 give 3 windows
    x, y = impl.make_windows(np.array([5, 1, 4, 2, 0, 3]), 3)
    assert np.asarray(x).tolist() == [[5, 1, 4], [1, 4, 2], [4, 2, 0]]
    assert np.asarray(y).tolist() == [[1, 4, 2], [4, 2, 0], [2, 0, 3]], (
        "each target is the input moved one place later"
    )


def test_one_score_for_every_token_at_every_position(impl, fw):
    model = impl.TinyGPT(CONFIG)
    assert model.context == 8
    assert fw.scores(model, ids_of((2, 8))).shape == (2, 8, 11)
    assert fw.scores(model, ids_of((1, 3))).shape == (1, 3, 11), "shorter input"


def test_later_tokens_cannot_change_earlier_outputs(impl, fw):
    model = impl.TinyGPT(CONFIG)
    ids = ids_of((1, 8))
    before = fw.scores(model, ids)
    other = ids.copy()
    other[0, 5] = (other[0, 5] + 1) % 11
    after = fw.scores(model, other)
    assert np.allclose(before[0, :5], after[0, :5], atol=1e-5), (
        "a later token changed an earlier output: block the future with a causal mask"
    )
    assert not np.allclose(before[0, 5], after[0, 5], atol=1e-4), (
        "a position should see its own token"
    )
    assert not np.allclose(before[0, 7], after[0, 7], atol=1e-4), (
        "later positions should see earlier tokens: is there attention?"
    )


def test_the_order_of_earlier_tokens_matters(impl, fw):
    # one block, because a second one would pick up order through the causal mask
    model = impl.TinyGPT({**CONFIG, "blocks": 1})
    a = fw.scores(model, np.array([[1, 2, 3, 4]]))[0, -1]
    b = fw.scores(model, np.array([[2, 1, 3, 4]]))[0, -1]
    assert not np.allclose(a, b, atol=1e-5), "add an embedding of the position"


def test_config_decides_the_number_of_blocks(impl, fw):
    sizes = []
    for blocks in (1, 2, 3):
        model = impl.TinyGPT({**CONFIG, "blocks": blocks})
        fw.scores(model, ids_of((1, 8)))  # Keras builds the weights on first use
        sizes.append(fw.parameters(model))
    assert sizes[1] - sizes[0] == sizes[2] - sizes[1] > 0, (
        'make config["blocks"] blocks, each with its own weights'
    )


def trail_text(lines, rng):
    names = "Ada Ben Cleo Dev Elif Finn".split()
    places = ["Elk Lake", "Fox Pass", "Owl Rock", "the hut"]
    out = []
    for _ in range(lines):
        km = int(rng.integers(1, 20))
        word = "easy" if km < 5 else "fair" if km < 10 else "hard"
        out.append(f"{rng.choice(names)}: {km} km to {rng.choice(places)}, {word}.\n")
    return "".join(out)


def test_200_steps_beat_the_pair_model(impl, fw):
    rng = np.random.default_rng(18)
    text, held = trail_text(600, rng), trail_text(100, rng)
    chars = sorted(set(text + held))
    ids = np.array([chars.index(c) for c in text])
    held_ids = np.array([chars.index(c) for c in held])
    context = 32
    model = impl.TinyGPT(
        {**CONFIG, "vocab": len(chars), "context": context, "width": 64}
    )
    x, y = impl.make_windows(ids, context)
    rows = rng.integers(0, len(x), size=200 * 32)
    fw.train(model, np.asarray(x)[rows], np.asarray(y)[rows])

    counts = np.ones((len(chars), len(chars)))
    np.add.at(counts, (ids[:-1], ids[1:]), 1)
    probs = counts / counts.sum(axis=1, keepdims=True)
    starts = range(0, len(held_ids) - context - 1, context)
    X = np.stack([held_ids[s : s + context] for s in starts])
    Y = np.stack([held_ids[s + 1 : s + context + 1] for s in starts])
    pair_loss = -np.log(probs[X, Y]).mean()
    scores = fw.scores(model, X).astype("float64")
    scores -= scores.max(axis=-1, keepdims=True)
    log_p = scores - np.log(np.exp(scores).sum(axis=-1, keepdims=True))
    loss = -np.take_along_axis(log_p, Y[..., None], axis=-1).mean()
    print(f"held-out loss {loss:.3f}, pair model {pair_loss:.3f}")
    assert loss < 0.7 * pair_loss, f"loss {loss:.2f}, pair model {pair_loss:.2f}"


def count_up(window):
    """The last position says last + 1. Earlier positions say something else."""
    table = np.zeros((len(window), 6))
    table[:-1, 0] = 50
    table[-1, (window[-1] + 1) % 6] = 50
    return table


def fixed(values):
    return lambda window: np.tile(np.array(values, dtype="float64"), (len(window), 1))


def test_generate_feeds_each_token_back(impl, fw):
    out = impl.generate(fw.fake(4, count_up), [0, 1], 7, 1.0, None, seed=0)
    assert [int(t) for t in out] == [0, 1, 2, 3, 4, 5, 0, 1, 2], (
        "keep the prompt, use the scores of the last position, append, and repeat"
    )


def drawn(impl, fw, values, temperature, top_k, n=600, seed=0):
    out = impl.generate(fw.fake(4, fixed(values)), [0], n, temperature, top_k, seed)
    assert len(out) == n + 1
    return np.bincount(np.array(out[1:], dtype=int), minlength=len(values)) / n


def test_top_k_never_returns_an_excluded_token(impl, fw):
    share = drawn(impl, fw, [1.0, 2.0, 0.5, 1.5], 2.0, 2)
    assert share[0] == 0 and share[2] == 0, f"excluded tokens were drawn: {share}"
    assert share[1] > 0.4 and share[3] > 0.3, "draw among the kept, do not take the top"


def test_near_zero_temperature_takes_the_top(impl, fw):
    share = drawn(impl, fw, [1.0, 2.0, 1.9, 0.0], 0.001, None, n=50)
    assert share[1] == 1, f"near temperature 0 only the best token is left: {share}"


def test_temperature_divides_the_scores(impl, fw):
    # by hand: scores ln 4 and 0 give odds of 4 to 1 at T = 1 and 2 to 1 at T = 2
    values = [np.log(4), 0.0]
    assert abs(drawn(impl, fw, values, 1.0, None, n=1500)[0] - 0.8) < 0.04
    assert abs(drawn(impl, fw, values, 2.0, None, n=1500)[0] - 2 / 3) < 0.04


def test_the_seed_decides(impl, fw):
    model = fw.fake(4, fixed([0.0, 0.0, 0.0]))
    a = list(impl.generate(model, [0], 30, 1.0, None, 1))
    assert a == list(impl.generate(model, [0], 30, 1.0, None, 1)), (
        "same seed, same text"
    )
    assert a != list(impl.generate(model, [0], 30, 1.0, None, 2)), "use the seed"
