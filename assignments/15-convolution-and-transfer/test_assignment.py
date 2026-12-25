import numpy as np
import pytest

OLD = [
    "...#... ...#... ...#... ####### ...#... ...#... ...#...",
    "#.....# .#...#. ..#.#.. ...#... ..#.#.. .#...#. #.....#",
    "####### #.....# #.....# #.....# #.....# #.....# #######",
    "...#... ..#.#.. .#...#. #.....# .#...#. ..#.#.. ...#...",
    "####### ...#... ...#... ...#... ...#... ...#... ...#...",
    "#...... #...... #...... #...... #...... #...... #######",
    "####### ....... ....... ####### ....... ....... #######",
    "......# .....#. ....#.. ...#... ..#.... .#..... #......",
]
NEW = [
    "#.....# #.....# #.....# ####### #.....# #.....# #.....#",
    "#.....# #.....# #.....# #.....# #.....# #.....# #######",
    "####### .....#. ....#.. ...#... ..#.... .#..... #######",
    "...#... ..###.. .#.#.#. #..#..# ...#... ...#... ...#...",
]


def make(shapes, per_class, seed):
    """Noisy 20 by 20 pictures with a shape somewhere on each, and their labels."""
    rng = np.random.default_rng(seed)
    stamps = [np.array([[c == "#" for c in r] for r in s.split()]) for s in shapes]
    y = rng.permutation(np.repeat(np.arange(len(stamps)), per_class))
    X = rng.normal(0, 0.25, (len(y), 20, 20)).astype("float32")
    for picture, label in zip(X, y):
        row, column = rng.integers(0, 14, 2)
        picture[row : row + 7, column : column + 7] += stamps[label]
    return X, y


def is_torch(impl):
    return hasattr(impl, "torch")


def seed_all(impl, seed):
    if is_torch(impl):
        impl.torch.manual_seed(seed)
    else:
        impl.keras.utils.set_random_seed(seed)


def state(impl, model):
    """(trained weights of the body, its averages, the weights of the head)."""
    if is_torch(impl):

        def arrays(items):
            return [v.detach().numpy().copy() for v in items]

        averages = [v for k, v in model[0].named_buffers() if "running" in k]
        return (
            arrays(model[0].parameters()),
            arrays(averages),
            arrays(model[1].parameters()),
        )
    body = model.get_layer("body")

    def read(items):
        return [np.array(v.numpy()) for v in items]

    weights = [v for layer in body.layers for v in layer.weights]
    averages = [v for v in weights if "moving" in v.path]
    learned = [v for v in weights if "moving" not in v.path]
    return read(learned), read(averages), read(model.layers[-1].weights)


def largest_change(a, b):
    return max(float(np.abs(x - y).max()) for x, y in zip(a, b))


@pytest.fixture(scope="module")
def trained(impl):
    """A body trained on eight shapes. The same model serves every test."""
    seed_all(impl, 0)
    model = impl.build_cnn(8)
    impl.fit(model, *make(OLD, 200, seed=1), epochs=6, rate=0.01)
    return model


@pytest.mark.parametrize(
    "args, size",
    [((20, 3), 18), ((20, 3, 1), 20), ((6, 3, 0, 2), 2), ((28, 5, 2, 2), 14)],
)
def test_output_size(impl, args, size):
    got = impl.conv_output_size(*args)
    assert got == size, f"conv_output_size{args} is {size}, not {got}."


def test_the_network_is_small_and_learns(impl, trained):
    if is_torch(impl):
        total = sum(p.numel() for p in trained.parameters())
    else:
        total = sum(int(np.prod(w.shape)) for w in trained.trainable_weights)
    assert total <= 30_000, f"{total:,} parameters: the limit is 30,000."
    assert state(impl, trained)[1], "The body needs batch norm layers."
    X, y = make(OLD, 25, seed=2)
    scores = impl.predict(trained, X)
    assert scores.shape == (200, 8), f"Expected scores (200, 8), got {scores.shape}."
    assert scores.min() < 0, "Return raw scores, without softmax."
    right = np.mean(scores.argmax(1) == y)
    assert right > 0.9, f"{right:.2f} right on moved shapes. Pool over all positions."


def test_new_head_keeps_the_body(impl, trained):
    before = state(impl, trained)
    new = impl.replace_head(trained, 4)
    after = state(impl, new)
    assert impl.predict(new, make(NEW, 2, seed=3)[0]).shape == (8, 4), "4 scores."
    assert largest_change(before[0], after[0]) == 0, "Keep the trained weights."
    assert largest_change(before[1], after[1]) == 0, "Keep the trained averages."
    impl.fit(new, *make(NEW, 5, seed=4), epochs=3, rate=0.01)
    assert largest_change(before[0], state(impl, trained)[0]) == 0, (
        "Training the new model changed the old one. Copy the body."
    )


def run(impl, trained, **settings):
    """The state after transfer, next to the state it started from."""
    before = state(impl, trained)
    new = impl.transfer(trained, *make(NEW, 5, seed=5), 4, **settings)
    old = state(impl, trained)
    assert largest_change(before[0] + before[1], old[0] + old[1]) == 0, (
        "`transfer` changed the model that it was given."
    )
    return before, state(impl, new)


def test_frozen_stage(impl, trained):
    before, after = run(impl, trained, fine_epochs=0)
    assert largest_change(before[0], after[0]) == 0, "Frozen weights moved."
    assert largest_change(before[1], after[1]) == 0, (
        "The batch-norm averages moved. Keep the body in evaluation mode."
    )


def test_the_head_learns_at_its_own_rate(impl, trained):
    # The first step of Adam moves each weight by the rate. With 20 pictures, one
    # epoch is one step, and two runs from one seed start from the same new head.
    seed_all(impl, 7)
    zero = run(impl, trained, head_epochs=0, fine_epochs=0)[1][2]
    seed_all(impl, 7)
    one = run(impl, trained, head_epochs=1, fine_epochs=0)[1][2]
    moved = largest_change(zero, one)
    assert 0.005 < moved < 0.011, f"One head step moved {moved:.5f}, not 0.01."


def test_the_body_moves_at_the_small_rate(impl, trained):
    before, after = run(impl, trained, head_epochs=0, fine_epochs=1)
    moved = largest_change(before[0], after[0])
    assert moved > 0, "The body did not move: unfreeze it for the second stage."
    assert moved < 0.00033, f"One step moved the body by {moved:.5f}: use fine_rate."
    assert largest_change(before[1], after[1]) == 0, (
        "The batch-norm averages moved while fine-tuning."
    )


def test_beats_a_fresh_start(impl, trained):
    X_test, y_test = make(NEW, 100, seed=6)
    fresh, borrowed = [], []
    for draw in (0, 1000, 2000):
        seed_all(impl, draw)
        few = make(NEW, 5, seed=10 + draw)
        scratch = impl.build_cnn(4)
        impl.fit(scratch, *few, epochs=60, rate=0.01)
        fresh.append(np.mean(impl.predict(scratch, X_test).argmax(1) == y_test))
        new = impl.transfer(trained, *few, 4)
        borrowed.append(np.mean(impl.predict(new, X_test).argmax(1) == y_test))
    a, b = np.mean(borrowed), np.mean(fresh)
    print(f"transfer {a:.3f}, fresh start {b:.3f}")
    assert a > 0.85, f"Average accuracy {a:.2f} over three draws, expected over 0.85."
    assert a > b + 0.07, f"Transfer {a:.2f} is not 7 points above a fresh {b:.2f}."
