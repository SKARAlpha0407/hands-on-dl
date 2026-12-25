"""Tests for the VAE assignment. They run in PyTorch and in TensorFlow."""

import functools

import numpy as np
import pytest
from sklearn.datasets import load_digits

SEED = 0


class Frame:
    def __init__(self, impl):
        self.impl = impl
        self.torch = hasattr(impl, "torch")

    def tensor(self, values):
        values = np.asarray(values, "float32")
        if self.torch:
            return self.impl.torch.from_numpy(values.copy())
        return self.impl.tf.constant(values)

    def numpy(self, value):
        return value.detach().numpy() if self.torch else value.numpy()


@pytest.fixture
def frame(impl):
    return Frame(impl)


def data():
    digits = load_digits()
    order = np.random.default_rng(19).permutation(1797)
    X = digits.data[order].astype("float32") / 16
    return X[:1257], X[1527:]


def test_kl_by_hand(frame):
    # Row 1: mean (1, 0), variance 1: 0.5 * 1 = 0.5. Row 2: mean 0, spreads 2 and 1:
    # 0.5 * (4 - 1 - ln 4) = 0.8069.
    mean = frame.tensor([[1, 0], [0, 0]])
    logvar = frame.tensor([[0, 0], [np.log(4), 0]])
    got = frame.numpy(frame.impl.kl_loss(mean, logvar))
    assert got.shape == (2,), f"one number for each row, not shape {got.shape}"
    np.testing.assert_allclose(got, [0.5, 0.8069], atol=1e-3)


def test_kl_agrees_with_sampling(frame):
    # KL is the average of ln q(z) - ln p(z) over draws z from the cloud q.
    mean, spread = np.array([0.7, -1.2]), np.array([0.3, 1.5])
    z = mean + spread * np.random.default_rng(1).standard_normal((200_000, 2))
    log_q = -0.5 * ((z - mean) / spread) ** 2 - np.log(spread)
    sampled = (log_q + 0.5 * z**2).sum(axis=1).mean()
    got = frame.numpy(
        frame.impl.kl_loss(frame.tensor([mean]), frame.tensor([2 * np.log(spread)]))
    )
    assert abs(float(got[0]) - sampled) < 0.03, f"sampling gives {sampled:.3f}"


def test_reparameterise(frame):
    z = frame.impl.reparameterise(
        frame.tensor([[1, -1]]),
        frame.tensor([[np.log(4), np.log(0.25)]]),
        frame.tensor([[0.5, 2.0]]),
    )
    np.testing.assert_allclose(frame.numpy(z), [[2.0, 0.0]], atol=1e-5)


def fresh(frame):
    if frame.torch:
        frame.impl.torch.manual_seed(SEED)
    else:
        frame.impl.keras.utils.set_random_seed(SEED)
    return frame.impl.VAE()


def test_shapes_and_range(frame):
    model = fresh(frame)
    mean, logvar = model.encode(frame.tensor(data()[1][:5]))
    assert tuple(mean.shape) == (5, 2) and tuple(logvar.shape) == (5, 2)
    images = frame.numpy(model.decode(frame.tensor(np.full((3, 2), 30.0))))
    assert images.shape == (3, 64)
    assert images.min() >= 0 and images.max() <= 1, "pixels lie between 0 and 1"


def test_loss_is_error_plus_pull_times_kl(frame):
    model = fresh(frame)
    x = data()[1][:7]
    noise = np.random.default_rng(2).standard_normal((7, 2)).astype("float32")
    mean, logvar = model.encode(frame.tensor(x))
    code = frame.impl.reparameterise(mean, logvar, frame.tensor(noise))
    error = ((frame.numpy(model.decode(code)) - x) ** 2).sum(axis=1)
    kl = frame.numpy(frame.impl.kl_loss(mean, logvar))
    for pull in (0.0, 0.1, 3.0):
        got = float(frame.numpy(model.loss(frame.tensor(x), frame.tensor(noise), pull)))
        assert got == pytest.approx(float((error + pull * kl).mean()), rel=1e-4), (
            "add up over pixels, add pull times KL, then average over the rows"
        )


def test_gradients_reach_the_encoder(frame):
    model = fresh(frame)
    x = frame.tensor(data()[0][:16])
    noise = frame.tensor(np.ones((16, 2)))
    if frame.torch:
        model.loss(x, noise, 0.0).backward()
        grads = [p.grad for p in model.encoder.parameters()]
    else:
        with frame.impl.tf.GradientTape() as tape:
            loss = model.loss(x, noise, 0.0)  # pull 0: only the rebuilding term
        grads = tape.gradient(loss, model.encoder.trainable_variables)
    assert grads, "the encoder has no weights"
    for grad in grads:
        assert grad is not None and np.abs(frame.numpy(grad)).sum() > 0, (
            "no slope arrives at the encoder: was the chain cut?"
        )


@functools.cache
def trained(name):
    impl = trained.impls[name]
    frame = Frame(impl)
    model = fresh(frame)
    X_train = data()[0]
    rng = np.random.default_rng(SEED)
    if frame.torch:
        optimiser = impl.torch.optim.Adam(model.parameters(), lr=0.002)
    else:
        optimiser = impl.keras.optimizers.Adam(learning_rate=0.002)

        @impl.tf.function
        def step(x, noise):
            with impl.tf.GradientTape() as tape:
                loss = model.loss(x, noise, 0.1)
            weights = model.trainable_variables
            optimiser.apply(tape.gradient(loss, weights), weights)

    for _ in range(1500):
        x = frame.tensor(X_train[rng.integers(0, len(X_train), 64)])
        noise = frame.tensor(rng.standard_normal((64, 2)))
        if frame.torch:
            optimiser.zero_grad()
            model.loss(x, noise, 0.1).backward()
            optimiser.step()
        else:
            step(x, noise)
    return model


trained.impls = {}


@pytest.fixture
def model(impl):
    trained.impls[impl.__name__] = impl
    return trained(impl.__name__)


def scores(frame, model, x):
    return np.asarray(frame.numpy(frame.impl.anomaly_scores(model, frame.tensor(x))))


def test_scores_are_errors_of_the_mean(frame, model):
    x = data()[1]
    mean, _ = model.encode(frame.tensor(x))
    want = ((frame.numpy(model.decode(mean)) - x) ** 2).sum(axis=1)
    got = scores(frame, model, x)
    assert got.shape == (len(x),), "one score for each image"
    np.testing.assert_allclose(got, want, rtol=1e-4)
    np.testing.assert_allclose(got, scores(frame, model, x), rtol=1e-6)


def test_beats_the_average_image(frame, model):
    X_train, X_test = data()
    baseline = ((X_test - X_train.mean(axis=0)) ** 2).sum(axis=1).mean()
    error = scores(frame, model, X_test).mean()
    assert error < 0.7 * baseline, f"error {error:.2f}, average image {baseline:.2f}"


def test_stuck_row_scores_higher(frame, model):
    X_train, X_test = data()
    broken = X_test.copy()
    broken[:, 24:32] = 1.0
    level = np.percentile(scores(frame, model, X_train), 95)
    assert (scores(frame, model, broken) > level).mean() > 0.8
    assert (scores(frame, model, X_test) > level).mean() < 0.2
