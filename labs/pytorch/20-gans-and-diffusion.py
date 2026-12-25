# %% [markdown]
# # Eight islands
# Three ways to make new points that look like eight small clusters: a network trained
# with squared error, a generative adversarial network and a diffusion model.

# %%
import os

SMOKE = os.environ.get("HODL_SMOKE") == "1"

# %%
# region data
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

seed = 20
rng = np.random.default_rng(seed)
torch.manual_seed(seed)

angles = np.arange(8) * np.pi / 4
centres = 2 * np.stack([np.cos(angles), np.sin(angles)], axis=1)  # a ring of radius 2
which = rng.integers(0, 8, 4000)
X = (centres[which] + rng.normal(0, 0.05, (4000, 2))).astype("float32")
data = torch.from_numpy(X)


def real_batch(size=256):
    return data[rng.integers(0, len(data), size)]


def noise_batch(size=256, width=8):
    return torch.from_numpy(rng.standard_normal((size, width)).astype("float32"))


def coverage(points):
    """Islands reached, and the share of points that lie on an island."""
    away = np.linalg.norm(points[:, None] - centres[None], axis=2)  # (n, 8)
    close = away.min(axis=1) < 0.25  # five spreads of an island
    count = np.bincount(away.argmin(axis=1)[close], minlength=8)
    reached = int((count >= 0.01 * len(points)).sum())  # at least 1 point in 100
    return reached, float(close.mean())


print(f"{len(X)} points on {len(centres)} islands")
reached, share = coverage(X)
print(f"real data: {reached} of 8 islands, {share:.0%} of points on an island")
# endregion

# %%
gan_steps, diffusion_steps = 2500, 3000
if SMOKE:
    gan_steps, diffusion_steps = 200, 400


def draw(points, title, alt, ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(4.3, 4.0), layout="constrained")
        fig.set_label(alt)
    ax.scatter(*centres.T, s=260, facecolors="none", edgecolors="#23702f")
    ax.scatter(*points.T, s=5, color="#0b5f8f")
    ax.set_title(title, fontsize=14)
    ax.set_xlim(-2.7, 2.7)
    ax.set_ylim(-2.7, 2.7)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=14)
    if own:
        plt.show()


def draw_grid(panels, alt):
    fig, axes = plt.subplots(2, 2, figsize=(4.3, 4.8), layout="constrained")
    fig.set_label(alt)
    for ax, (title, points) in zip(axes.flat, panels):
        draw(points, title, "", ax=ax)
    plt.show()


# %%
# region average_fails
def make_net(inputs, outputs, activation):
    return nn.Sequential(
        nn.Linear(inputs, 128),
        activation(),
        nn.Linear(128, 128),
        activation(),
        nn.Linear(128, outputs),
    )


plain = make_net(8, 2, nn.ReLU)
optimiser = torch.optim.Adam(plain.parameters(), lr=0.001)
for step in range(1000):
    # noise goes in, and the "right answer" is some real point, picked at random
    loss = nn.functional.mse_loss(plain(noise_batch()), real_batch())
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()

with torch.no_grad():
    average_points = plain(noise_batch(1000)).numpy()
radius = np.linalg.norm(average_points, axis=1).mean()
reached, share = coverage(average_points)
print(f"last loss {loss.item():.2f}")
print(f"average distance from the centre: {radius:.2f} (real points: 2.00)")
print(f"islands reached: {reached} of 8")
draw(
    average_points,
    "Squared error: every point\nlands in the middle",
    "All generated points sit in the centre of the ring, far from the eight islands",
)
# endregion


# %%
# region gan
def train_gan(generator_updates, steps):
    """One critic update, then `generator_updates` generator updates, `steps` times."""
    torch.manual_seed(seed)
    generator = make_net(8, 2, nn.ReLU)
    critic = make_net(2, 1, lambda: nn.LeakyReLU(0.2))
    g_opt = torch.optim.Adam(generator.parameters(), lr=0.001, betas=(0.5, 0.999))
    c_opt = torch.optim.Adam(critic.parameters(), lr=0.001, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    ones, zeros = torch.ones(256, 1), torch.zeros(256, 1)
    history = []
    for step in range(1, steps + 1):
        # the critic learns: real is 1, made is 0. detach() leaves the generator alone
        made = generator(noise_batch()).detach()
        c_loss = bce(critic(real_batch()), ones) + bce(critic(made), zeros)
        c_opt.zero_grad()
        c_loss.backward()
        c_opt.step()

        for _ in range(generator_updates):
            # the generator learns: it wants the critic to answer 1 for its points
            g_loss = bce(critic(generator(noise_batch())), ones)
            g_opt.zero_grad()
            g_loss.backward()
            g_opt.step()

        if step % (steps // 5) == 0:
            with torch.no_grad():
                reached, _ = coverage(generator(noise_batch(1000)).numpy())
            history.append((step, c_loss.item(), g_loss.item(), reached))
    return generator, history


def report(history):
    print("step  critic loss  generator loss  islands")
    for step, c_loss, g_loss, reached in history:
        print(f"{step:4d} {c_loss:12.2f} {g_loss:15.2f} {reached:8d}")


def gan_sample(generator, n):
    with torch.no_grad():
        return generator(noise_batch(n)).numpy()


balanced, balanced_history = train_gan(1, gan_steps)
balanced_points = gan_sample(balanced, 1000)
report(balanced_history)
reached, share = coverage(balanced_points)
print(f"at the end: {reached} of 8 islands, {share:.0%} of points on an island")
draw(
    balanced_points,
    f"Balanced GAN: {reached} of 8\nislands reached",
    "Points from the balanced GAN lie on the islands around the ring",
)
# endregion

# %%
# region collapse
greedy, greedy_history = train_gan(5, gan_steps)  # the only change: 5, not 1
greedy_points = gan_sample(greedy, 1000)
report(greedy_history)
reached, share = coverage(greedy_points)
print(f"at the end: {reached} of 8 islands, {share:.0%} of points on an island")
draw(
    greedy_points,
    f"Five generator updates:\n{reached} of 8 islands reached",
    "Points from the unbalanced GAN miss most of the eight islands",
)
# endregion

# %%
# region noising
levels = 100
beta = np.linspace(0.0001, 0.1, levels).astype("float32")  # noise added at each level
keep = np.cumprod(1 - beta)  # how much of the clean variance is left (alpha bar)


def add_noise(x0, t, noise):
    """Jump from clean points straight to noise level t."""
    a = keep[t].reshape(-1, 1)
    return np.sqrt(a) * x0 + np.sqrt(1 - a) * noise


# the slow way: one small step after another
slow = np.full(100_000, 2.0, dtype="float32")
for t in range(50):
    fresh = rng.standard_normal(len(slow))
    slow = np.sqrt(1 - beta[t]) * slow + np.sqrt(beta[t]) * fresh
fast = add_noise(np.full((100_000, 1), 2.0), 49, rng.standard_normal((100_000, 1)))
print("50 levels on a point at 2.0   mean  spread")
print(f"50 small steps             {slow.mean():7.3f} {slow.std():7.3f}")
print(f"one jump                   {fast.mean():7.3f} {fast.std():7.3f}")
print(f"by the formula             {2 * np.sqrt(keep[49]):7.3f}", end="")
print(f" {np.sqrt(1 - keep[49]):7.3f}")
print()
print("level  signal kept  noise spread")
for t in [0, 24, 49, 99]:
    print(f"{t:5d} {np.sqrt(keep[t]):12.3f} {np.sqrt(1 - keep[t]):13.3f}")

pictures = np.random.default_rng(1).standard_normal((800, 2))  # for the chart only
draw_grid(
    [(f"level {t}", add_noise(X[:800], t, pictures)) for t in (0, 24, 49, 99)],
    "The eight islands fade into one round cloud as the noise level rises",
)
# endregion


# %%
# region denoiser
def features(x, t):
    """The point, and the noise level written as numbers a network can use."""
    share = torch.as_tensor(t, dtype=torch.float32).reshape(-1, 1) / levels
    waves = [torch.sin(share * k * np.pi) for k in (1, 2, 4)]
    waves += [torch.cos(share * k * np.pi) for k in (1, 2, 4)]
    return torch.cat([x, share] + waves, dim=1)


torch.manual_seed(seed)
denoiser = make_net(9, 2, nn.ReLU)
optimiser = torch.optim.Adam(denoiser.parameters(), lr=0.003)
losses = []
for step in range(diffusion_steps):
    x0 = real_batch().numpy()
    t = rng.integers(0, levels, len(x0))  # a random level for every point
    noise = noise_batch(len(x0), 2)
    noisy = torch.from_numpy(add_noise(x0, t, noise.numpy()))
    loss = nn.functional.mse_loss(denoiser(features(noisy, t)), noise)
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()
    losses.append(loss.item())

print(f"loss over the first 100 steps: {np.mean(losses[:100]):.2f}")
print(f"loss over the last 100 steps:  {np.mean(losses[-100:]):.2f}")
# endregion


# %%
# region sample
def diffusion_sample(n, keep_at=()):
    x = noise_batch(n, 2)  # level 99: nothing but noise
    snapshots = {}
    with torch.no_grad():
        for t in reversed(range(levels)):
            guess = denoiser(features(x, np.full(n, t)))  # which noise is in x?
            x = x - float(beta[t] / np.sqrt(1 - keep[t])) * guess  # remove a part
            x = x / float(np.sqrt(1 - beta[t]))
            if t > 0:  # put a little fresh noise back, except at the very end
                x = x + float(np.sqrt(beta[t])) * noise_batch(n, 2)
            if t in keep_at:
                snapshots[t] = x.numpy().copy()
    return x.numpy(), snapshots


diffusion_points, snapshots = diffusion_sample(1000, keep_at=(75, 50, 25, 0))
print("level  islands  on an island")
for t, points in snapshots.items():
    reached, share = coverage(points)
    print(f"{t:5d} {reached:8d} {share:13.0%}")
draw_grid(
    [(f"after level {t}", points) for t, points in snapshots.items()],
    "Starting as a cloud, the points gather on the eight islands",
)
# endregion

# %%
# region compare
results = {
    "squared error": (average_points, 1),
    "GAN, balanced": (balanced_points, 1),
    "GAN, 5 to 1": (greedy_points, 1),
    "diffusion": (diffusion_points, levels),
}
print("model          islands  on an island  passes per sample")
for name, (points, passes) in results.items():
    reached, share = coverage(points)
    print(f"{name:14s} {reached:7d} {share:13.0%} {passes:18d}")
# endregion

# %%
# region checks
assert radius < 0.6, "squared error should put the points near the centre"
print("squared error puts its points near the centre: checked")
if not SMOKE:
    assert coverage(balanced_points)[0] >= 7, "the balanced GAN should cover 7 islands"
    assert coverage(greedy_points)[0] <= 3, "the unbalanced GAN should collapse"
    assert coverage(diffusion_points)[0] >= 7, "diffusion should cover 7 islands"
    assert coverage(diffusion_points)[1] > 0.7, "diffusion points should be close"
    print("coverage of both GANs and of diffusion: checked")
# endregion
