"""A small diffusion model, in PyTorch.

Six islands lie in two rows of three. Write the five functions, and the given `train`
builds a denoiser with them. Noise levels run from 0 (almost clean) to STEPS - 1.
"""

import numpy as np
import torch
from torch import nn

STEPS = 100
CENTRES = np.array([[x, y] for y in (-1.0, 1.0) for x in (-2.0, 0.0, 2.0)])


def make_data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    points = CENTRES[rng.integers(0, len(CENTRES), n)] + rng.normal(0, 0.05, (n, 2))
    return points.astype("float32")


def make_schedule(steps=STEPS):
    """Return (beta, keep), two float32 NumPy arrays of length `steps`.

    beta goes in equal steps from 0.0001 to 0.1, both included. keep[t] is the product
    of (1 - beta) over the levels 0 to t, so keep[0] = 0.9999.
    """
    beta = np.linspace(0.0001, 0.1, steps).astype("float32")
    return beta, np.cumprod(1 - beta)


def add_noise(x, t, noise):
    """Jump from clean points to noise level t, with the schedule of make_schedule().

    x and noise are tensors (n, 2), t is an integer tensor (n,) with a level for each
    row. Returns sqrt(keep[t]) * x + sqrt(1 - keep[t]) * noise as a tensor (n, 2).
    """
    keep = torch.from_numpy(make_schedule()[1])[t].reshape(-1, 1)
    return torch.sqrt(keep) * x + torch.sqrt(1 - keep) * noise


def denoising_loss(model, x, t, noise):
    """Mean squared error, over all entries, between the noise and the model's guess.

    model(noisy, t) takes the noisy points (n, 2) and the levels (n,). Returns a
    scalar tensor that can be differentiated.
    """
    return torch.mean((model(add_noise(x, t, noise), t) - noise) ** 2)


def sample(model, n, seed):
    """Make n points by going from level STEPS - 1 down to 0. Returns NumPy (n, 2).

    Start from normal noise. At each level t, with guess = model(x, t):
        x = (x - beta[t] / sqrt(1 - keep[t]) * guess) / sqrt(1 - beta[t])
    and, for every level except 0, add sqrt(beta[t]) * fresh normal noise.
    All randomness comes from `seed`: the same seed gives the same points.
    """
    beta, keep = make_schedule()
    dice = torch.Generator().manual_seed(seed)
    x = torch.randn((n, 2), generator=dice)
    with torch.no_grad():
        for level in reversed(range(STEPS)):
            guess = model(x, torch.full((n,), level))
            x = x - float(beta[level] / np.sqrt(1 - keep[level])) * guess
            x = x / float(np.sqrt(1 - beta[level]))
            if level > 0:
                fresh = torch.randn((n, 2), generator=dice)
                x = x + float(np.sqrt(beta[level])) * fresh
    return x.numpy()


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(9, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
        )

    def forward(self, x, t):
        share = t.reshape(-1, 1).float() / STEPS
        waves = [torch.sin(share * k * np.pi) for k in (1, 2, 4)]
        waves += [torch.cos(share * k * np.pi) for k in (1, 2, 4)]
        return self.net(torch.cat([x, share] + waves, dim=1))


def train(seed, steps=1500):
    """Train a denoiser with your denoising_loss. Given: you do not edit this."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = make_data()
    model = Denoiser()
    optimiser = torch.optim.Adam(model.parameters(), lr=0.003)
    for step in range(steps):
        x = torch.from_numpy(data[rng.integers(0, len(data), 256)])
        t = torch.from_numpy(rng.integers(0, STEPS, 256))
        noise = torch.from_numpy(rng.standard_normal((256, 2)).astype("float32"))
        loss = denoising_loss(model, x, t, noise)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return model


def mode_coverage(points, centres):
    """How many centres are reached. NumPy in, int out.

    A point is on an island if it is closer than 0.25 to a centre. A centre is reached
    if at least 1% of all the points are on its island.
    """
    away = np.linalg.norm(points[:, None] - centres[None], axis=2)
    return int(((away < 0.25).sum(axis=0) >= 0.01 * len(points)).sum())
