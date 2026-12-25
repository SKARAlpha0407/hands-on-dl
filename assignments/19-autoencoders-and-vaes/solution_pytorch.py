"""A VAE with honest checks, in PyTorch."""

import torch
from torch import nn


def kl_loss(mean, logvar):
    """KL divergence of each cloud from the standard normal.

    mean and logvar have shape (n, d). Returns shape (n,): for each row, the sum over
    the d code numbers of 0.5 * (mean² + exp(logvar) - 1 - logvar).
    """
    return 0.5 * (mean**2 + torch.exp(logvar) - 1 - logvar).sum(dim=1)


def reparameterise(mean, logvar, noise):
    """A draw from the cloud: mean + spread * noise, where logvar is ln(spread²)."""
    return mean + torch.exp(0.5 * logvar) * noise


class VAE(nn.Module):
    """Images of 64 pixels from 0 to 1, squeezed into `code_size` numbers.

    encode(x) takes (n, 64) and returns (mean, logvar), each of shape (n, code_size).
    decode(code) takes (n, code_size) and returns images (n, 64) between 0 and 1.
    loss(x, noise, pull) returns one number: the mean over the rows of
    (squared error added up over the 64 pixels) + pull * kl_loss. The image is
    rebuilt from reparameterise(mean, logvar, noise).
    """

    def __init__(self, code_size=2, hidden=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(64, hidden), nn.ReLU(), nn.Linear(hidden, 2 * code_size)
        )
        self.decoder = nn.Sequential(
            nn.Linear(code_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 64),
            nn.Sigmoid(),
        )

    def encode(self, x):
        mean, logvar = self.encoder(x).chunk(2, dim=1)
        return mean, logvar

    def decode(self, code):
        return self.decoder(code)

    def loss(self, x, noise, pull=0.1):
        mean, logvar = self.encode(x)
        rebuilt = self.decode(reparameterise(mean, logvar, noise))
        squared_error = ((rebuilt - x) ** 2).sum(dim=1)
        return (squared_error + pull * kl_loss(mean, logvar)).mean()


def anomaly_scores(model, x):
    """One rebuilding error for each row, shape (n,): squared error added up over the
    pixels, rebuilt from the mean without noise. No gradients are recorded.
    """
    with torch.no_grad():
        mean, _ = model.encode(x)
        return ((model.decode(mean) - x) ** 2).sum(dim=1)
