"""A gradient checker, in PyTorch: our answer."""

import torch

EPS = 1e-5  # the nudge that `check_grad` uses
FLOOR = 1e-6  # slopes smaller than this count as this large in a relative error


def numerical_grad(f, x, eps):
    flat = x.flatten()
    slopes = torch.zeros_like(flat)
    for i in range(len(flat)):
        up, down = flat.clone(), flat.clone()
        up[i] += eps
        down[i] -= eps
        change = f(up.reshape(x.shape)) - f(down.reshape(x.shape))
        slopes[i] = change / (2 * eps)
    return slopes.reshape(x.shape)


def framework_grad(f, x):
    x = x.detach().clone().requires_grad_()  # a copy, so the caller's x stays as it is
    (grad,) = torch.autograd.grad(f(x), x)
    return grad


def check_grad(f, grad_f, x):
    claimed, measured = grad_f(x), numerical_grad(f, x, EPS)
    if claimed.shape != measured.shape:
        raise ValueError(
            f"grad_f gives shape {tuple(claimed.shape)}, but x has {tuple(x.shape)}"
        )
    size = torch.maximum(claimed.abs(), measured.abs()).clamp(min=FLOOR)
    return ((claimed - measured).abs() / size).max().item()
