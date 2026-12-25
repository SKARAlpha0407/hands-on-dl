# %% [markdown]
# # Out of the ravine
# Momentum, Adam, AdamW and schedules, each built to repair a problem you have met.

# %%
# region ravine
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import load_diabetes, load_digits
from torch import nn

torch.set_default_dtype(torch.float64)
rng = np.random.default_rng(12)

# The clinic of lesson 4: scaled columns, plus a column of ones for the bias.
patients = load_diabetes(scaled=False)
X = (patients.data - patients.data.mean(0)) / patients.data.std(0)
A = torch.from_numpy(np.c_[X, np.ones(len(X))])
y_sick = torch.from_numpy(patients.target)
H = 2 * A.T @ A / len(A)
curvatures = torch.linalg.eigvalsh(H)
limit = 2 / curvatures[-1].item()
best_w = torch.linalg.lstsq(A, y_sick[:, None]).solution[:, 0]
best = ((A @ best_w - y_sick) ** 2).mean().item()


def clinic_loss(w):
    return ((A @ w - y_sick) ** 2).mean().item()


def clinic_grad(w):
    return 2 * A.T @ (A @ w - y_sick) / len(A)


w = torch.zeros(11)
for step in range(100):
    w = w - 0.8 * limit * clinic_grad(w)
ratio = (curvatures[-1] / curvatures[0]).item()
print(f"clinic: sharpest curvature / gentlest = {ratio:.0f}")
print(f"after 100 steps of lesson 4: loss {clinic_loss(w):.0f}, best {best:.0f}")

# A valley made to order: curvature 1 along it, 100 across it, turned by 30 degrees.
c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
turn = torch.tensor([[c, -s], [s, c]])
valley = turn @ torch.diag(torch.tensor([1.0, 100.0])) @ turn.T
start = turn @ torch.tensor([-10.0, 1.0])


def valley_loss(w):
    return (0.5 * w @ valley @ w).item()


def valley_grad(w):
    return valley @ w


print(f"valley: loss at the start {valley_loss(start):.0f}")
# endregion


# %%
# region momentum
def descend(grad, w, rate, beta, steps):
    """Plain descent is beta = 0. Returns every place visited."""
    velocity = torch.zeros_like(w)
    path = [w]
    for step in range(steps):
        velocity = beta * velocity + grad(w)  # keep part of the old speed
        w = w - rate * velocity
        path.append(w)
    return path


def steps_to(path, loss, goal):
    for step, w in enumerate(path):
        if loss(w) <= goal:
            return step
    return None


def tune(run, rates, loss, goal):
    """Try every rate and keep the one that reaches the goal first."""
    found = [(steps_to(run(rate), loss, goal), rate) for rate in rates]
    return min((n, rate) for n, rate in found if n is not None)


RATES = [0.005, 0.01, 0.015, 0.019, 0.02, 0.03, 0.05]
goal = valley_loss(start) / 1000
print("valley, down to a thousandth of the starting loss")
paths = {}
for name, beta in (("plain descent", 0.0), ("momentum 0.9", 0.9)):
    steps, rate = tune(
        lambda r, b=beta: descend(valley_grad, start, r, b, 700),
        RATES,
        valley_loss,
        goal,
    )
    paths[name] = descend(valley_grad, start, rate, beta, steps)
    print(f"  {name:14s} best rate {rate:<6} steps {steps}")

# The same two on the clinic, until the loss is within 1 of the best possible.
print("clinic, down to within 1 of the best loss")
clinic_steps = {}
for name, beta in (("plain descent", 0.0), ("momentum 0.9", 0.9)):
    steps, share = tune(
        lambda f, b=beta: descend(clinic_grad, torch.zeros(11), f * limit, b, 1000),
        [0.2, 0.5, 0.8, 0.95],
        clinic_loss,
        best + 1,
    )
    clinic_steps[name] = steps
    print(f"  {name:14s} best rate {share} x limit, steps {steps}")
# endregion


# %%
# region adam_by_hand
class Adam:
    """A moving average of the slopes, divided by their typical recent size."""

    def __init__(self, rate, beta1=0.9, beta2=0.999, eps=1e-8, decay=0.0, fix=True):
        self.rate, self.beta1, self.beta2 = rate, beta1, beta2
        self.eps, self.decay, self.fix = eps, decay, fix
        self.t, self.m, self.v = 0, 0.0, 0.0

    def step(self, w, grad):
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1 - self.beta2) * grad**2
        m, v = self.m, self.v
        if self.fix:  # both averages started at 0, so early on they are too small
            m = m / (1 - self.beta1**self.t)
            v = v / (1 - self.beta2**self.t)
        w = w * (1 - self.rate * self.decay)  # AdamW: decay stays out of the slopes
        return w - self.rate * m / (v**0.5 + self.eps)


slopes = torch.tensor([30.0, -0.02])
for fix in (True, False):
    moved = Adam(0.1, fix=fix).step(torch.zeros(2), slopes)
    label = "with bias correction" if fix else "without it"
    print(f"first step, {label:21s} {moved[0]:7.3f} {moved[1]:7.3f}")


def adam_path(rate, steps):
    opt, path = Adam(rate), [start]
    for step in range(steps):
        path.append(opt.step(path[-1], valley_grad(path[-1])))
    return path


steps, rate = tune(lambda r: adam_path(r, 700), [0.1, 0.3, 1, 2, 3], valley_loss, goal)
paths["Adam"] = adam_path(rate, steps)
print(f"valley, Adam: best rate {rate}, steps {steps}")

# %%
# Drawing helper. The lesson page leaves it out: it teaches no new idea.
BLUE, RED, GREEN = "#0b5f8f", "#bd3216", "#23702f"
plt.rcParams.update({"figure.figsize": (4.3, 3.6), "font.size": 14})


def draw_paths(paths):
    fig, ax = plt.subplots()
    xs, ys = np.meshgrid(np.linspace(-11, 3, 300), np.linspace(-7, 3, 300))
    q = valley.numpy()
    height = 0.5 * (q[0, 0] * xs**2 + 2 * q[0, 1] * xs * ys + q[1, 1] * ys**2)
    ax.contour(xs, ys, height, levels=[0.1, 2, 10, 40, 100, 250], colors="#9aa79f")
    styles = zip(paths.items(), (RED, BLUE, GREEN), ("-", "-", "--"))
    for (name, path), colour, line in styles:
        points = torch.stack(path).numpy()
        ax.plot(*points.T, line, color=colour, label=name, linewidth=1.8)
    ax.plot(*start.numpy(), "ko")
    ax.legend(loc="upper left", fontsize=14, frameon=False)
    ax.set_title("Momentum runs along\nthe floor of the valley")
    ax.set(xlabel="first weight", ylabel="second weight")
    fig.set_label(
        "Plain descent creeps along the valley. Momentum swings across it "
        "and gets there in far fewer steps. Adam takes a curved path."
    )
    plt.tight_layout()
    plt.show()


draw_paths(paths)
# endregion


# %%
# region match_library
grads = torch.from_numpy(rng.normal(size=(50, 5)))  # slopes of about size 1
first = torch.from_numpy(rng.normal(size=5))


def library_walk(make):
    p = first.clone().requires_grad_()
    opt = make([p])
    for grad in grads:
        p.grad = grad.clone()
        opt.step()
    return p.detach()


ours, w = Adam(0.01, decay=0.1), first.clone()
for grad in grads:
    w = ours.step(w, grad)
theirs = library_walk(
    lambda p: torch.optim.AdamW(
        p, lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1
    )
)
gap_adam = (w - theirs).abs().max().item()
w_mom = descend(lambda _: 0, first, 0.01, 0.9, 0)[0]
velocity = torch.zeros(5)
for grad in grads:
    velocity = 0.9 * velocity + grad
    w_mom = w_mom - 0.01 * velocity
theirs = library_walk(lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9))
gap_mom = (w_mom - theirs).abs().max().item()
print(f"largest gap after 50 steps: AdamW {gap_adam:.0e}, momentum {gap_mom:.0e}")
# endregion


# %%
# region decay_placement
def one_step(make):
    """Two weights with no slope at all, so only the decay can move them."""
    p = torch.tensor([1.0, 10.0], requires_grad=True)
    opt = make([p])
    p.grad = torch.zeros(2)
    opt.step()
    return p.detach()


print("weights 1 and 10, rate 0.1, decay 0.1, slopes 0")
after = {}
for name, kind in (("Adam", torch.optim.Adam), ("AdamW", torch.optim.AdamW)):
    after[name] = one_step(lambda p, kind=kind: kind(p, lr=0.1, weight_decay=0.1))
    print(f"  {name:6s} {after[name][0]:.2f} {after[name][1]:.2f}")
# endregion


# %%
# region range_test
digits = load_digits()
order = rng.permutation(1797)
pictures = torch.from_numpy(digits.data[order] / 16)
labels = torch.from_numpy(digits.target[order])
X_train, y_train = pictures[:1257], labels[:1257]
X_valid, y_valid = pictures[1257:1527], labels[1257:1527]
X_test, y_test = pictures[1527:], labels[1527:]
first_tables = [rng.normal(0, 0.2, (64, 32)), rng.normal(0, 0.2, (32, 10))]
orders = [rng.permutation(1257) for epoch in range(10)]  # the same for every run
loss_fn = nn.CrossEntropyLoss()


def fresh_model():
    model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
    with torch.no_grad():
        for layer, W in zip((model[0], model[2]), first_tables):
            layer.weight.copy_(torch.from_numpy(W.T))
            layer.bias.zero_()
    return model


def train_step(model, opt, rows):
    opt.zero_grad()
    loss = loss_fn(model(X_train[rows]), y_train[rows])
    loss.backward()
    opt.step()
    return loss.item()


# One run of 100 batches, and the rate grows by the same factor at every step.
rates = np.geomspace(1e-4, 10, 100)
model = fresh_model()
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
batches = [rows for o in orders for rows in np.split(o, range(32, 1257, 32))]
curve = []
for rate, rows in zip(rates, batches):
    opt.param_groups[0]["lr"] = rate
    curve.append(train_step(model, opt, rows))
# One batch is a noisy reading, so take a moving average, corrected as in Adam.
average, smooth = 0.0, []
for t, value in enumerate(curve, start=1):
    average = 0.8 * average + 0.2 * value
    smooth.append(average / (1 - 0.8**t))
lowest = int(np.nanargmin(smooth))
suggested = rates[lowest] / 10
print(f"lowest average {smooth[lowest]:.2f} at a rate of {rates[lowest]:.2f}")
print(f"average at the last rate, 10: {smooth[-1]:.2f}")
print(f"suggested rate, a tenth of that: {suggested:.3f}")

# %%
# Drawing helpers. The lesson page leaves them out.


def draw_range():
    fig, ax = plt.subplots()
    ax.semilogx(rates, smooth, color=BLUE)
    ax.axvline(suggested, color=GREEN, linestyle="--")
    ax.text(suggested * 0.8, 0.3, "choose", color=GREEN, ha="right")
    ax.set(xlabel="learning rate", ylabel="average loss")
    ax.set_title("The loss falls, then\nclimbs as the rate grows")
    fig.set_label(
        "The loss stays high at tiny rates, falls to its lowest and climbs "
        "again at large ones. A dashed line marks a tenth of the best rate."
    )
    plt.tight_layout()
    plt.show()


draw_range()
# endregion


# %%
# region schedule
def warmup_cosine(step, total, warmup, peak):
    """The rate for this step, counted from 0."""
    if step < warmup:
        return peak * (step + 1) / (warmup + 1)
    done = (step - warmup) / (total - warmup)
    return peak * 0.5 * (1 + np.cos(np.pi * done))


# A round bowl, loss 0.5 * |w|^2, whose slopes are noisy, as with mini-batches.
noise = torch.from_numpy(rng.normal(0, 3, (300, 200, 2)))  # 300 steps, 200 walks


def noisy_walk(rate_at):
    w = torch.full((200, 2), 10.0)
    for step in range(300):
        w = w - rate_at(step) * (w + noise[step])
    return (0.5 * (w**2).sum(1)).mean().item()


plans = {
    "fixed, large 0.2": lambda step: 0.2,
    "fixed, small 0.01": lambda step: 0.01,
    "warm-up and cosine": lambda step: warmup_cosine(step, 300, 30, 0.2),
}
settled = {name: noisy_walk(plan) for name, plan in plans.items()}
print("noisy bowl: loss after 300 steps, averaged over 200 walks")
for name, value in settled.items():
    print(f"  {name:19s} {value:6.3f}")

# The library has the same schedule, in two pieces.
p = torch.zeros(1, requires_grad=True)
opt = torch.optim.SGD([p], lr=0.2)
library = torch.optim.lr_scheduler.SequentialLR(
    opt,
    [
        torch.optim.lr_scheduler.LinearLR(opt, start_factor=1 / 31, total_iters=30),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=270),
    ],
    [30],
)
gap_schedule = 0.0
for step in range(300):
    gap = abs(library.get_last_lr()[0] - warmup_cosine(step, 300, 30, 0.2))
    gap_schedule = max(gap_schedule, gap)
    opt.step()  # first the optimiser, then the schedule
    library.step()
print(f"largest gap to the library's schedule: {gap_schedule:.0e}")

# %%
# Drawing helper. The lesson page leaves it out.


def draw_schedules():
    fig, ax = plt.subplots()
    for (name, plan), colour in zip(plans.items(), (RED, BLUE, GREEN)):
        ax.plot([plan(step) for step in range(300)], color=colour, label=name)
    ax.set(xlabel="step", ylabel="learning rate", ylim=(0, 0.4))
    ax.set_title("Three plans for the\nnoisy bowl")
    ax.legend(loc="upper right", fontsize=14, frameon=False)
    fig.set_label(
        "Two flat lines at 0.2 and 0.01, and a curve that rises to 0.2 in "
        "30 steps and then falls smoothly to 0."
    )
    plt.tight_layout()
    plt.show()


draw_schedules()
# endregion


# %%
# region digits
def valid_loss(model):
    with torch.no_grad():
        return loss_fn(model(X_valid), y_valid).item()


def train(make, rate, size=32, epochs=5, scheduled=False):
    model = fresh_model()
    opt = make(model.parameters(), rate)
    cuts = range(size, 1257, size)
    batches = [rows for o in orders[:epochs] for rows in np.split(o, cuts)]
    for step, rows in enumerate(batches):
        if scheduled:
            total = len(batches)
            now = warmup_cosine(step, total, total // 10, rate)
            opt.param_groups[0]["lr"] = now
        train_step(model, opt, rows)
    return model


makers = {
    "SGD": lambda p, r: torch.optim.SGD(p, lr=r),
    "momentum": lambda p, r: torch.optim.SGD(p, lr=r, momentum=0.9),
    "AdamW": lambda p, r: torch.optim.AdamW(p, lr=r, weight_decay=0.01, eps=1e-8),
}
grids = {
    "SGD": [0.03, 0.1, 0.3, 1.0, 3.0],
    "momentum": [0.01, 0.03, 0.1, 0.3],
    "AdamW": [0.001, 0.003, 0.01, 0.03, 0.1],
}
print("digits, 5 epochs, each tuned on the validation set")
tuned = {}
for name, make in makers.items():
    scores = {rate: valid_loss(train(make, rate)) for rate in grids[name]}
    rate = min(scores, key=scores.get)
    tuned[name] = (scores[rate], rate)
    print(f"  {name:8s} best rate {rate:<5} validation loss {scores[rate]:.3f}")

sizes = {}
for size in (16, 128):
    scores = {
        r: valid_loss(train(makers["SGD"], r, size)) for r in [0.03, 0.1, 0.3, 1.0, 3.0]
    }
    sizes[size] = min(scores, key=scores.get)
    print(f"  SGD, batches of {size:3d}: best rate {sizes[size]}")

winner = min(tuned, key=lambda name: tuned[name][0])
rate = tuned[winner][1]
final = {}
for name, scheduled in (("fixed rate", False), ("warm-up, cosine", True)):
    model = train(makers[winner], rate, epochs=10, scheduled=scheduled)
    with torch.no_grad():
        right = (model(X_test).argmax(1) == y_test).double().mean().item()
    final[name] = (valid_loss(model), right)
    print(
        f"  {winner} {rate}, 10 epochs, {name:15s} "
        f"validation loss {final[name][0]:.3f}, test accuracy {right:.2f}"
    )
# endregion

# %%
# region checks
n_plain, n_mom = (len(paths[k]) - 1 for k in ("plain descent", "momentum 0.9"))
assert n_mom < n_plain / 4, "tuned momentum should need far fewer steps in the valley"
assert clinic_steps["momentum 0.9"] < clinic_steps["plain descent"] / 2, "clinic"
assert gap_adam < 1e-5 and gap_mom < 1e-5, "our updates should match the library"
assert abs(after["AdamW"][0] - 0.99) < 1e-6, "AdamW should shrink 1 by 1%"
assert abs(after["AdamW"][1] - 9.9) < 1e-6, "AdamW should shrink 10 by 1%"
assert smooth[-1] > smooth[lowest] * 3, "the loss should climb at large rates"
assert gap_schedule < 1e-6, "our schedule should match the library"
assert settled["warm-up and cosine"] < settled["fixed, small 0.01"] / 2, "bowl"
assert settled["warm-up and cosine"] < settled["fixed, large 0.2"] / 5, "bowl"
assert final["warm-up, cosine"][1] > 0.9, "the schedule should read the digits"
print("All checks passed.")
# endregion
