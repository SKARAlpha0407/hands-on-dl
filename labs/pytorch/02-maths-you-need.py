# %% [markdown]
# # Nudge it and see
# You look for hidden settings blindfolded, then measure slopes with small nudges in
# PyTorch, compare them with the exact rules, and let the framework find them.

# %%
# region blind_search
import matplotlib.pyplot as plt
import numpy as np
import torch

rng = np.random.default_rng(2)
right = torch.tensor([4, 3, 8, 1, 6, 9, 2, 7, 1.5, 8.5], dtype=torch.float64)


def loss(knobs):
    """0 when every knob is right, and larger the further off they are."""
    return ((knobs - right[: knobs.shape[-1]]) ** 2).sum(dim=-1)


print("knobs  every knob within 0.5  furthest knob in the best guess")
for count in (1, 2, 10):
    guesses = torch.tensor(rng.uniform(0, 10, size=(1000, count)))
    off = (guesses - right[:count]).abs()
    close = (off < 0.5).all(dim=1).sum()
    furthest = off[loss(guesses).argmin()].max()
    print(f"{count:5d}  {close:3d} of 1000 {furthest:28.2f} off")
# endregion

# %%
# Drawing helpers. The lesson page leaves them out: they teach no new idea.
RED, BLUE, BROWN = "#bd3216", "#0b5f8f", "#c9a27e"
plt.rcParams.update({"figure.figsize": (6.4, 4), "font.size": 12})


def draw_errors(sizes, errors):
    """The average error of the measured slope for every size of the nudge."""
    fig, ax = plt.subplots()
    ax.loglog(sizes, errors["float32"], "o-", color=RED, linewidth=2)
    ax.loglog(sizes, errors["float64"], "s-", color=BLUE, linewidth=2)
    ax.annotate("float32", (2e-4, 0.02), color=RED, weight="bold")
    ax.annotate("float64", (2e-6, 3e-8), color=BLUE, weight="bold")
    ax.invert_xaxis()
    ax.set(xlabel="size of the nudge (smaller to the right)")
    ax.set(ylabel="error, as a share of the true slope")
    ax.set_title("Smaller helps at first, then it hurts")
    fig.set_label(
        "Both curves are V-shaped. The error is smallest at a nudge of 0.01 for "
        "float32, and at 0.00001 for float64."
    )
    plt.show()


def draw_map(f, point, slopes):
    """Contour lines of a function of two inputs, with its gradient as an arrow."""
    a, b = (np.asarray(value) for value in point)
    grid_a, grid_b = np.meshgrid(np.linspace(-4, 4, 90), np.linspace(-3, 3, 90))
    fig, ax = plt.subplots()
    ax.contour(grid_a, grid_b, f((grid_a, grid_b)), [1, 2, 4, 8, 14, 22], colors=BROWN)
    tip = np.array([a, b]) + np.asarray(slopes) / 5  # a fifth of its true length
    arrow = {"color": RED, "width": 2, "headwidth": 10, "shrink": 0}
    ax.annotate("", tip, (a, b), arrowprops=arrow)
    ax.plot(a, b, "o", color=BLUE)
    plate = {"facecolor": "white", "edgecolor": "none", "pad": 1}
    ax.text(a - 0.2, b - 0.1, "you are here", ha="right", bbox=plate)
    ax.text(tip[0] - 0.2, tip[1], "gradient", ha="right", color=RED, bbox=plate)
    ax.set(xlabel="a", ylabel="b", aspect="equal")
    ax.set_title("The arrow crosses the contour line squarely")
    fig.set_label(
        "Oval contour lines around a lowest point in the middle. From the point "
        "(2, 1) an arrow points up and right, square to the line that it starts on."
    )
    plt.show()


# %%
# region nudge
def volume(side):
    return side * side * side


def slope_by_nudge(f, x, eps):
    return (f(x + eps) - f(x - eps)) / (2 * eps)


side = torch.tensor(2.0, dtype=torch.float64)
print("nudge    up only   up and down")
for eps in (1, 0.1, 0.01, 0.001):
    up_only = (volume(side + eps) - volume(side)) / eps
    print(f"{eps:<5} {up_only:10.6f} {slope_by_nudge(volume, side, eps):12.6f}")
# endregion


# %%
# region nudge_size
def average_error(eps, dtype):
    sides = torch.linspace(1, 3, 200, dtype=dtype)  # one point could be lucky
    true = 3 * sides**2
    miss = (slope_by_nudge(volume, sides, eps) - true).abs()
    return (miss / true).mean().item()


sizes = [10.0**-k for k in range(1, 11)]
types = {"float32": torch.float32, "float64": torch.float64}
print("nudge     float32    float64")
for eps in sizes:
    sides = [torch.tensor(2.0, dtype=dtype) for dtype in types.values()]
    low, high = (slope_by_nudge(volume, side, eps) for side in sides)
    print(f"{eps:.0e} {low:10.4f} {high:10.4f}")

errors = {}
for name, dtype in types.items():
    errors[name] = [average_error(eps, dtype) for eps in sizes]
    size = sizes[int(np.argmin(errors[name]))]
    print(f"{name}: best nudge {size:.0e}, average error {min(errors[name]):.0e}")

draw_errors(sizes, errors)  # defined in the full file
# endregion

# %%
# region exact_rules
rules = {
    "x^3": (lambda x: x**3, lambda x: 3 * x**2),
    "x^3 + 5x": (lambda x: x**3 + 5 * x, lambda x: 3 * x**2 + 5),
    "x^2 * exp(x)": (
        lambda x: x**2 * torch.exp(x),
        lambda x: 2 * x * torch.exp(x) + x**2 * torch.exp(x),
    ),
    "exp(x)": (torch.exp, torch.exp),
    "ln(x)": (torch.log, lambda x: 1 / x),
}
x = torch.tensor(2.0, dtype=torch.float64)
print("at x = 2        by rule   by nudge")
for name, (f, rule) in rules.items():
    print(f"{name:12s} {rule(x):10.5f} {slope_by_nudge(f, x, 1e-5):10.5f}")

chances = torch.full((200,), 0.5)
print(f"200 chances of 0.5, multiplied: {chances.prod():g}")
print(f"their logarithms, added up: {chances.log().sum():.1f}")
# endregion


# %%
# region framework_slope
def gradient_by_nudge(f, point, eps=1e-5):
    slopes = []
    for i in range(len(point)):
        nudge = torch.zeros_like(point)
        nudge[i] = eps  # only input i moves, the others stay where they are
        slopes.append((f(point + nudge) - f(point - nudge)) / (2 * eps))
    return torch.stack(slopes)


# One input: PyTorch notes what you do with x, then works out the slope.
x = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
volume(x).backward()
print(f"slope of the volume at 2: {x.grad.item():.6f}")

# Ten inputs: one call, ten slopes. Every knob of the game stands at 5.
knobs = torch.full((10,), 5.0, dtype=torch.float64, requires_grad=True)
loss(knobs).backward()
measured = gradient_by_nudge(loss, knobs.detach())
print("knob  framework  by nudge  so turn it")
for i, (exact, nudged) in enumerate(zip(knobs.grad, measured), start=1):
    advice = "down" if exact > 0 else "up"
    print(f"{i:4d} {exact:10.4f} {nudged:9.4f}  {advice}")
# endregion


# %%
# region contours
def bowl(point):
    a, b = point
    return a**2 + a * b + 2 * b**2


here = torch.tensor([2.0, 1.0], dtype=torch.float64)
slopes = gradient_by_nudge(bowl, here)
print(f"height {bowl(here):.0f}, gradient ({slopes[0]:.4f}, {slopes[1]:.4f})")

# Take a step of the same length in every direction, and see which one climbs most.
angles = torch.deg2rad(torch.arange(360, dtype=torch.float64))
steps = 0.01 * torch.stack([torch.cos(angles), torch.sin(angles)], dim=1)
climbs = torch.stack([bowl(here + step) - bowl(here) for step in steps])
arrow = torch.rad2deg(torch.atan2(slopes[1], slopes[0]))
print(f"the gradient points at {arrow:.0f} degrees")
best, worst = climbs.argmax(), climbs.argmin()
print(f"the steepest climb is at {best} degrees: {climbs[best]:+.4f}")
print(f"the steepest fall is at {worst} degrees: {climbs[worst]:+.4f}")
print(f"at a right angle to the arrow, at 140 degrees: {climbs[140]:+.4f}")

draw_map(bowl, here, slopes)  # defined in the full file
# endregion


# %%
# region chain
def side_after(hours):
    return 0.5 * hours  # made up: the ice grows half a centimetre an hour


def grams(cubic_cm):
    return 0.9 * cubic_cm  # one cubic centimetre of ice weighs about 0.9 g


hours = torch.tensor(4.0, dtype=torch.float64)
side = side_after(hours)
links = [
    slope_by_nudge(side_after, hours, 1e-5),
    slope_by_nudge(volume, side, 1e-5),  # measured at 2 cm, not at 4 hours
    slope_by_nudge(grams, volume(side), 1e-5),
]
product = links[0] * links[1] * links[2]
whole = slope_by_nudge(lambda h: grams(volume(side_after(h))), hours, 1e-5)
print("slopes of the links:", " ".join(f"{link:.4f}" for link in links))
print(f"multiplied: {product:.4f}, whole chain nudged: {whole:.4f}")

hours.requires_grad_()
grams(volume(side_after(hours))).backward()
print(f"PyTorch: {hours.grad.item():.4f} grams per hour")
# endregion


# %%
# region checks
def agree(one, other, tolerance=1e-6):
    return abs(float(one) - float(other)) <= tolerance * abs(float(other))


assert off.shape == (1000, 10) and close == 0, "luck should not find ten knobs"
assert furthest > 1, "even the best guess should have a knob far off"
assert ((knobs.grad > 0) == (right < 5)).all(), "a slope should tell which way to turn"

for f, rule in rules.values():
    x = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    (slope,) = torch.autograd.grad(f(x), x)
    x = x.detach()
    nudged = slope_by_nudge(f, x, 1e-5)
    assert agree(slope, rule(x)) and agree(nudged, rule(x)), "three ways, one slope"

assert errors["float32"][7] > 1000 * min(errors["float32"]), "1e-8 is lost in float32"
assert errors["float32"][0] > 10 * min(errors["float32"]), "0.1 is too large"
assert min(errors["float64"]) < min(errors["float32"]) / 1000, "more digits help"
assert chances.prod() == 0 and chances.log().sum() < -138, "logarithms keep the size"

assert agree(slopes[0], 5) and agree(slopes[1], 6), "slopes 2a + b and a + 4b"
assert abs(best - arrow) < 2, "the gradient should be the steepest way up"
assert abs(climbs[140]) < climbs[best] / 50, "along the contour the height should stay"
assert agree(product, whole) and agree(hours.grad, whole), "slopes multiply in a chain"
print("All checks passed.")
# endregion
