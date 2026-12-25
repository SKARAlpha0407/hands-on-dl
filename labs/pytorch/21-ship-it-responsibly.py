# %% [markdown]
# # From notebook to release
# You train a risk model on two simulated clinics, pack it with its scaler, export it,
# shrink it, put it through a release gate, serve it and watch it. All data is made up.

# %%
import os

SMOKE = os.environ.get("HODL_SMOKE") == "1"
EPOCHS = 1 if SMOKE else 10

# %%
# region train
import json
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime
import torch
from torch import nn

NAMES = ["age", "bmi", "systolic", "glucose", "cholesterol", "pulse", "creatinine"]
NAMES += ["oxygen"]
MEAN = np.array([55, 27, 130, 105, 200, 75, 1.0, 96.5])
SPREAD = np.array([14, 4, 17, 22, 35, 11, 0.22, 1.5])
EFFECT = np.array([0.8, 0.3, 1.3, 1.5, 0.4, 0.3, 0.6, -0.5])
# The widest values a person could have, chosen by hand and not from the data
LOW = [18, 12, 70, 30, 80, 30, 0.2, 70]
HIGH = [110, 60, 250, 600, 450, 220, 12, 100.5]
rng = np.random.default_rng(21)


def clinic(n, faulty=False):
    """Simulated patients in raw units, and who fell ill within a year."""
    z = rng.normal(0, 1, (n, 8))
    risk = z @ EFFECT + 0.6 * z[:, 0] * z[:, 2]
    y = (3 * risk + rng.logistic(0, 1, n) > 0).astype("float32")
    if faulty:  # two sensors at the small clinic report values unrelated to the patient
        z[:, 2:4] = rng.normal(0, 1, (n, 2))
    X = np.clip(MEAN + SPREAD * z, LOW, HIGH)
    return X.astype("float32"), y


def two_clinics(large, small):
    (Xa, ya), (Xb, yb) = clinic(large), clinic(small, faulty=True)
    site = np.repeat(["large", "small"], [large, small])
    return np.concatenate([Xa, Xb]), np.concatenate([ya, yb]), site


X_train, y_train, _ = two_clinics(3600, 400)
X_test, y_test, site_test = two_clinics(1800, 200)
mean, spread = X_train.mean(0), X_train.std(0)
orders = [rng.permutation(len(y_train)) for _ in range(10)]
start = []  # first weights, made in NumPy so that both frameworks begin in one place
for d_in, d_out in [(8, 32), (32, 32), (32, 1)]:
    W = rng.normal(0, np.sqrt(2 / d_in), (d_in, d_out)).astype("float32")
    start.append((W, np.zeros(d_out, "float32")))


def scale(X, mean, spread):
    return ((X - mean) / spread).astype("float32")


def accuracy(scores, y):
    return float(np.mean((scores > 0) == (y == 1)))


def new_model():
    return nn.Sequential(
        nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1)
    )


def predict(net, X):
    with torch.inference_mode():
        return net(torch.as_tensor(X)).numpy()[:, 0]


model = new_model()
with torch.no_grad():
    for layer, (W, b) in zip([model[0], model[2], model[4]], start):
        layer.weight.copy_(torch.from_numpy(W.T.copy()))  # stored as (out, in)
        layer.bias.copy_(torch.from_numpy(b))
optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.BCEWithLogitsLoss()
X_in = torch.from_numpy(scale(X_train, mean, spread))
y_in = torch.from_numpy(y_train)
for epoch in range(EPOCHS):
    for first in range(0, len(y_train), 64):
        rows = torch.from_numpy(orders[epoch][first : first + 64])
        optimiser.zero_grad()
        loss = loss_fn(model(X_in[rows])[:, 0], y_in[rows])
        loss.backward()
        optimiser.step()
model.eval()
scores = predict(model, scale(X_test, mean, spread))
count = sum(p.numel() for p in model.parameters())
print(f"{count:,} parameters, held-out accuracy {accuracy(scores, y_test):.3f}")

# endregion

# %%
# region bundle


def facts_about_the_data():
    """What has to travel with the weights."""
    return {
        "features": NAMES,
        "labels": ["stays well", "falls ill"],
        "mean": mean.tolist(),
        "spread": spread.tolist(),
        "low": LOW,
        "high": HIGH,
        "versions": {"torch": str(torch.__version__)},
    }


folder = Path(tempfile.mkdtemp())
facts = facts_about_the_data()
torch.save({"weights": model.state_dict(), "facts": facts}, folder / "bundle.pt")

# torch.load reads plain data only, unless you tell it otherwise
bundle = torch.load(folder / "bundle.pt", weights_only=True)
loaded = new_model().eval()
loaded.load_state_dict(bundle["weights"])
facts = bundle["facts"]
X_ready = scale(X_test, np.array(facts["mean"]), np.array(facts["spread"]))
reloaded_scores = predict(loaded, X_ready)
print("in the bundle:", ", ".join(["weights", *facts]))
print(f"largest change after reload: {np.abs(reloaded_scores - scores).max():.1e}")
# endregion

# %%
# region missing_scaler
right = accuracy(predict(model, scale(X_test, mean, spread)), y_test)
wrong = accuracy(predict(model, X_test), y_test)  # raw units, and no error
print(f"held-out accuracy with the scaler:    {right:.3f}")
print(f"held-out accuracy without the scaler: {wrong:.3f}")
# endregion

# %%
# region export
example = (torch.from_numpy(X_ready[:2]),)
batch = torch.export.Dim("batch")
program = torch.export.export(model, example, dynamic_shapes=({0: batch},))
torch.export.save(program, folder / "model.pt2")
torch.onnx.export(
    model,
    example,
    folder / "model.onnx",
    input_names=["x"],
    output_names=["score"],
    dynamic_shapes=({0: "batch"},),
    external_data=False,
    verbose=False,
)
for name in ["bundle.pt", "model.pt2", "model.onnx"]:
    print(f"{name:11s} {(folder / name).stat().st_size / 1000:5.1f} kB")
# endregion

# %%
# region parity
program_model = torch.export.load(folder / "model.pt2").module()
session = onnxruntime.InferenceSession(
    folder / "model.onnx", providers=["CPUExecutionProvider"]
)
with torch.inference_mode():
    from_program = program_model(torch.from_numpy(X_ready)).numpy()[:, 0]
from_onnx = session.run(["score"], {"x": X_ready})[0][:, 0]
gaps = {
    "torch.export": float(np.abs(from_program - scores).max()),
    "ONNX": float(np.abs(from_onnx - scores).max()),
}
for name, gap in gaps.items():
    print(f"{name:13s} largest gap on {len(y_test)} rows: {gap:.1e}")
# endregion


# %%
# region quantise
def to_8_bits(w):
    """Snap each number to one of 256 steps between the smallest and the largest."""
    low = w.min()
    step = (w.max() - low).clamp(min=1e-8) / 255
    q = torch.round((w - low) / step).to(torch.uint8)
    return q, low, step


small_weights, rounding_ok, stored = {}, True, 0
for name, w in model.state_dict().items():
    q, low, step = to_8_bits(w)
    small_weights[name] = low + step * q
    worst = (small_weights[name] - w).abs().max()
    rounding_ok &= bool(worst <= step / 2 + 1e-6)
    stored += q.numel() + 8  # one byte each, plus low and step
small_model = new_model().eval()
small_model.load_state_dict(small_weights)
small_scores = predict(small_model, X_ready)
print(f"weights: {4 * count:,} bytes in 32 bits, {stored:,} bytes in 8 bits")
print(f"accuracy: {accuracy(scores, y_test):.3f} in 32 bits, ", end="")
print(f"{accuracy(small_scores, y_test):.3f} in 8 bits")
# endregion


# %%
def draw_gate(report):
    fig, ax = plt.subplots(figsize=(4.3, 3.6))
    names, values = list(report), list(report.values())
    ax.bar(names, values, color=["#0b5f8f", "#0b5f8f", "#bd3216"])
    ax.axhline(0.8, color="black", linestyle="--")
    for i, v in enumerate(values):
        ax.text(i, v / 2, f"{v:.2f}", ha="center", color="white", fontsize=14)
    ax.text(2.4, 0.82, "floor 0.80", ha="right", fontsize=14)
    ax.set_title("The average passes,\nthe small clinic fails", fontsize=14)
    ax.set_ylabel("accuracy", fontsize=14)
    ax.set_ylim(0, 1.05)
    ax.tick_params(labelsize=14)
    fig.set_label("The small clinic is far below the floor that the average clears.")
    fig.tight_layout()
    plt.show()


# %%
# region release_gate
def group_report(scores):
    report = {"everyone": accuracy(scores, y_test)}
    for name in ["large", "small"]:
        rows = site_test == name
        report[name] = accuracy(scores[rows], y_test[rows])
    return report


def release_gate(new_scores, old_scores, floor=0.8, max_loss=0.01):
    """Returns the reasons to refuse. An empty list means ship."""
    new, old = group_report(new_scores), group_report(old_scores)
    reasons = []
    for name, value in new.items():
        if value < floor:
            reasons.append(f"{name}: {value:.3f} is below the floor of {floor}")
        if old[name] - value > max_loss:
            reasons.append(f"{name}: lost {old[name] - value:.3f} by shrinking")
    return reasons


report = group_report(small_scores)
for name, value in report.items():
    rows = len(y_test) if name == "everyone" else int((site_test == name).sum())
    print(f"{name:9s} {rows:5d} rows  accuracy {value:.3f}")
reasons = release_gate(small_scores, scores)
print("gate:", "REFUSED" if reasons else "passed")
for reason in reasons:
    print("  " + reason)
draw_gate(report)
# endregion


# %%
# region serve
def check_rows(rows, facts):
    """Turn a request into a table, or say clearly what is wrong with it."""
    X = np.asarray(rows, dtype="float32")
    if X.ndim != 2 or X.shape[1] != len(facts["features"]):
        raise ValueError(f"expected rows of 8 numbers, got shape {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError("a value is missing or not a finite number")
    outside = (X < facts["low"]) | (X > facts["high"])
    if outside.any():
        name = facts["features"][int(np.argwhere(outside)[0, 1])]
        raise ValueError(f"{name} is outside the range that is possible here")
    return X


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            X = check_rows(json.loads(body)["rows"], facts)
            scaled = scale(X, np.array(facts["mean"]), np.array(facts["spread"]))
            p = 1 / (1 + np.exp(-predict(loaded, scaled)))
            code, answer = 200, {"risk": p.round(3).tolist()}
        except (ValueError, KeyError, TypeError) as error:
            code, answer = 400, {"error": str(error)}
        self.send_response(code)
        self.end_headers()
        self.wfile.write(json.dumps(answer).encode())

    def log_message(self, *args):
        pass  # no line on the screen for every request


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)  # this computer only
threading.Thread(target=server.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{server.server_port}/"
local = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def ask(rows):
    data = json.dumps({"rows": rows}).encode()
    try:
        with local.open(urllib.request.Request(url, data), timeout=10) as reply:
            return reply.status, json.loads(reply.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


patient = X_test[0].tolist()
requests = {
    "a good row": [patient],
    "seven numbers": [patient[:7]],
    "a missing value": [patient[:3] + [float("nan")] + patient[4:]],
    "glucose in mmol/L": [patient[:3] + [patient[3] / 18] + patient[4:]],
}
replies = {name: ask(rows) for name, rows in requests.items()}
for name, (code, answer) in replies.items():
    print(f"{name:18s} {code} {answer}")

times = []
for _ in range(220):
    begin = time.perf_counter()
    ask([patient])
    times.append(1000 * (time.perf_counter() - begin))
server.shutdown()
server.server_close()
median, p95 = np.percentile(times[20:], [50, 95])  # the first 20 warm things up
print(f"200 requests: median {median:.1f} ms, 95th percentile {p95:.1f} ms")
# endregion


# %%
def draw_drift(scores_by_week):
    fig, ax = plt.subplots(figsize=(4.3, 3.8))
    y = np.arange(len(NAMES))
    for offset, (week, values), colour in zip(
        [-0.2, 0.2], scores_by_week.items(), ["#0b5f8f", "#bd3216"]
    ):
        ax.barh(y + offset, values, 0.4, color=colour, label=week)
    ax.axvline(5, color="black", linestyle="--")
    ax.set_yticks(y, NAMES)
    ax.invert_yaxis()
    ax.set_xlabel("drift score (alarm at 5)", fontsize=14)
    ax.set_title("A new cuff sets off\nthe alarm", fontsize=14)
    ax.tick_params(labelsize=14)
    ax.legend(fontsize=14, loc="lower right")
    fig.set_label("Only systolic pressure in the shifted week passes the alarm line.")
    fig.tight_layout()
    plt.show()


# %%
# region drift
def drift_scores(week):
    """How many standard errors each column's average has moved."""
    standard_error = spread / np.sqrt(len(week))
    return np.abs(week.mean(0) - mean) / standard_error


normal_week = two_clinics(180, 20)[0]
new_cuff = two_clinics(180, 20)[0]
new_cuff[:, 2] += 22  # a new blood pressure cuff reads 22 mmHg higher
weeks = {"normal week": drift_scores(normal_week), "new cuff": drift_scores(new_cuff)}
for name, values in weeks.items():
    worst = int(values.argmax())
    alarm = "ALARM" if values[worst] > 5 else "quiet"
    print(f"{name:11s} largest score {values[worst]:5.1f} ({NAMES[worst]:8s}) {alarm}")
draw_drift(weeks)
# endregion

# %%
# region model_card
card = {
    "Intended use": "Rank adults at these two clinics for a follow-up visit.",
    "Out of scope": "Diagnosis, children, other clinics, any decision with no person.",
    "Data": f"{len(y_train)} simulated rows, {len(y_test)} held out. Not real people.",
    "Performance": ", ".join(f"{k} {v:.3f}" for k, v in report.items()),
    "Limits": "Fails at the small clinic. Do not use it there.",
    "Monitoring": "Weekly drift score per column, alarm above 5. Check labels later.",
    "Rollback": "Keep the previous bundle and switch back to it on an alarm.",
    "Owner": "A named person at the clinic (to be filled in).",
}
for heading, text in card.items():
    print(f"{heading}: {text}")
# endregion

# %%
# region checks
assert len(card) == 8 and all(card.values())
assert np.allclose(reloaded_scores, scores, atol=1e-6), "reload changed the outputs"
assert all(gap < 1e-4 for gap in gaps.values()), "export changed the outputs"
assert rounding_ok, "a weight moved by more than half a step"
assert replies["a good row"][0] == 200
assert all(replies[name][0] == 400 for name in list(requests)[1:])
assert weeks["normal week"].max() < 5 < weeks["new cuff"].max()
if not SMOKE:  # one epoch is too little training for these
    assert right - wrong > 0.10, "forgetting the scaler should cost 10 points"
    assert abs(accuracy(small_scores, y_test) - right) <= 0.01
    assert reasons and report["everyone"] >= 0.8 > report["small"]
    assert all(reason.startswith("small") for reason in reasons)
print("all checks passed")
# endregion
