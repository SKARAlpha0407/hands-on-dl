# %% [markdown]
# # The score that fell apart
# You get a high score on coin flips, find the leak, and then measure models the way
# they will be used: on new people, with costs, groups and an uncertainty range.

# %%
# region split
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from tensorflow import keras


def random_split(n, fractions, seed):
    """Row numbers for each part, one row at a time."""
    order = np.random.default_rng(seed).permutation(n)
    cuts = (np.cumsum(fractions)[:-1] * n).round().astype(int)
    return np.split(order, cuts)


def group_split(groups, fractions, seed):
    """Row numbers for each part. All rows of one group stay together."""
    names = np.unique(groups)
    parts = random_split(len(names), fractions, seed)
    return [np.flatnonzero(np.isin(groups, names[part])) for part in parts]


def fit_net(X, y, seed, width=32, epochs=100, rate=0.1):
    """Train with plain SGD. Returns a function from rows to probabilities."""
    rng = np.random.default_rng(seed)  # first weights and batch orders
    sizes = [X.shape[1], width, 1] if width else [X.shape[1], 1]
    model = keras.Sequential([keras.Input((X.shape[1],))])
    for d, out in zip(sizes[:-1], sizes[1:]):
        layer = keras.layers.Dense(out, activation="relu" if out > 1 else None)
        model.add(layer)
        W = rng.normal(0, np.sqrt(1 / d), (out, d)).T  # Keras stores (in, out)
        layer.set_weights([W.astype("float32"), np.zeros(out, "float32")])
    optimiser = keras.optimizers.SGD(learning_rate=rate)
    loss_fn = keras.losses.BinaryCrossentropy(from_logits=True)
    X_all = tf.constant(X, tf.float32)
    y_all = tf.constant(y, tf.float32)

    @tf.function(reduce_retracing=True)
    def step(rows):
        with tf.GradientTape() as tape:
            scores = model(tf.gather(X_all, rows), training=True)[:, 0]
            loss = loss_fn(tf.gather(y_all, rows), scores)
        slopes = tape.gradient(loss, model.trainable_variables)
        optimiser.apply_gradients(zip(slopes, model.trainable_variables))

    for epoch in range(epochs):
        for rows in np.array_split(rng.permutation(len(X)), max(1, len(X) // 32)):
            step(tf.constant(rows))

    def predict(X_new):
        scores = model(tf.constant(X_new, tf.float32), training=False)[:, 0]
        return tf.sigmoid(scores).numpy()

    return predict


def accuracy(predict, X, y):
    return float(np.mean((predict(X) > 0.5) == y))


patients = np.repeat(np.arange(80), 10)  # 80 patients, 10 visits each
train, valid, test = group_split(patients, [0.6, 0.2, 0.2], seed=10)
for name, rows in [("training", train), ("validation", valid), ("test", test)]:
    print(f"{name:10s} {len(rows):3d} visits of {len(set(patients[rows])):2d} patients")
assert not set(patients[train]) & set(patients[test])
# endregion


# %%
def bars(names, values, title, label, line=None):
    fig, ax = plt.subplots(figsize=(4.3, 3.6))
    ax.bar(names, values, color=["#bd3216", "#0b5f8f"])
    for i, value in enumerate(values):
        ax.text(i, value + 0.02, f"{value:.2f}", ha="center", fontsize=14)
    if line:
        ax.axhline(line, color="#222222", linestyle="--")
    ax.set_ylim(0, 1.12)
    ax.set_title(title, fontsize=14)
    ax.set_ylabel("accuracy", fontsize=14)
    ax.tick_params(labelsize=14)
    fig.set_label(label)
    fig.tight_layout()
    plt.show()


# %%
# region leak_on_noise
def make_noise(seed):
    """100 people, 5,000 measurements, and labels that are coin flips."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(100, 5000)), rng.integers(0, 2, 100)


def best_columns(X, y, keep=20):
    gap = np.abs(X[y == 1].mean(axis=0) - X[y == 0].mean(axis=0))
    return np.argsort(gap)[-keep:]


SEEDS = [10, 1010, 2010, 3010, 4010]
leaky = []
for seed in SEEDS:
    X, y = make_noise(seed)
    columns = best_columns(X, y)  # the leak: it looks at every row
    fit, held = random_split(100, [0.7, 0.3], seed)
    predict = fit_net(X[fit][:, columns], y[fit], seed, width=0, epochs=50)
    leaky.append(accuracy(predict, X[held][:, columns], y[held]))
print("test accuracy on coin flips:", " ".join(f"{a:.2f}" for a in leaky))
print(f"mean of the five: {np.mean(leaky):.2f}")
# endregion

# %%
# region honest_noise
honest = []
for seed in SEEDS:
    X, y = make_noise(seed)
    fit, held = random_split(100, [0.7, 0.3], seed)
    columns = best_columns(X[fit], y[fit])  # training rows only
    predict = fit_net(X[fit][:, columns], y[fit], seed, width=0, epochs=50)
    honest.append(accuracy(predict, X[held][:, columns], y[held]))
print("test accuracy on coin flips:", " ".join(f"{a:.2f}" for a in honest))
print(f"mean of the five: {np.mean(honest):.2f}")
bars(
    ["choose, then\nsplit", "split, then\nchoose"],
    [np.mean(leaky), np.mean(honest)],
    "Only the leak beats\na coin",
    f"Choosing columns first gives {np.mean(leaky):.2f} on coin flips, "
    f"splitting first gives {np.mean(honest):.2f}",
    line=0.5,
)
# endregion


# %%
# region random_split
def make_clinic(n_patients, seed, visits=10, d=20):
    """Simulated patients. Visits of one patient look much alike."""
    rng = np.random.default_rng(seed)
    ill = rng.integers(0, 2, n_patients)
    person = rng.normal(size=(n_patients, d))  # what makes each patient unique
    person[:, :2] += 0.5 * (2 * ill[:, None] - 1)  # the weak sign of illness
    X = np.repeat(person, visits, axis=0) + 0.3 * rng.normal(size=(n_patients * 10, d))
    return X, np.repeat(ill, visits), np.repeat(np.arange(n_patients), visits)


def promise_and_truth(split, seed):
    X, y, who = make_clinic(80, seed)
    X_new, y_new, _ = make_clinic(1000, seed + 1)  # patients nobody has seen
    fit, held = split(who, seed)
    predict = fit_net(X[fit], y[fit], seed)
    return accuracy(predict, X[held], y[held]), accuracy(predict, X_new, y_new)


def by_visit(who, seed):
    return random_split(len(who), [0.7, 0.3], seed)


def compare(split):
    results = []
    print("data seed   test score   new patients")
    for seed in SEEDS[:3]:
        results.append(promise_and_truth(split, seed))
        print(f"{seed:9d}   {results[-1][0]:10.2f}   {results[-1][1]:12.2f}")
    return np.mean(results, axis=0)


by_row = compare(by_visit)
print(f"{'mean':>9s}   {by_row[0]:10.2f}   {by_row[1]:12.2f}")
# endregion


# %%
# region patient_split
def by_patient(who, seed):
    return group_split(who, [0.7, 0.3], seed)


by_person = compare(by_patient)
print(f"{'mean':>9s}   {by_person[0]:10.2f}   {by_person[1]:12.2f}")
for title, (promised, got) in [
    ("Random split: the\npromise is broken", by_row),
    ("Patient split: the\npromise roughly holds", by_person),
]:
    bars(
        ["test set", "new patients"],
        [promised, got],
        title,
        f"The test set promised {promised:.2f}, new patients gave {got:.2f}",
    )
# endregion

# %%
# region baseline
simple, common = [], []
for seed in SEEDS[:3]:
    X, y, who = make_clinic(80, seed)
    X_new, y_new, _ = make_clinic(1000, seed + 1)
    fit, held = by_patient(who, seed)
    line = LogisticRegression(max_iter=1000).fit(X[fit], y[fit])
    simple.append(line.score(X_new, y_new))
    common.append(np.mean(y_new == np.round(y[fit].mean())))
print(f"new patients, commonest class:     {np.mean(common):.2f}")
print(f"new patients, logistic regression: {np.mean(simple):.2f}")

# A real table: 569 breast tumours, 30 measurements, one row for each patient.
data = load_breast_cancer()
folds = np.array_split(np.random.default_rng(10).permutation(569), 5)
table = []
print("fold   commonest   logistic   network")
for k in range(5):
    held = folds[k]
    fit = np.concatenate(folds[:k] + folds[k + 1 :])
    mean, spread = data.data[fit].mean(axis=0), data.data[fit].std(axis=0)
    X_fit, X_held = (data.data[fit] - mean) / spread, (data.data[held] - mean) / spread
    y_fit, y_held = data.target[fit], data.target[held]
    line = LogisticRegression(max_iter=1000).fit(X_fit, y_fit)
    net = fit_net(X_fit, y_fit, seed=10, epochs=30)
    table.append(
        [
            np.mean(y_held == np.round(y_fit.mean())),
            line.score(X_held, y_held),
            accuracy(net, X_held, y_held),
        ]
    )
    print(
        f"{k + 1:4d}   {table[-1][0]:9.2f}   {table[-1][1]:8.2f}   {table[-1][2]:7.2f}"
    )
table = np.mean(table, axis=0)
print(f"mean   {table[0]:9.2f}   {table[1]:8.2f}   {table[2]:7.2f}")
# endregion


# %%
# region metrics
def counts(y, flagged):
    """True positives, false positives, missed cases, true negatives."""
    return (
        int(np.sum(flagged & (y == 1))),
        int(np.sum(flagged & (y == 0))),
        int(np.sum(~flagged & (y == 1))),
        int(np.sum(~flagged & (y == 0))),
    )


rng = np.random.default_rng(10)
y_rare = (np.arange(100_000) < 1000).astype(int)  # 1% are positive
scores = rng.normal(size=100_000) + 1.53 * y_rare  # positives score higher
never = np.zeros(100_000, dtype=bool)
print(f"never raise an alarm: accuracy {np.mean(never == y_rare):.2f}")
tp, fp, fn, tn = counts(y_rare, scores > 2)
print(f"alarm above 2: found {tp}, false alarms {fp}, missed {fn}")
precision, recall = tp / (tp + fp), tp / (tp + fn)
print(f"accuracy  {(tp + tn) / 100_000:.2f}")
print(f"precision {precision:.2f}   recall {recall:.2f}")
auc = roc_auc_score(y_rare, scores)
average_precision = average_precision_score(y_rare, scores)
print(f"ROC AUC {auc:.2f}   average precision {average_precision:.2f}")
# endregion


# %%
def draw_costs(thresholds, costs, best):
    fig, ax = plt.subplots(figsize=(4.3, 3.6))
    ax.plot(thresholds, costs, color="#0b5f8f", linewidth=2)
    ax.axvline(best, color="#bd3216", linestyle="--")
    ax.text(best + 0.03, max(costs) * 0.92, f"lowest at {best:.2f}", fontsize=14)
    ax.set_title("A half is not the\ncheapest threshold", fontsize=14)
    ax.set_xlabel("threshold", fontsize=14)
    ax.set_ylabel("cost on validation set", fontsize=14)
    ax.tick_params(labelsize=14)
    fig.set_label(
        f"The total cost is lowest at a threshold of {best:.2f}, far below 0.5"
    )
    fig.tight_layout()
    plt.show()


# %%
# region threshold
def make_screening(seed, n=8000):
    """Simulated screening, one row per person. About 1 in 7 is from a remote site."""
    rng = np.random.default_rng(seed)
    remote = (rng.random(n) < 0.15).astype(int)
    ill = (rng.random(n) < 0.08).astype(int)
    strength = np.where(remote == 1, 0.8, 2.6)  # its older device sees less
    value = rng.normal(size=n) + strength * ill
    return np.stack([value, remote], axis=1), ill, remote


X, y, remote = make_screening(10)
train, valid, test = random_split(len(y), [0.5, 0.25, 0.25], seed=10)
screen = fit_net(X[train], y[train], seed=10, width=16, epochs=30)
MISS, FALSE_ALARM = 10, 1  # a missed case hurts ten times as much


def total_cost(y, probs, threshold):
    tp, fp, fn, tn = counts(y, probs > threshold)
    return MISS * fn + FALSE_ALARM * fp


thresholds = np.arange(1, 100) / 100
p_valid = screen(X[valid])
costs = [total_cost(y[valid], p_valid, t) for t in thresholds]
best = float(thresholds[np.argmin(costs)])
p_test = screen(X[test])
print(f"threshold chosen on the validation set: {best:.2f}")
print("on the test set   found  false alarms  missed   cost")
for t in [0.5, best]:
    tp, fp, fn, tn = counts(y[test], p_test > t)
    cost = total_cost(y[test], p_test, t)
    print(f"threshold {t:.2f}    {tp:5d}  {fp:12d}  {fn:6d}  {cost:5d}")
near = (p_test > 0.6) & (p_test < 0.95)
print(f"given 60% to 95%: {near.sum()} people, {y[test][near].mean():.2f} were ill")
draw_costs(thresholds, costs, best)
# endregion

# %%
# region groups
flagged = p_test > best
group_recall = {}
print("group      people  ill  accuracy  recall  precision")
for name, rows in [
    ("everyone", np.full(len(test), True)),
    ("main", remote[test] == 0),
    ("remote", remote[test] == 1),
]:
    y_g, f_g = y[test][rows], flagged[rows]
    tp, fp, fn, tn = counts(y_g, f_g)
    group_recall[name] = tp / (tp + fn)
    print(
        f"{name:9s}  {rows.sum():6d}  {tp + fn:3d}  {np.mean(f_g == y_g):8.2f}"
        f"  {tp / (tp + fn):6.2f}  {tp / (tp + fp):9.2f}"
    )
never_right = 1 - y[test].mean()
print(f"never raise an alarm, accuracy: {never_right:.2f}")
# endregion


# %%
# region uncertainty
def standard_error(p, n):
    return float(np.sqrt(p * (1 - p) / n))


ill = y[test] == 1
for name, hits in [("accuracy", flagged == y[test]), ("recall", flagged[ill])]:
    p, n = hits.mean(), len(hits)
    again = np.random.default_rng(10).choice(hits, size=(2000, n)).mean(axis=1)
    error = standard_error(p, n)
    print(f"{name:8s} {p:.3f} on {n:4d} cases")
    print(f"  formula {error:.3f}   resampled {again.std():.3f}")
    print(f"  two errors each way: {p - 2 * error:.2f} to {p + 2 * error:.2f}")
    if name == "recall":
        recall_error, recall_resampled = error, again.std()
# endregion

# %%
# region checks
assert np.mean(leaky) > 0.7, "the leak should score far above chance on coin flips"
assert 0.35 < np.mean(honest) < 0.65, "without the leak it should be near chance"
assert by_row[0] - by_row[1] > 0.2, "a split by visit should promise far too much"
assert abs(by_person[0] - by_person[1]) < 0.12, "a patient split should be close"
assert np.mean(simple) > np.mean(common) + 0.05, "there is a real sign to find"
assert table[1] > 0.93 and table[2] > 0.93, "both models should read the tumours"
assert np.mean(never == y_rare) == 0.99, "doing nothing is right 99 times in 100"
assert auc > 0.82 and average_precision < 0.25, "the ranking score should flatter"
assert best < 0.3, "costly misses should pull the threshold down"
assert total_cost(y[test], p_test, best) < total_cost(y[test], p_test, 0.5)
assert group_recall["main"] > group_recall["remote"] + 0.15, "one group is worse off"
assert abs(recall_error - recall_resampled) < 0.01, "formula and resampling agree"
print("All checks passed.")
# endregion
