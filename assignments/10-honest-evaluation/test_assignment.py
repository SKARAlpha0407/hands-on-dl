import numpy as np
import pytest

# 40 patients with 1 to 7 visits each, so rows and patients give different shares.
PATIENTS = np.repeat(np.arange(500, 540), np.arange(40) % 7 + 1)


def test_no_patient_in_two_parts(impl):
    parts = impl.group_split(PATIENTS, [0.6, 0.2, 0.2], 3)
    assert len(parts) == 3, "Return one array of row numbers for each fraction."
    names = [set(PATIENTS[p]) for p in parts]
    assert not (names[0] & names[1] or names[0] & names[2] or names[1] & names[2]), (
        "A patient is in two parts. Mix and cut the patients, not the rows."
    )
    rows = sorted(np.concatenate(parts).tolist())
    assert rows == list(range(len(PATIENTS))), "Every row belongs to exactly one part."
    sizes = [len(n) for n in names]
    assert sizes == [24, 8, 8], f"60%, 20% and 20% of 40 patients, not {sizes}."


def test_the_seed_decides_the_split(impl):
    def held(seed):
        return tuple(impl.group_split(PATIENTS, [0.7, 0.3], seed)[1].tolist())

    assert held(1) == held(1), "The same seed should give the same parts."
    assert len({held(s) for s in range(4)}) == 4, "Another seed, other patients."


def test_standardiser_learns_from_training_rows_only(impl):
    # Column 0 holds 1 and 3: mean 2, spread 1 (divide by the number of rows).
    train = np.array([[1.0, 7.0], [3.0, 7.0]])
    scaler = impl.Standardiser().fit(train)
    assert scaler is not None, "fit() should return the object."
    out = scaler.transform(train)
    assert np.allclose(out, [[-1, 0], [1, 0]]), (
        f"Expected [[-1, 0], [1, 0]], got {out.tolist()}. A constant column gives 0."
    )
    later = scaler.transform(np.array([[100.0, 7.0], [200.0, 7.0]]))
    assert np.allclose(later[:, 0], [98, 198]), "transform() must not learn again."
    assert np.allclose(scaler.transform(train), out), "transform() changed the scaler."


def test_report_counts_and_scores(impl):
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    y = (rng.random(200) < 0.2).astype(int)
    p = np.clip(0.3 * y + rng.random(200) * 0.7, 0, 1)
    groups = np.where(np.arange(200) < 150, 4, 9)
    got = impl.report(y, p, 0.4, groups)
    flagged = p > 0.4
    tn, fp, fn, tp = metrics.confusion_matrix(y, flagged).ravel()
    assert (got["tp"], got["fp"], got["fn"], got["tn"]) == (tp, fp, fn, tn)
    assert got["accuracy"] == pytest.approx(metrics.accuracy_score(y, flagged))
    assert got["precision"] == pytest.approx(metrics.precision_score(y, flagged))
    assert got["recall"] == pytest.approx(metrics.recall_score(y, flagged))
    a = got["accuracy"]
    assert got["standard_error"] == pytest.approx(np.sqrt(a * (1 - a) / 200)), (
        "standard_error is the square root of accuracy * (1 - accuracy) / rows."
    )
    for g in (4, 9):
        want = np.mean(flagged[groups == g] == y[groups == g])
        assert got["group_accuracy"][g] == pytest.approx(want), f"Check group {g}."


def test_a_case_at_the_threshold_is_not_flagged(impl):
    got = impl.report(np.array([0, 1]), np.array([0.5, 0.9]), 0.5, np.array([1, 2]))
    assert (got["tp"], got["fp"], got["tn"]) == (1, 0, 1), (
        "Flag only when p > threshold."
    )


def test_no_positive_predictions(impl):
    y, p = np.array([0, 1, 0]), np.array([0.1, 0.2, 0.3])
    got = impl.report(y, p, 0.9, np.array([1, 1, 2]))
    assert got["precision"] == 0 and got["recall"] == 0, "Give 0, not nan or an error."


def clinic(n, seed):
    """Simulated patients, 5 visits each, with columns on awkward scales."""
    rng = np.random.default_rng(seed)
    ill = rng.integers(0, 2, n)
    person = rng.normal(size=(n, 20))
    person[:, :2] += 0.7 * (2 * ill[:, None] - 1)
    X = np.repeat(person, 5, axis=0) + 0.3 * rng.normal(size=(5 * n, 20))
    return 50 * X + 300, np.repeat(ill, 5), np.repeat(np.arange(n), 5)


def test_the_reported_score_holds_for_new_patients(impl):
    reported, real = [], []
    for seed in (0, 1000, 2000):
        X, y, patients = clinic(150, seed)
        predict, result = impl.train_and_report(X, y, patients, seed)
        X_new, y_new, _ = clinic(1000, seed + 77)
        reported.append(result["accuracy"])
        real.append(np.mean((np.asarray(predict(X_new)) > 0.5) == y_new))
        rows = result["tp"] + result["fp"] + result["fn"] + result["tn"]
        assert 100 <= rows <= 300, "Report on test rows only, not on every row."
    gap = np.mean(reported) - np.mean(real)
    assert np.mean(real) > 0.62, (
        f"On new patients the model reaches {np.mean(real):.2f}. Check that predict() "
        "scales raw rows with the training numbers, and that training runs."
    )
    assert abs(gap) < 0.10, (
        f"You report {np.mean(reported):.2f}, new patients give {np.mean(real):.2f}. "
        "Do visits of one patient sit on both sides of your split?"
    )
