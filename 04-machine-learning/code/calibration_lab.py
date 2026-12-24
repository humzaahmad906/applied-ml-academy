"""Not run yet: the Bank Marketing experiment in this file has not been run, so lesson 4.12 states no results from it.

Check probabilities, and repair them in four ways.

python code/calibration_lab.py                                   # check our code on made-up data
python code/calibration_lab.py data/bank-additional-full.csv     # the experiment
"""
import argparse

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

SEED = 0
EDGE = 1e-4                       # forests can say exactly 0 or 1, and the log-odds of those are infinite


# ---------- 1. Measure ----------
def brier(y, p):
    return float(np.mean((np.asarray(p, float) - np.asarray(y)) ** 2))


def reliability_table(y, p, bins=10):
    """For each non-empty equal-width bin: mean predicted, share of positives, rows."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    which = np.minimum((p * bins).astype(int), bins - 1)          # p = 1 belongs to the last bin
    return [(float(p[which == b].mean()), float(y[which == b].mean()), int((which == b).sum()))
            for b in np.unique(which)]


def calibration_error(y, p, bins=10):
    """Average gap between predicted and real, weighted by the rows in each bin."""
    return sum(rows * abs(predicted - share) for predicted, share, rows in reliability_table(y, p, bins)) / len(y)


def error_by_luck(p, bins=10, rounds=200, seed=SEED):
    """The error that a perfect model with these p stays under in 95% of draws."""
    rng, p = np.random.default_rng(seed), np.asarray(p, float)
    return float(np.quantile([calibration_error(rng.random(len(p)) < p, p, bins) for _ in range(rounds)], 0.95))


# ---------- 2. Repair. Each fit returns a function from old p to new p ----------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def log_odds(p):
    p = np.clip(np.asarray(p, float), EDGE, 1 - EDGE)
    return np.log(p / (1 - p))


def fit_platt(p, y):
    """new log-odds = slope * old log-odds + shift, chosen by log loss."""
    y, z = np.asarray(y), log_odds(p)
    positives, negatives = (y == 1).sum(), (y == 0).sum()
    target = np.where(y == 1, (positives + 1) / (positives + 2), 1 / (negatives + 2))   # Platt's softer labels

    def loss(w):
        new = w[0] * z + w[1]
        return np.mean(np.logaddexp(0, new) - target * new)

    slope, shift = minimize(loss, [0.0, 0.0]).x
    return lambda new: sigmoid(slope * log_odds(new) + shift)


def fit_temperature(p, y):
    """new log-odds = old log-odds / T."""
    y, z = np.asarray(y), log_odds(p)

    def loss(log_t):
        scaled = z / np.exp(log_t)
        return np.mean(np.logaddexp(0, scaled) - y * scaled)

    t = np.exp(minimize_scalar(loss, bounds=(-3, 3), method="bounded").x)
    return lambda new: sigmoid(log_odds(new) / t)


def fit_isotonic(p, y):
    """Pool neighbours until the shares never go down."""
    values, inverse = np.unique(np.asarray(p, float), return_inverse=True)
    rows = np.bincount(inverse).astype(float)
    shares = np.bincount(inverse, weights=np.asarray(y, float)) / rows
    blocks = []                                                   # [share, rows, how many values]
    for share, n in zip(shares, rows):
        blocks.append([share, n, 1])
        while len(blocks) > 1 and blocks[-2][0] >= blocks[-1][0]:
            share_b, n_b, k_b = blocks.pop()
            share_a, n_a, k_a = blocks.pop()
            blocks.append([(share_a * n_a + share_b * n_b) / (n_a + n_b), n_a + n_b, k_a + k_b])
    fitted = np.repeat([b[0] for b in blocks], [b[2] for b in blocks])
    return lambda new: np.interp(new, values, fitted)             # straight lines between, flat outside


def undo_undersampling(p, kept):
    """True probability, when only a share `kept` of the negatives was used in training."""
    p = np.asarray(p, float)
    return kept * p / (kept * p + 1 - p)


# ---------- 3. Check, then the experiment ----------
def check():
    y = np.array([1, 1, 1, 0, 0, 1, 0, 0, 0, 0])                                # the example in the lesson
    p = np.array([0.8] * 5 + [0.2] * 5)
    assert np.isclose(brier(y, p), 0.22) and np.isclose(calibration_error(y, p), 0.10)
    assert np.isclose(brier(y, np.where(p == 0.8, 0.6, p)), 0.20)
    assert np.allclose(fit_temperature(p, y)(np.array([0.8, 0.2])), [0.7, 0.3], atol=1e-3)
    assert np.allclose(fit_isotonic([.1, .3, .5, .7, .9], [0, 1, 0, 1, 1])([.1, .3, .5, .7, .9]), [0, .5, .5, 1, 1])
    assert np.isclose(undo_undersampling(0.5, 0.1), 1 / 11)

    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(2000, 2))
    y = (rng.random(2000) < sigmoid(X[:, 0] - 1)).astype(int)
    model = LogisticRegression(class_weight="balanced").fit(X[:1000], y[:1000])
    old = model.predict_proba(X[1000:])[:, 1]
    useless = rng.random(1000)                                        # the mean must still become the base rate
    assert np.isclose(fit_platt(useless, y[1000:])(useless).mean(), y[1000:].mean(), atol=0.01)
    for name, fit in [("sigmoid", fit_platt), ("isotonic", fit_isotonic), ("temperature", fit_temperature)]:
        library = CalibratedClassifierCV(FrozenEstimator(model), method=name).fit(X[1000:], y[1000:])
        assert np.allclose(fit(old, y[1000:])(old), library.predict_proba(X[1000:])[:, 1], atol=0.005), name
    print("our methods agree with scikit-learn")


def experiment(path):
    from cross_validation_lab import paired_range
    from features_lab import make_preprocessor
    from leakage_lab import time_split
    from thresholds_lab import CATEGORICAL, NUMERIC, load_bank, logistic, roc_auc

    X, y = load_bank(path)
    earlier, later = time_split(len(y), 0.2)
    train, block = time_split(len(earlier), 0.25)                 # 60% train, 20% calibration block, 20% later
    shuffled = np.random.default_rng(SEED).permutation(block)
    fit_rows, same_period = np.sort(shuffled[::2]), np.sort(shuffled[1::2])
    for name, rows in [("train", train), ("fit", fit_rows), ("same period", same_period), ("later", later)]:
        print(f"{name:12s} rows {len(rows):6d}   share of positives {y[rows].mean():.3f}")

    forest = Pipeline([("prep", make_preprocessor(NUMERIC, CATEGORICAL)),
                       ("model", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1))])
    models = {"logistic": logistic(), "weighted": logistic("balanced"), "forest": forest}
    positives = y[train].sum()
    kept = positives / (len(train) - positives)                   # "balanced" weights act like this kept share

    for name, model in models.items():
        model.fit(X.iloc[train], y[train])
        p_fit = model.predict_proba(X.iloc[fit_rows])[:, 1]
        repairs = {"raw": lambda p: p, "platt": fit_platt(p_fit, y[fit_rows]),
                   "isotonic": fit_isotonic(p_fit, y[fit_rows]), "temperature": fit_temperature(p_fit, y[fit_rows])}
        if name == "weighted":
            repairs["odds formula"] = lambda p: undo_undersampling(p, kept)
        for part, rows in [("same period", same_period), ("later", later)]:
            raw = model.predict_proba(X.iloc[rows])[:, 1]
            constant = np.full(len(rows), y[fit_rows].mean())
            print(f"\n{name}, {part}: share of positives {y[rows].mean():.3f}, "
                  f"Brier of a constant {brier(y[rows], constant):.4f}")
            print("method        mean p  Brier   error  by luck  AUC    Brier minus raw")
            for method, repair in repairs.items():
                p = repair(raw)
                mean, low, high = paired_range((raw - y[rows]) ** 2, (p - y[rows]) ** 2, groups=rows // 200)
                print(f"{method:13s} {p.mean():.3f}  {brier(y[rows], p):.4f}  {calibration_error(y[rows], p):.3f}  "
                      f"{error_by_luck(p):.3f}    {roc_auc(y[rows], p):.3f}  {mean:+.4f} ({low:+.4f} to {high:+.4f})")
            if name == "logistic":
                p, contact = repairs["platt"](raw), X["contact"].iloc[rows].to_numpy()
                for value in np.unique(contact):
                    chosen = contact == value
                    print(f"  platt, contact = {value}: rows {chosen.sum()}, mean p {p[chosen].mean():.3f}, "
                          f"real share {y[rows][chosen].mean():.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?")
    args = parser.parse_args()
    check()
    if args.path:
        experiment(args.path)
