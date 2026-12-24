"""Not run yet. Logistic regression from scratch, then a test of whether it finds known weights.

python code/logistic_regression_lab.py check    the hand sums, a gradient check, and our fit against scikit-learn
python code/logistic_regression_lab.py          the lab: more rows, better weights? Then separated classes.
"""
import sys
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression

# scikit-learn 1.8.0 warns when C is infinite, although its docs say to use exactly that.
warnings.filterwarnings("ignore", message="Setting penalty=None")

SEED = 0
TRUE_INTERCEPT = -1.0
TRUE_WEIGHTS = np.array([1.0, -0.5, 0.0])      # the third column does nothing
SIZES = (50, 200, 800, 3200, 12800)
REPEATS = 200                                  # fresh training sets per size
TEST_ROWS = 50_000


# ---------- 1. The model ----------
def sigmoid(z):
    """1 / (1 + e^-z), written so that no large number is ever computed."""
    return np.exp(-np.logaddexp(0, -z))


def log_loss(z, y):
    """Mean log loss from the scores z. Safe for any size of z."""
    return float(np.mean(np.logaddexp(0, z) - y * z))


def gradient(X, y, intercept, weights):
    error = sigmoid(intercept + X @ weights) - y           # p - y, one per row
    return error.mean(), X.T @ error / len(y)


def fit_logistic(X, y, step=None, max_steps=50_000, tolerance=1e-8):
    """Gradient descent from zero. Stops when every slope is tiny."""
    if step is None:                                       # 1 / the steepest possible bend
        table = np.column_stack([np.ones(len(y)), X])
        step = 4 / np.linalg.eigvalsh(table.T @ table / len(y))[-1]
    intercept, weights = 0.0, np.zeros(X.shape[1])
    for _ in range(max_steps):
        slope_0, slopes = gradient(X, y, intercept, weights)
        if max(abs(slope_0), np.abs(slopes).max()) < tolerance:
            return intercept, weights
        intercept -= step * slope_0
        weights = weights - step * slopes
    raise RuntimeError("not at the bottom yet: scale the columns, or look for separated classes")


# ---------- 2. Checks ----------
def check():
    X, y = np.array([[1.0], [-1.0]]), np.array([1.0, 0.0])
    slope_0, slopes = gradient(X, y, 0.0, np.zeros(1))
    assert np.isclose(slope_0, 0) and np.isclose(slopes[0], -0.5)
    assert np.isclose(log_loss(np.zeros(2), y), np.log(2))
    assert np.allclose(sigmoid(X @ np.array([0.5])), [0.6225, 0.3775], atol=1e-4)
    assert np.isclose(log_loss(X @ np.array([0.5]), y), 0.4741, atol=1e-4)
    assert np.isfinite(log_loss(np.array([5000.0, -5000.0]), y))

    X, y, _ = make_rows(400, np.random.default_rng(SEED))
    point, h = np.array([0.3, -0.2, 0.7, 0.1]), 1e-5       # any point, not the best one
    slope_0, slopes = gradient(X, y, point[0], point[1:])
    for i, ours in enumerate([slope_0, *slopes]):
        up, down = point.copy(), point.copy()
        up[i] += h
        down[i] -= h
        measured = (log_loss(up[0] + X @ up[1:], y) - log_loss(down[0] + X @ down[1:], y)) / (2 * h)
        assert np.isclose(ours, measured, atol=1e-7)

    intercept, weights = fit_logistic(X, y)
    library = LogisticRegression(C=np.inf, tol=1e-8, max_iter=10_000).fit(X, y)
    assert np.isclose(intercept, library.intercept_[0], atol=1e-3)
    assert np.allclose(weights, library.coef_[0], atol=1e-3)
    # At the bottom, the mean prediction equals the share of ones.
    assert np.isclose(sigmoid(intercept + X @ weights).mean(), y.mean())
    print("all checks passed")


# ---------- 3. The lab ----------
def make_rows(n, rng):
    """Rows whose true weights and true probabilities we know."""
    X = rng.normal(size=(n, len(TRUE_WEIGHTS)))
    true_z = TRUE_INTERCEPT + X @ TRUE_WEIGHTS
    y = (rng.random(n) < sigmoid(true_z)).astype(float)
    return X, y, true_z


def growing_samples():
    rng = np.random.default_rng(SEED)
    X_test, y_test, true_z = make_rows(TEST_ROWS, rng)
    print(f"true weights {TRUE_WEIGHTS}, floor (true probabilities): {log_loss(true_z, y_test):.4f}")
    print(f"{'rows':>6}  {'first weight: mean, middle 95%':34}{'third weight: middle 95%':28}"
          f"{'model loss':>11}{'base-rate loss':>15}{'worse than base':>17}")
    for n in SIZES:
        found, model_loss, base_loss = [], [], []
        for _ in range(REPEATS):
            X, y, _ = make_rows(n, rng)
            share = y.mean()
            if share in (0.0, 1.0):
                raise RuntimeError("only one class in the training rows")
            model = LogisticRegression(C=np.inf, max_iter=10_000).fit(X, y)
            found.append(model.coef_[0])
            model_loss.append(log_loss(model.intercept_[0] + X_test @ model.coef_[0], y_test))
            base_loss.append(log_loss(np.full(TEST_ROWS, np.log(share / (1 - share))), y_test))
        found = np.array(found)
        low, high = np.percentile(found, [2.5, 97.5], axis=0)
        first = f"{found[:, 0].mean():.3f}, {low[0]:.2f} to {high[0]:.2f}"
        third = f"{low[2]:.2f} to {high[2]:.2f}"
        worse = np.mean(np.array(model_loss) > np.array(base_loss))
        print(f"{n:6}  {first:34}{third:28}{np.mean(model_loss):11.4f}{np.mean(base_loss):15.4f}{worse:17.1%}")


def separated_classes():
    X, y = np.array([[1.0], [-1.0]]), np.array([1.0, 0.0])
    print("\nseparated classes, gradient descent with step 1")
    weights = np.zeros(1)
    for step in range(1, 10_001):
        weights = weights - gradient(X, y, 0.0, weights)[1]
        if step in (1, 10, 100, 1000, 10_000):
            print(f"  step {step:6}: weight {weights[0]:.3f}, loss {log_loss(X @ weights, y):.5f}")
    print("separated classes, with a penalty")
    for C in (1, 100, 10_000):
        model = LogisticRegression(C=C, tol=1e-8, max_iter=10_000).fit(X, y)
        print(f"  C = {C:6}: weight {model.coef_[0, 0]:.3f}")


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
    elif not sys.argv[1:]:
        growing_samples()
        separated_classes()
    else:
        sys.exit(__doc__)
