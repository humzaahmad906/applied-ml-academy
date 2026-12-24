"""The checks pass. explore, fit and test were run once to see that they finish; their output was not read.

Project 1 of course 2 (lesson 2.16): do six blood values improve a forecast enough to be worth it?

python code/blood_test_project.py check              hand sums, gradient, safe rate, rule
python code/blood_test_project.py explore            the training rows: shapes, five patients, correlations
python code/blood_test_project.py fit                fit A and B on the training rows, compare with the exact answer
python code/blood_test_project.py test --margin 3    open the test rows, once, with your own margin

Needs NumPy, SciPy and scikit-learn. The data comes with scikit-learn.
"""
import argparse

import numpy as np
from sklearn.datasets import load_diabetes

from gradient_descent_lab import curvatures, descend, least_squares
from gradients_lab import numeric_gradient
from intervals_lab import bootstrap, t_range
from tests_lab import sign_flip_test

TRAIN_ROWS = 300
CHEAP = ["age", "sex", "bmi", "bp"]


# --- data -----------------------------------------------------------------------

def load_parts(seed=0):
    """X_train, X_test, y_train, y_test and the column names, in the original units."""
    data = load_diabetes(scaled=False)
    order = np.random.default_rng(seed).permutation(len(data.target))
    train, test = order[:TRAIN_ROWS], order[TRAIN_ROWS:]
    return (data.data[train], data.data[test], data.target[train], data.target[test],
            list(data.feature_names))


def columns_for(model, names):
    """Column numbers of model "A" (the cheap four) or "B" (all ten)."""
    if model not in ("A", "B"):
        raise ValueError("the model is 'A' or 'B'")
    return [names.index(name) for name in (CHEAP if model == "A" else names)]


def scale(train, other):
    """Both tables, scaled with the mean and spread of `train`, with a column of ones in front."""
    mean, spread = train.mean(axis=0), train.std(axis=0)

    def apply(table):
        return np.column_stack([np.ones(len(table)), (table - mean) / spread])

    return apply(train), apply(other)


# --- model ----------------------------------------------------------------------

def safe_rate(X):
    """1 / (mean squared length of a row). No direction of the loss is steeper than that mean."""
    return 1 / np.mean(np.sum(X**2, axis=1))


def fit(X, y, steps=5000):
    """Weights after gradient descent from zero, on half the mean squared error."""
    _, grad = least_squares(X, y)
    return descend(grad, np.zeros(X.shape[1]), safe_rate(X), steps)[-1]


def verdict(low, high, margin):
    """The rule of section 2, read from the top."""
    if low > margin:
        return "worth it"
    if high < margin:
        return "not worth it"
    return "cannot tell"


# --- commands -------------------------------------------------------------------

def check():
    # one column by hand: gradient, curvature and the first steps
    x, y = np.array([[-1.0], [0.0], [1.0]]), np.array([-2.0, -1.0, 3.0])
    _, grad = least_squares(x, y)
    assert np.allclose(grad(np.zeros(1)), -5 / 3)
    assert np.allclose(curvatures(x), 2 / 3)
    path = descend(grad, [0.0], 1.0, 40)[:, 0]
    assert np.allclose(path[:3], [0, 5 / 3, 20 / 9])
    assert np.allclose((path[1:4] - 2.5) / (path[:3] - 2.5), 1 / 3)
    assert np.isclose(path[-1], 2.5)

    # the bound on the four deliveries of lesson 2.8
    deliveries = np.array([[1, 10], [-1, 10], [1, -10], [-1, -10]], dtype=float)
    assert np.isclose(1 / safe_rate(deliveries), 101)
    assert np.isclose(curvatures(deliveries)[-1], 100)

    # both models on the real training rows
    X_train, X_test, y_train, y_test, names = load_parts()
    assert len(y_train) == 300 and len(y_test) == 142
    rng = np.random.default_rng(1)
    for model, width in (("A", 5), ("B", 11)):
        columns = columns_for(model, names)
        X, _ = scale(X_train[:, columns], X_test[:, columns])
        assert X.shape == (300, width)
        assert np.isclose(safe_rate(X), 1 / width)
        assert curvatures(X)[-1] <= width
        loss, grad = least_squares(X, y_train)
        w = rng.normal(size=width)                          # not zero, where bugs can hide
        exact = grad(w)
        assert np.max(np.abs(exact - numeric_gradient(loss, w))) < 1e-6 * np.linalg.norm(exact)
        losses = [loss(point) for point in descend(grad, np.zeros(width), safe_rate(X), 50)]
        assert np.all(np.diff(losses) < 0)                  # downhill at every step

    # five invented patients
    gains = np.array([50, 30, 20, 40, 60]) - np.array([40, 35, 20, 30, 50])
    assert np.isclose(gains.mean(), 5) and np.isclose(gains.std(ddof=1), 7.07, atol=5e-3)
    assert np.allclose(t_range(gains), (-3.8, 13.8), atol=0.05)
    assert np.isclose(sign_flip_test(gains), 8 / 32)

    # the rule, on made-up ranges
    for low, high, answer in ((4, 9, "worth it"), (3.1, 12, "worth it"),
                              (-2, 1, "not worth it"), (0.5, 2.5, "not worth it"),
                              (-1, 9, "cannot tell"), (1.5, 6, "cannot tell")):
        assert verdict(low, high, 3) == answer
    assert verdict(1.5, 6, 1) == "worth it"
    print("All checks passed.")


def explore():
    X, _, y, _, names = load_parts()
    for model in "AB":
        columns = columns_for(model, names)
        print(f"model {model}: X has shape {scale(X[:, columns], X[:, columns])[0].shape}")
    print("\nfive training patients, in the original units")
    print("  ".join(f"{name:>6}" for name in names + ["target"]))
    for row, target in zip(X[:5], y):
        print("  ".join(f"{value:6.1f}" for value in [*row, target]))
    print(f"\ntarget: mean {y.mean():.1f}, average distance from it {np.mean(np.abs(y - y.mean())):.1f}")
    print("\ncorrelations between the columns")
    print("      " + " ".join(f"{name:>5}" for name in names))
    for name, row in zip(names, np.corrcoef(X, rowvar=False)):
        print(f"{name:>5} " + " ".join(f"{value:5.2f}" for value in row))


def fit_command():
    X_train, _, y, _, names = load_parts()
    for model in "AB":
        columns = columns_for(model, names)
        X, _ = scale(X_train[:, columns], X_train[:, columns])
        loss, _ = least_squares(X, y)
        w, exact = fit(X, y), np.linalg.lstsq(X, y)[0]
        print(f"\nmodel {model}, rate {safe_rate(X):.4f}")
        print(f"loss: descent {loss(w):.4f}, exact {loss(exact):.4f}")
        print(f"largest gap between two predictions: {np.max(np.abs(X @ (w - exact))):.4f}")
        print("weight   descent     exact")
        for name, a, b in zip(["ones"] + [names[c] for c in columns], w, exact):
            print(f"{name:>6} {a:9.3f} {b:9.3f}")

        forecast = X @ w
        miss = y - forecast
        spread = miss.std()
        print(f"spread of the misses: {spread:.1f}")
        for k, bell in ((1, 68.3), (2, 95.4)):
            print(f"within {k} spread(s): {100 * np.mean(np.abs(miss) <= k * spread):.1f}%  (bell curve {bell}%)")
        low_half = forecast <= np.median(forecast)
        print(f"spread where the forecast is low: {miss[low_half].std():.1f}, high: {miss[~low_half].std():.1f}")


def test(margin):
    X_train, X_test, y_train, y_test, names = load_parts()
    misses = {"always the average": np.abs(y_test - y_train.mean())}
    for model in "AB":
        columns = columns_for(model, names)
        X, X_new = scale(X_train[:, columns], X_test[:, columns])
        misses[f"model {model}"] = np.abs(y_test - X_new @ fit(X, y_train))
    for name, miss in misses.items():
        print(f"average miss, {name}: {miss.mean():.2f}")
    gain = misses["model A"] - misses["model B"]            # above zero: the blood test helped
    low, high = bootstrap(gain)
    print(f"\ngain of B: {gain.mean():.2f}, 95% range {low:.2f} to {high:.2f}, {len(gain)} patients")
    print(f"sign-flip p-value: {sign_flip_test(gain):.4f}")
    print(f"margin {margin:g}: {verdict(low, high, margin)}")


def main():
    parser = argparse.ArgumentParser(description="Project 1: is the blood test worth it?")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "explore", "fit"):
        commands.add_parser(name)
    commands.add_parser("test").add_argument(
        "--margin", type=float, required=True, help="the gain that makes the blood test worth it; choose it first")
    args = parser.parse_args()
    if args.command == "test":
        test(args.margin)
    else:
        {"check": check, "explore": explore, "fit": fit_command}[args.command]()


if __name__ == "__main__":
    main()
