"""Lesson 4.7. Bias, variance, k-NN, ridge and lasso. Not run yet.

python code/regularization_lab.py                       # hand examples and generated data
python code/regularization_lab.py --bike data/day.csv   # adds ridge on Bike Sharing
"""
import argparse

import numpy as np
from sklearn.linear_model import Lasso, Ridge
from sklearn.neighbors import KNeighborsRegressor

from cross_validation_lab import bike_table, month_weekday_mean, paired_range
from leakage_lab import time_split

NOISE_SD = 0.3


# ---------- 1. k nearest neighbours ----------
def knn_predict(X_train, y_train, X_new, k):
    """Mean label of the k closest training rows. X is 2-D."""
    out = np.empty(len(X_new))
    for i, row in enumerate(X_new):
        distance = ((X_train - row) ** 2).sum(axis=1)
        nearest = np.argsort(distance, kind="stable")[:k]
        out[i] = y_train[nearest].mean()
    return out


# ---------- 2. Ridge and lasso ----------
def ridge_fit(X, y, lam):
    """Minimise squared error + lam * sum(w^2). The intercept is not penalised."""
    x_mean, y_mean = X.mean(axis=0), y.mean()
    Xc, yc = X - x_mean, y - y_mean
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ yc)
    return w, y_mean - x_mean @ w


def lasso_fit(X, y, lam, rounds=1000):
    """Minimise half the squared error + lam * sum(|w|), one weight at a time."""
    x_mean, y_mean = X.mean(axis=0), y.mean()
    Xc, yc = X - x_mean, y - y_mean
    w = np.zeros(X.shape[1])
    sxx = (Xc ** 2).sum(axis=0)
    for _ in range(rounds):
        for j in range(len(w)):
            if sxx[j] == 0:                                # a constant column keeps weight 0
                continue
            rest = yc - Xc @ w + Xc[:, j] * w[j]           # what the other columns leave over
            sxy = Xc[:, j] @ rest
            w[j] = np.sign(sxy) * max(abs(sxy) - lam, 0) / sxx[j]
    return w, y_mean - x_mean @ w


def hand_examples():
    X, y = np.array([[-1.0], [0.0], [1.0]]), np.array([-2.0, -1.0, 3.0])
    for lam in (1e-9, 2.0, 5.0, 8.0):
        ours = ridge_fit(X, y, lam)[0][0], lasso_fit(X, y, lam)[0][0]
        library = Ridge(alpha=lam).fit(X, y).coef_[0], Lasso(alpha=lam / len(y)).fit(X, y).coef_[0]
        print(f"lambda {lam:3.0f}  ridge {ours[0]:.3f} (sklearn {library[0]:.3f})  "
              f"lasso {ours[1]:.3f} (sklearn {library[1]:.3f})")


# ---------- 3. Bias and variance on a known curve ----------
def truth(x):
    return np.sin(2 * np.pi * x)


def sample(n_rows, rng):
    x = rng.random(n_rows)
    return x, truth(x) + rng.normal(0, NOISE_SD, n_rows)


def powers(x, degree):
    return np.vander(2 * x - 1, degree + 1, increasing=True)[:, 1:]   # x moved to -1..1, no constant


def split_error(predict, n_rows=30, repeats=500, seed=0):
    """Refit on many samples. Returns bias squared, variance and the error measured on fresh labels."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(0.05, 0.95, 50)
    fits, measured = np.empty((repeats, len(grid))), np.empty(repeats)
    for r in range(repeats):
        x, y = sample(n_rows, rng)
        fits[r] = predict(x, y, grid)
        fresh = truth(grid) + rng.normal(0, NOISE_SD, len(grid))
        measured[r] = np.mean((fresh - fits[r]) ** 2)
    bias2 = np.mean((fits.mean(axis=0) - truth(grid)) ** 2)
    return bias2, fits.var(axis=0).mean(), measured.mean()


def polynomial(degree, lam):
    def predict(x, y, grid):
        w, b = ridge_fit(powers(x, degree), y, lam)
        return powers(grid, degree) @ w + b
    return predict


def neighbours(k):
    return lambda x, y, grid: knn_predict(x[:, None], y, grid[:, None], k)


def bias_variance_lab():
    print(f"\nnoise {NOISE_SD ** 2:.3f}   model   bias^2   variance   their sum with noise   measured")
    models = {f"degree {d}": polynomial(d, 1e-8) for d in (1, 3, 5, 9)}
    models |= {f"degree 9, lambda {lam:g}": polynomial(9, lam) for lam in (0.01, 1.0, 100.0)}
    models |= {f"k-NN, k = {k}": neighbours(k) for k in (1, 3, 9, 30)}
    for name, predict in models.items():
        bias2, variance, measured = split_error(predict)
        print(f"{name:22s} {bias2:.3f}  {variance:.3f}  {bias2 + variance + NOISE_SD ** 2:.3f}  {measured:.3f}")


def learning_curve_lab(repeats=200):
    print("\nrows  degree: training error / fresh error")
    x_new, y_new = sample(5000, np.random.default_rng(99))
    for n_rows in (15, 30, 100, 1000):
        line = f"{n_rows:5d}"
        for degree in (1, 9):
            rng, errors = np.random.default_rng(1), []
            for _ in range(repeats):
                x, y = sample(n_rows, rng)
                w, b = ridge_fit(powers(x, degree), y, 1e-3)
                errors.append((np.mean((powers(x, degree) @ w + b - y) ** 2),
                               np.mean((powers(x_new, degree) @ w + b - y_new) ** 2)))
            seen, fresh = np.median(errors, axis=0)
            line += f"   {degree}: {seen:.3f} / {fresh:.3f}"
        print(line)


def twin_lab(repeats=200):
    """Two almost equal columns. Which one does each method keep?"""
    rng, first_only, second_only, ridge_gap = np.random.default_rng(3), 0, 0, []
    for _ in range(repeats):
        a = rng.normal(size=60)
        X = np.column_stack([a, a + rng.normal(0, 0.05, 60)])
        y = a + rng.normal(0, 0.5, 60)
        lasso = Lasso(alpha=0.1).fit(X, y).coef_
        ridge = Ridge(alpha=10.0).fit(X, y).coef_
        first_only += lasso[1] == 0 and lasso[0] != 0
        second_only += lasso[0] == 0 and lasso[1] != 0
        ridge_gap.append(abs(ridge[0] - ridge[1]))
    print(f"\ntwins: lasso kept only the first {first_only} times, only the second {second_only} times, "
          f"of {repeats}; mean gap between the ridge weights {np.mean(ridge_gap):.3f}")


# ---------- 4. Ridge on Bike Sharing ----------
def bike_lab(path):
    df, X, y, week = bike_table(path)
    # Products of every pair of columns: month x weekday, years x month, and so on
    left, right = np.triu_indices(X.shape[1], k=1)
    X = np.hstack([X, X[:, left] * X[:, right]])
    rest, test = time_split(len(y), 0.2)
    fit, valid = time_split(len(rest), 0.2)                # the last part of the training rows
    X = X[:, X[fit].std(axis=0) > 0]                       # columns that never change in the fitting rows
    mean, sd = X[fit].mean(axis=0), X[fit].std(axis=0)
    Z = (X - mean) / sd
    print(f"\nBike Sharing: {len(fit)} rows to fit, {Z.shape[1]} columns")
    scores = {}
    for lam in 10.0 ** np.arange(-3, 6):
        model = Ridge(alpha=lam).fit(Z[fit], y[fit])
        seen = np.abs(y[fit] - model.predict(Z[fit])).mean()
        scores[lam] = np.abs(y[valid] - model.predict(Z[valid])).mean()
        print(f"lambda {lam:10g}  MAE seen {seen:7.0f}  validation {scores[lam]:7.0f}")
    best = min(scores, key=scores.get)
    base = np.abs(y[test] - month_weekday_mean(df, y, rest, test))
    print(f"chosen lambda {best:g}; month and weekday mean on the test days {base.mean():.0f}")
    for lam in (1e-3, best):
        loss = np.abs(y[test] - Ridge(alpha=lam).fit(Z[rest], y[rest]).predict(Z[test]))
        gap, low, high = paired_range(base, loss, groups=week[test])
        print(f"lambda {lam:10g}  test MAE {loss.mean():.0f}  minus baseline {gap:+.0f} ({low:+.0f} to {high:+.0f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bike", help="path to day.csv from the UCI Bike Sharing dataset")
    args = parser.parse_args()
    hand_examples()
    bias_variance_lab()
    learning_curve_lab()
    twin_lab()
    if args.bike:
        bike_lab(args.bike)
