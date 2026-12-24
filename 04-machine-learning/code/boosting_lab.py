"""Lesson 4.10: gradient boosting. This script has not been run yet.

Run from the course folder:  python code/boosting_lab.py data/day.csv
Needs numpy, pandas and scikit-learn, and day.csv from the UCI Bike Sharing page:
https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset (CC BY 4.0)
"""
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              HistGradientBoostingRegressor, RandomForestRegressor)
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from cross_validation_lab import paired_range
from features_lab import make_preprocessor
from leakage_lab import time_split

CALENDAR = ["day", "mnth", "weekday", "holiday"]
WEATHER = ["temp", "temp_sq", "hum", "windspeed"]
CATEGORIES = ["mnth", "weekday", "holiday"]


# --- Boosting with stumps, from scratch ---

def fit_stump(X, residual, curvature):
    """Best single cut for the residuals: (column, cut, left value, right value)."""
    n, best_score, best = len(residual), -np.inf, None
    for column in range(X.shape[1]):
        order = np.argsort(X[:, column])
        x, r = X[order, column], residual[order]
        n_left = np.arange(1, n)
        sum_left = np.cumsum(r)[:-1]
        sum_right = r.sum() - sum_left
        score = sum_left ** 2 / n_left + sum_right ** 2 / (n - n_left)
        score[x[1:] == x[:-1]] = -np.inf         # no cut between equal values
        i = int(np.argmax(score))
        if score[i] > best_score:
            best_score, best = score[i], (column, (x[i] + x[i + 1]) / 2)
    column, cut = best
    left = X[:, column] <= cut
    return (column, cut, residual[left].sum() / curvature[left].sum(),
            residual[~left].sum() / curvature[~left].sum())


def stump_values(stump, X):
    column, cut, left_value, right_value = stump
    return np.where(X[:, column] <= cut, left_value, right_value)


def boost(X, y, rounds, rate, loss="squared"):
    """Return the start value and the stumps. `loss` is "squared" or "log"."""
    mean = np.mean(y)
    start = mean if loss == "squared" else np.log(mean / (1 - mean))
    score, stumps = np.full(len(y), start, dtype=float), []
    for _ in range(rounds):
        if loss == "squared":
            residual, curvature = y - score, np.ones(len(y))
        else:
            p = 1 / (1 + np.exp(-score))
            residual, curvature = y - p, p * (1 - p)
        stump = fit_stump(X, residual, curvature)
        score += rate * stump_values(stump, X)
        stumps.append(stump)
    return start, stumps


def predict_boost(model, X, rate):
    """Predicted value for squared loss, predicted log-odds for log loss."""
    start, stumps = model
    return start + rate * sum(stump_values(s, X) for s in stumps)


def check_against_library():
    x = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([2.0, 4.0, 8.0, 10.0])
    print("hand example after two rounds:",
          predict_boost(boost(x, y, rounds=2, rate=0.5), x, 0.5))

    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3))
    y = np.sin(2 * X[:, 0]) + 0.5 * X[:, 1] + rng.normal(0, 0.3, 500)
    ours = predict_boost(boost(X, y, 50, 0.1), X, 0.1)
    library = GradientBoostingRegressor(n_estimators=50, learning_rate=0.1,
                                        max_depth=1, random_state=0).fit(X, y)
    print(f"squared error: largest gap {np.abs(ours - library.predict(X)).max():.6f}")

    label = (y > 0.3).astype(int)
    ours = predict_boost(boost(X, label, 50, 0.1, loss="log"), X, 0.1)
    library = GradientBoostingClassifier(n_estimators=50, learning_rate=0.1,
                                         max_depth=1, random_state=0).fit(X, label)
    print(f"log loss: largest gap {np.abs(ours - library.decision_function(X)).max():.6f}")


# --- The lab on Bike Sharing ---

def load_days(path):
    days = pd.read_csv(path).sort_values("dteday").reset_index(drop=True)
    days["day"] = np.arange(len(days))
    days["temp_sq"] = days["temp"] ** 2
    return days                                  # casual and registered are never used


def mse(y, p):
    return float(np.mean((np.asarray(y) - np.asarray(p)) ** 2))


def make_ridge(columns, alpha):
    numeric = [c for c in columns if c not in CATEGORIES]
    categorical = [c for c in columns if c in CATEGORIES]
    return Pipeline([("prep", make_preprocessor(numeric, categorical)),
                     ("model", Ridge(alpha=alpha))])


def make_forest(setting):
    leaf, share = setting
    return RandomForestRegressor(n_estimators=500, min_samples_leaf=leaf,
                                 max_features=share, n_jobs=-1, random_state=0)


def make_boosting(leaves, rounds):
    return HistGradientBoostingRegressor(learning_rate=0.05, max_iter=rounds,
                                         max_leaf_nodes=leaves, min_samples_leaf=10,
                                         early_stopping=False, random_state=0)


def choose(make, settings, fit, val, columns):
    """The setting with the lowest validation error."""
    errors = [mse(val["cnt"], make(s).fit(fit[columns], fit["cnt"]).predict(val[columns]))
              for s in settings]
    return settings[int(np.argmin(errors))]


def choose_boosting(X_fit, y_fit, X_val, y_val, max_rounds=800):
    """Tree size and number of rounds with the lowest validation error."""
    best = (np.inf, None, None)
    for leaves in (4, 8, 16):
        model = make_boosting(leaves, max_rounds).fit(X_fit, y_fit)
        errors = [mse(y_val, p) for p in model.staged_predict(X_val)]
        i = int(np.argmin(errors))
        if errors[i] < best[0]:
            best = (errors[i], leaves, i + 1)
    return best


def predict_all(train, test, columns):
    """Tune on the last part of `train`, refit on all of it, predict `test`."""
    fit_rows, val_rows = time_split(len(train), 0.2)
    fit, val = train.iloc[fit_rows], train.iloc[val_rows]
    out = {}

    table = train.groupby(["mnth", "weekday"])["cnt"].mean().rename("mean").reset_index()
    out["month-weekday mean"] = test.merge(table, on=["mnth", "weekday"], how="left")["mean"] \
        .fillna(train["cnt"].mean()).to_numpy()

    alpha = choose(lambda a: make_ridge(columns, a), [0.1, 1, 10, 100], fit, val, columns)
    ridge = make_ridge(columns, alpha).fit(train[columns], train["cnt"])
    out["ridge"] = ridge.predict(test[columns])

    settings = [(leaf, share) for leaf in (1, 5, 20) for share in (0.3, 1.0)]
    setting = choose(make_forest, settings, fit, val, columns)
    out["forest"] = make_forest(setting).fit(train[columns], train["cnt"]).predict(test[columns])

    _, leaves, rounds = choose_boosting(fit[columns], fit["cnt"], val[columns], val["cnt"])
    boosting = make_boosting(leaves, rounds).fit(train[columns], train["cnt"])
    out["boosting"] = boosting.predict(test[columns])

    # Boosting that starts from ridge instead of from the mean.
    early = make_ridge(columns, alpha).fit(fit[columns], fit["cnt"])
    _, leaves, rounds = choose_boosting(fit[columns], fit["cnt"] - early.predict(fit[columns]),
                                        val[columns], val["cnt"] - early.predict(val[columns]))
    rest = make_boosting(leaves, rounds).fit(train[columns],
                                             train["cnt"] - ridge.predict(train[columns]))
    out["ridge, then boosting"] = out["ridge"] + rest.predict(test[columns])
    return out


def compare_models(days, columns, title):
    train_rows, test_rows = time_split(len(days), 0.2)
    train, test = days.iloc[train_rows], days.iloc[test_rows]
    y, week = test["cnt"].to_numpy(), test["day"].to_numpy() // 7
    out = predict_all(train, test, columns)
    print(f"\n{title}\nmodel, RMSE, mean of (prediction - actual)")
    for name, p in out.items():
        print(f"{name:22s} {np.sqrt(mse(y, p)):8.0f} {np.mean(p - y):+8.0f}")
    loss = {name: (y - p) ** 2 for name, p in out.items()}
    for old, new in [("month-weekday mean", "ridge"), ("ridge", "forest"),
                     ("ridge", "boosting"), ("forest", "boosting"),
                     ("ridge", "ridge, then boosting")]:
        mean, low, high = paired_range(loss[old], loss[new], groups=week)
        print(f"squared error, {new} minus {old}: {mean:+,.0f} ({low:+,.0f} to {high:+,.0f})")


def compare_early_stopping(days, columns):
    """Choose the rounds on a random slice and on the latest block. Which score was honest?"""
    train_rows, test_rows = time_split(len(days), 0.2)
    train, test = days.iloc[train_rows], days.iloc[test_rows]
    later = time_split(len(train), 0.2)
    order = np.random.default_rng(0).permutation(len(train))
    slices = {"random slice": (order[len(later[1]):], order[:len(later[1])]),
              "latest block": later}
    print("\nvalidation, leaves, rounds, RMSE promised, RMSE on the test")
    for name, (fit_rows, val_rows) in slices.items():
        fit, val = train.iloc[fit_rows], train.iloc[val_rows]
        error, leaves, rounds = choose_boosting(fit[columns], fit["cnt"],
                                                val[columns], val["cnt"])
        model = make_boosting(leaves, rounds).fit(train[columns], train["cnt"])
        real = mse(test["cnt"], model.predict(test[columns]))
        print(f"{name:13s} {leaves:3d} {rounds:4d} {np.sqrt(error):7.0f} {np.sqrt(real):7.0f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python code/boosting_lab.py data/day.csv")
    check_against_library()
    bike_days = load_days(sys.argv[1])
    compare_models(bike_days, CALENDAR, "calendar only")
    compare_models(bike_days, CALENDAR + WEATHER, "calendar and the weather of the day")
    compare_early_stopping(bike_days, CALENDAR + WEATHER)
