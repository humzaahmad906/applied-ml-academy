"""Not run yet on the real data. Linear regression from scratch, then on daily bike rentals.

python code/linear_regression_lab.py check              the hand sums, and our fit against scikit-learn
python code/linear_regression_lab.py data/day.csv       the lab, on the UCI Bike Sharing file
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error, r2_score,
                             root_mean_squared_error)

from leakage_lab import time_split

SEED = 0
ROUNDS = 2000             # bootstrap rounds for the comparison
REFITS = 200              # refits on resampled weeks for the twin columns
PLOTS = Path(__file__).parent / "results"


# ---------- 1. The fit ----------
def fit_line(x, y):
    """Intercept and slope for one feature, from the two sums."""
    dx, dy = x - x.mean(), y - y.mean()
    slope = (dx @ dy) / (dx @ dx)
    return y.mean() - slope * x.mean(), slope


def fit_linear(X, y):
    """Intercept, weights and rank for a table X. Centring removes the intercept from the problem."""
    x_mean, y_mean = X.mean(axis=0), y.mean()
    weights, _, rank, _ = np.linalg.lstsq(X - x_mean, y - y_mean, rcond=None)
    return y_mean - x_mean @ weights, weights, rank


# ---------- 2. The scores ----------
def mae(y, prediction):
    return float(np.mean(np.abs(y - prediction)))


def rmse(y, prediction):
    return float(np.sqrt(np.mean((y - prediction) ** 2)))


def r2(y, prediction):
    return float(1 - np.sum((y - prediction) ** 2) / np.sum((y - y.mean()) ** 2))


def mape(y, prediction):
    if np.any(y == 0):
        raise ValueError("MAPE has no meaning when a true value is 0")
    return float(np.mean(np.abs(y - prediction) / np.abs(y)))


# ---------- 3. The tables of features ----------
def calendar_columns(table):
    """Everything here is known long before the day."""
    month = pd.get_dummies(pd.Categorical(table["mnth"], categories=range(1, 13)), prefix="month")
    weekday = pd.get_dummies(pd.Categorical(table["weekday"], categories=range(7)), prefix="weekday")
    columns = pd.concat([month.iloc[:, 1:], weekday.iloc[:, 1:]], axis=1).astype(float)
    columns["holiday"] = table["holiday"].to_numpy(float)
    columns["day_number"] = np.arange(len(table), dtype=float)
    return columns


def weather_columns(table):
    """Stands in for a weather forecast: on the real evening before, only a forecast exists."""
    columns = table[["temp", "hum", "windspeed"]].astype(float).reset_index(drop=True)
    columns["temp_squared"] = columns["temp"] ** 2
    return columns


def weekday_month_mean(train, test):
    """Mean of each weekday-month pair in training; the overall mean where a pair is missing."""
    means = train.groupby(["mnth", "weekday"])["cnt"].mean()
    pairs = pd.MultiIndex.from_frame(test[["mnth", "weekday"]])
    return means.reindex(pairs).fillna(train["cnt"].mean()).to_numpy()


# ---------- 4. Ranges from whole weeks ----------
def weekly_range(difference, rounds=ROUNDS, seed=SEED):
    """Mean of a daily difference with a 95% bootstrap range. Whole weeks are drawn, extra days dropped."""
    full = len(difference) // 7 * 7
    weeks = difference[:full].reshape(-1, 7).mean(axis=1)
    picks = np.random.default_rng(seed).integers(0, len(weeks), size=(rounds, len(weeks)))
    low, high = np.percentile(weeks[picks].mean(axis=1), [2.5, 97.5])
    return float(weeks.mean()), float(low), float(high)


# ---------- 5. Checks ----------
def check():
    x, y = np.array([1.0, 2.0, 3.0]), np.array([2.0, 3.0, 7.0])
    intercept, slope = fit_line(x, y)
    assert np.allclose([intercept, slope], [-1, 2.5])
    prediction = intercept + slope * x
    assert np.isclose(r2(y, prediction), 1 - 1.5 / 14)
    assert np.allclose([mae(y, prediction), rmse(y, prediction)], [2 / 3, np.sqrt(0.5)])

    _, far_slope = fit_line(np.append(x, 10.0), np.append(y, 3.0))
    assert np.isclose(far_slope, -0.02)

    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(200, 4))
    target = 3 + X @ np.array([2.0, -1.0, 0.0, 0.5]) + rng.normal(size=200)
    target += 20                                            # keep it away from 0 for MAPE
    intercept, weights, rank = fit_linear(X, target)
    library = LinearRegression().fit(X, target)
    assert rank == 4 and np.isclose(intercept, library.intercept_)
    assert np.allclose(weights, library.coef_)
    ours = intercept + X @ weights
    for mine, theirs in ((mae, mean_absolute_error), (rmse, root_mean_squared_error),
                         (r2, r2_score), (mape, mean_absolute_percentage_error)):
        assert np.isclose(mine(target, ours), theirs(target, ours))
    print("all checks passed")


# ---------- 6. The lab ----------
def compare(table):
    y = table["cnt"].to_numpy(float)
    train, test = time_split(len(table), 0.2)
    calendar = calendar_columns(table)
    tables = {
        "calendar": calendar,
        "calendar + weather": pd.concat([calendar, weather_columns(table)], axis=1),
        "LEAK casual + registered": table[["casual", "registered"]].astype(float),
    }
    predictions = {
        "mean": np.full(len(y), y[train].mean()),
        "weekday-month mean": weekday_month_mean(table.iloc[train], table),
    }
    for name, columns in tables.items():
        X = columns.to_numpy()
        intercept, weights, rank = fit_linear(X[train], y[train])
        if rank < X.shape[1]:
            print(f"warning: {name} has rank {rank} for {X.shape[1]} columns")
        predictions[name] = intercept + X @ weights
        if name == "calendar + weather":
            print(pd.Series(weights, index=columns.columns).round(2).to_string())

    print(f"\n{'method':26}{'train MAE':>10}{'MAE':>8}{'RMSE':>8}{'R2':>8}{'mean miss':>11}")
    for name, p in predictions.items():
        print(f"{name:26}{mae(y[train], p[train]):10.0f}{mae(y[test], p[test]):8.0f}"
              f"{rmse(y[test], p[test]):8.0f}{r2(y[test], p[test]):8.3f}{np.mean(y[test] - p[test]):11.0f}")

    miss = {name: np.abs(y - p)[test] for name, p in predictions.items()}
    for new in ("calendar", "calendar + weather"):
        mean, low, high = weekly_range(miss[new] - miss["weekday-month mean"])
        print(f"{new} minus weekday-month mean, absolute error: {mean:.0f}, 95% range {low:.0f} to {high:.0f}")
    return y, train, test, predictions["calendar + weather"]


def residual_plots(y, train, test, prediction):
    PLOTS.mkdir(exist_ok=True)
    residual = y - prediction
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.scatter(prediction[train], residual[train], s=8)
    left.set(xlabel="prediction, training days", ylabel="truth minus prediction")
    right.scatter(train, residual[train], s=8, label="training")
    right.scatter(test, residual[test], s=8, label="test")
    right.set(xlabel="day number")
    right.legend()
    for axis in (left, right):
        axis.axhline(0, color="black", linewidth=1)
    figure.tight_layout()
    figure.savefig(PLOTS / "03-residuals.png", dpi=120)


def twin_columns(table):
    """Refit on resampled training weeks with temp and its near copy atemp."""
    y = table["cnt"].to_numpy(float)
    train, test = time_split(len(table), 0.2)
    X = pd.concat([calendar_columns(table), table[["temp", "atemp"]]], axis=1).to_numpy(float)
    spread = X[train][:, -2:].std(axis=0)                   # a usual change of each column
    starts = np.arange(0, len(train) - 6, 7)
    rng = np.random.default_rng(SEED)
    alone, both, predictions = [], [], []
    for _ in range(REFITS):
        rows = (rng.choice(starts, size=len(starts))[:, None] + np.arange(7)).ravel()
        intercept, weights, _ = fit_linear(X[rows], y[rows])
        alone.append(weights[-2:] * spread)
        both.append(weights[-2:] @ spread)
        predictions.append(intercept + X[test] @ weights)
    print(f"\ncorrelation of temp and atemp in training: {np.corrcoef(X[train][:, -2:].T)[0, 1]:.4f}")
    print("effect in bikes of one usual change, middle 95% over the refits")
    for name, values in (("temp alone", np.array(alone)[:, 0]), ("atemp alone", np.array(alone)[:, 1]),
                         ("both together", np.array(both))):
        low, high = np.percentile(values, [2.5, 97.5])
        print(f"{name:15}{low:8.0f} to {high:.0f}")
    print(f"usual change of a test prediction between refits: {np.std(predictions, axis=0).mean():.0f}")


def main(path):
    table = pd.read_csv(path, parse_dates=["dteday"]).sort_values("dteday").reset_index(drop=True)
    assert (table["casual"] + table["registered"] == table["cnt"]).all()
    residual_plots(*compare(table))
    twin_columns(table)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    check() if sys.argv[1] == "check" else main(sys.argv[1])
