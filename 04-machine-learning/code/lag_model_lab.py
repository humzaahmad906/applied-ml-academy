"""Lesson 4.24: forecasting with a table of lags and boosting. This script has not been run yet.

Usage, from the course folder:
  python code/lag_model_lab.py data/day.csv
  python code/lag_model_lab.py --electricity data/LD2011_2014.txt
  python code/lag_model_lab.py data/day.csv --library      (also needs: uv pip install mlforecast)
"""
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

SEED = 0
SEASON = 7


# ---------- 1. The table ----------
def lag_table(series, lags, windows, horizon):
    """Each row predicts series[t] from values known at the origin, t - horizon.

    Returns X, y, target_rows. Columns: the lags (0 = value at the origin), then means of the
    last `window` values up to and including the origin. Rows without full history are left out.
    """
    series = np.asarray(series, dtype=float)
    first_origin = max(list(lags) + [window - 1 for window in windows])
    origins = np.arange(first_origin, len(series) - horizon)
    total = np.concatenate([[0.0], np.cumsum(series)])
    columns = [series[origins - lag] for lag in lags]
    columns += [(total[origins + 1] - total[origins + 1 - window]) / window for window in windows]
    target_rows = origins + horizon
    return np.column_stack(columns), series[target_rows], target_rows


def latest_row(history, lags, windows):
    """The same columns for a forecast made now: the origin is the last value of history."""
    values = [history[-1 - lag] for lag in lags] + [history[-window:].mean() for window in windows]
    return np.array([values], dtype=float)


def useful_lags(horizon):
    """The two newest values, and the two newest values with the weekday of the target."""
    same_weekday = -horizon % SEASON
    return sorted({0, 1, same_weekday, same_weekday + SEASON})


WINDOWS = [28, 7]           # the last window, the 7-day mean, is the base for `relative`


# ---------- 2. One model for one horizon ----------
def new_model():
    return HistGradientBoostingRegressor(learning_rate=0.05, max_iter=200, max_leaf_nodes=8,
                                         early_stopping=False, random_state=SEED)


def prepare(X, target_rows, mode):
    """Put the lags on the right scale and add the weekday of the target, which is known ahead."""
    base = X[:, -1]
    if mode == "change":
        X = X - base[:, None]
    elif mode == "ratio":
        X = X / base[:, None]
    return np.column_stack([X, target_rows % SEASON]), base


def to_target(y, base, mode):
    return {"level": y, "change": y - base, "ratio": y / base}[mode]


def from_target(prediction, base, mode):
    return {"level": prediction, "change": prediction + base, "ratio": prediction * base}[mode]


def training_rows(history, horizon, mode):
    X, y, rows = lag_table(history, useful_lags(horizon), WINDOWS, horizon)
    X, base = prepare(X, rows, mode)
    return X, to_target(y, base, mode)


def predict_step(model, history, horizon, mode):
    row = latest_row(history, useful_lags(horizon), WINDOWS)
    X, base = prepare(row, np.array([len(history) - 1 + horizon]), mode)
    return float(from_target(model.predict(X), base, mode)[0])


# ---------- 3. Many steps ----------
def direct_forecast(history, horizon, mode="level"):
    """One model per step. Every model sees only real values."""
    return np.array([predict_step(new_model().fit(*training_rows(history, h, mode)), history, h, mode)
                     for h in range(1, horizon + 1)])


def recursive_forecast(history, horizon, mode="level"):
    """One model for tomorrow. Its forecasts become the newest lags of the later steps."""
    model = new_model().fit(*training_rows(history, 1, mode))
    values = np.array(history, dtype=float)
    for _ in range(horizon):
        values = np.append(values, predict_step(model, values, 1, mode))
    return values[-horizon:]


def leaking_forecast(series, cut, horizon, mode="level"):
    """WRONG on purpose: before each day it reads the true value of the day before."""
    model = new_model().fit(*training_rows(series[:cut], 1, mode))
    return np.array([predict_step(model, series[:cut + step], 1, mode) for step in range(horizon)])


# ---------- 4. Lab one: Bike Sharing ----------
def run_bikes(path):
    from backtest_lab import METHODS, TEST_DAYS, report, rolling_origins, truth_rows
    from smoothing_lab import holt_winters_forecast
    from time_series_lab import load_daily

    _, rentals = load_daily(path)
    methods = {
        "seasonal naive": METHODS["seasonal naive"],
        "Holt-Winters, damped": lambda h, steps: holt_winters_forecast(h, steps, damped=True),
        "direct, level": direct_forecast,
        "direct, change": lambda h, steps: direct_forecast(h, steps, "change"),
        "recursive, change": lambda h, steps: recursive_forecast(h, steps, "change"),
    }
    for horizon in (1, 7, 28):
        report(rentals, methods, horizon)
    origins = rolling_origins(len(rentals), len(rentals) - TEST_DAYS, 28, 28)
    wrong = np.array([leaking_forecast(rentals, cut, 28, "change") for cut, _ in origins])
    print(f"\nLEAKING, sold as 28 days ahead: MAE {np.abs(wrong - truth_rows(rentals, origins)).mean():.0f}")


# ---------- 5. Lab two: many series ----------
def load_clients(path, n_clients=20):
    """Daily kWh, 2012-01-01 to 2014-09-30. Later days stay locked for the project in 4.26."""
    import pandas as pd

    table = pd.read_csv(path, sep=";", decimal=",", index_col=0, parse_dates=True)
    day = (table.index - pd.Timedelta(minutes=15)).floor("D")      # a label marks the end of 15 minutes
    daily = (table.groupby(day).sum() / 4).loc["2012-01-01":"2014-09-30"]
    complete = daily.columns[(daily > 0).all()]
    chosen = np.random.default_rng(SEED).choice(complete, size=n_clients, replace=False)
    return daily[sorted(chosen)]


def run_electricity(path, horizons=(7, 28), first_train=730, step=19):
    from backtest_lab import mase
    from cross_validation_lab import paired_range
    from time_series_lab import seasonal_naive

    clients = load_clients(path).to_numpy().T                       # one row per client
    print("clients, days:", clients.shape)
    for horizon in horizons:
        losses = {"seasonal naive": [], "one model each": [], "one shared model": []}
        groups = []
        for cut in range(first_train, clients.shape[1] - horizon + 1, step):
            tables = [training_rows(series[:cut], horizon, "ratio") for series in clients]
            shared = new_model().fit(np.vstack([X for X, _ in tables]), np.concatenate([y for _, y in tables]))
            for series, (X, y) in zip(clients, tables):
                history, truth = series[:cut], series[cut + horizon - 1:cut + horizon]
                forecasts = {
                    "seasonal naive": seasonal_naive(history, horizon, SEASON)[-1],
                    "one model each": predict_step(new_model().fit(X, y), history, horizon, "ratio"),
                    "one shared model": predict_step(shared, history, horizon, "ratio"),
                }
                for name, value in forecasts.items():
                    losses[name].append(mase(truth, np.array([value]), history, SEASON))
                groups.append(cut)
        print(f"\nDay {horizon}: mean scaled error over {len(set(groups))} origins and {len(clients)} clients")
        for name, values in losses.items():
            print(f"  {name:<18}{np.mean(values):.3f}")
        for old, new in (("one model each", "one shared model"), ("seasonal naive", "one shared model")):
            change, low, high = paired_range(losses[old], losses[new], groups=groups)
            print(f"  {new} minus {old}: {change:.3f}, range {low:.3f} to {high:.3f}")


# ---------- 6. The same table in a library ----------
def compare_with_mlforecast(path):
    import pandas as pd
    from mlforecast import MLForecast
    from mlforecast.lag_transforms import RollingMean

    from time_series_lab import load_daily

    dates, rentals = load_daily(path)
    frame = pd.DataFrame({"unique_id": "bikes", "ds": dates, "y": rentals})
    library = MLForecast(models=[], freq="D", lags=[1, 7], lag_transforms={1: [RollingMean(7)]})
    theirs = library.preprocess(frame)[["lag1", "lag7", "rolling_mean_lag1_window_size7"]].to_numpy()
    ours, _, _ = lag_table(rentals, lags=[0, 6], windows=[7], horizon=1)
    print("same shape:", ours.shape == theirs.shape, " largest gap:", np.abs(ours - theirs).max())


if __name__ == "__main__":
    paths = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    if "--electricity" in sys.argv:
        run_electricity(paths[0])
    elif "--library" in sys.argv:
        compare_with_mlforecast(paths[0])
    else:
        run_bikes(paths[0] if paths else "data/day.csv")
