"""Lesson 4.21: rolling origins, MASE and error by horizon step. This script has not been run yet.

Usage, from the course folder:
  python code/backtest_lab.py data/day.csv
  python code/backtest_lab.py data/day.csv --library     (also needs: uv pip install statsforecast)
"""
import sys

import numpy as np

from cross_validation_lab import paired_range
from time_series_lab import load_daily, naive, seasonal_naive

SEASON = 7
TEST_DAYS = 364          # 52 whole weeks, and 13 blocks of 28 days


# ---------- 1. The backtest ----------
def rolling_origins(n_rows, first_train, horizon, step):
    """Pairs (cut, end): train on rows 0:cut, test on rows cut:end. Only full horizons."""
    return [(cut, cut + horizon) for cut in range(first_train, n_rows - horizon + 1, step)]


def backtest(series, forecaster, origins, window=None, gap=0):
    """One row of forecasts per origin. forecaster(history, horizon) never sees the test rows.

    window: keep only the last `window` known values (sliding). None keeps all (growing).
    gap:    the newest `gap` values have not arrived yet at the moment of the forecast.
    """
    rows = []
    for cut, end in origins:
        known = series[:cut - gap]
        if window is not None:
            known = known[-window:]
        forecast = forecaster(known, gap + end - cut)
        rows.append(forecast[gap:])
    return np.array(rows)


def truth_rows(series, origins):
    return np.array([series[cut:end] for cut, end in origins])


# ---------- 2. Scores ----------
def mase(y_true, y_pred, y_train, season):
    """MAE divided by the mean absolute seasonal difference inside y_train."""
    scale = np.abs(y_train[season:] - y_train[:-season]).mean()
    if scale == 0:
        raise ValueError("the training series repeats exactly, so MASE has no scale")
    return float(np.abs(y_true - y_pred).mean() / scale)


# ---------- 3. One more simple method ----------
def weekday_mean(history, horizon, weeks=4):
    """Mean of the last `weeks` values of the same weekday. weeks=None uses all full weeks."""
    full_weeks = len(history) // SEASON
    weeks = full_weeks if weeks is None else min(weeks, full_weeks)
    pattern = history[-weeks * SEASON:].reshape(weeks, SEASON).mean(axis=0)
    return pattern[np.arange(horizon) % SEASON]


METHODS = {
    "naive": naive,
    "seasonal naive": lambda history, horizon: seasonal_naive(history, horizon, SEASON),
    "weekday mean, 4 weeks": weekday_mean,
    "weekday mean, all": lambda history, horizon: weekday_mean(history, horizon, None),
}


def report(series, methods, horizon, gap=0):
    """Score every method on the same target days, against seasonal naive."""
    origins = rolling_origins(len(series), len(series) - TEST_DAYS, horizon, horizon)
    truth = truth_rows(series, origins)
    forecasts = {name: backtest(series, f, origins, gap=gap) for name, f in methods.items()}
    base_loss = np.abs(forecasts["seasonal naive"] - truth)
    block = np.arange(TEST_DAYS) // 28
    print(f"\nHorizon {horizon}, gap {gap}, {len(origins)} origins")
    print(f"{'method':<24}{'MAE':>8}{'bias':>8}{'MASE':>7}{'ratio':>7}   change in MAE, 95% range")
    for name, forecast in forecasts.items():
        loss = np.abs(forecast - truth)
        scaled = np.mean([mase(t, f, series[:cut - gap], SEASON)
                          for t, f, (cut, _) in zip(truth, forecast, origins)])
        _, low, high = paired_range(base_loss.ravel(), loss.ravel(), groups=block)
        print(f"{name:<24}{loss.mean():8.0f}{(forecast - truth).mean():8.0f}{scaled:7.2f}"
              f"{loss.mean() / base_loss.mean():7.2f}   {low:.0f} to {high:.0f}")
    return forecasts, truth


# ---------- 4. The same origins in a library ----------
def compare_with_statsforecast(dates, series, horizon=28):
    import pandas as pd
    from statsforecast import StatsForecast
    from statsforecast.models import SeasonalNaive, SeasonalWindowAverage

    table = pd.DataFrame({"unique_id": "bikes", "ds": dates, "y": series})
    models = [SeasonalNaive(season_length=SEASON),
              SeasonalWindowAverage(season_length=SEASON, window_size=4)]
    result = StatsForecast(models=models, freq="D").cross_validation(
        df=table, h=horizon, step_size=horizon, n_windows=TEST_DAYS // horizon)
    result = result.sort_values("ds")
    origins = rolling_origins(len(series), len(series) - TEST_DAYS, horizon, horizon)
    our_cutoffs = [dates[cut - 1] for cut, _ in origins]
    print("\nsame cutoffs:", list(result["cutoff"].drop_duplicates()) == our_cutoffs)
    for ours, theirs in (("seasonal naive", "SeasonalNaive"),
                         ("weekday mean, 4 weeks", "SeasWA")):
        gap = np.abs(backtest(series, METHODS[ours], origins).ravel() - result[theirs].to_numpy())
        print(f"largest difference, {ours}: {gap.max():.4f}")


def main(path, library=False):
    dates, rentals = load_daily(path)
    for horizon in (1, 7, 28):
        forecasts, truth = report(rentals, METHODS, horizon)
    print("\nHorizon 28: MAE for each week of the plan")
    for name, forecast in forecasts.items():
        by_week = np.abs(forecast - truth).reshape(len(truth), 4, 7).mean(axis=(0, 2))
        print(f"{name:<24}" + "".join(f"{value:8.0f}" for value in by_week))
    print("\nHorizon 28: MAE for each origin")
    for name, forecast in forecasts.items():
        print(f"{name:<24}" + "".join(f"{value:6.0f}" for value in np.abs(forecast - truth).mean(axis=1)))
    report(rentals, METHODS, 7, gap=3)
    if library:
        compare_with_statsforecast(dates, rentals)


if __name__ == "__main__":
    paths = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    main(paths[0] if paths else "data/day.csv", library="--library" in sys.argv)
