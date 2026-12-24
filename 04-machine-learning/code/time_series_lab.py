"""Lesson 4.20: trend, season and three naive forecasts. This script has not been run yet.

Usage, from the course folder:  python code/time_series_lab.py data/day.csv
"""
import sys

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf

SEED = 0


# ---------- 1. Load ----------
def load_daily(path):
    """Return the dates and the daily counts, with every calendar day present."""
    table = pd.read_csv(path, parse_dates=["dteday"])
    if table["dteday"].duplicated().any():
        raise ValueError("the same date appears twice")
    series = table.set_index("dteday")["cnt"].astype(float).sort_index().asfreq("D")
    if series.isna().any():
        raise ValueError(f"missing days: {list(series.index[series.isna()].date)}")
    return series.index, series.to_numpy()


# ---------- 2. Look for structure ----------
def autocorrelation(series, lag):
    """Correlation of the series with itself, lag steps back."""
    if lag == 0:
        return 1.0
    dev = series - series.mean()
    return float((dev[lag:] * dev[:-lag]).sum() / (dev**2).sum())


def decompose(series, season):
    """Additive parts for an odd season. The trend uses FUTURE values: describe, never forecast."""
    if season % 2 == 0:
        raise ValueError("this simple version needs an odd season")
    half = season // 2
    trend = np.full(len(series), np.nan)
    for t in range(half, len(series) - half):
        trend[t] = series[t - half:t + half + 1].mean()
    detrended = series - trend
    pattern = np.array([np.nanmean(detrended[pos::season]) for pos in range(season)])
    pattern -= pattern.mean()
    seasonal = pattern[np.arange(len(series)) % season]
    return trend, seasonal, series - trend - seasonal


# ---------- 3. Three naive forecasts ----------
def naive(history, horizon):
    return np.full(horizon, history[-1], dtype=float)


def seasonal_naive(history, horizon, season):
    """Repeat the last full season."""
    if len(history) < season:
        raise ValueError("history is shorter than one season")
    last_season = np.asarray(history[-season:], dtype=float)
    return last_season[np.arange(horizon) % season]


def drift(history, horizon):
    """Continue the straight line from the first value to the last."""
    slope = (history[-1] - history[0]) / (len(history) - 1)
    return history[-1] + slope * np.arange(1, horizon + 1)


# ---------- 4. The lab ----------
def fill_from_neighbours(series, test_share=0.2, seed=SEED):
    """The dishonest test: random test days, guessed from the training days around them."""
    rng = np.random.default_rng(seed)
    days = np.arange(len(series))
    is_test = rng.random(len(series)) < test_share
    guess = np.interp(days[is_test], days[~is_test], series[~is_test])
    return float(np.abs(series[is_test] - guess).mean())


def main(path):
    dates, rentals = load_daily(path)
    print(f"{len(rentals)} days, {dates[0].date()} to {dates[-1].date()}")

    print("\nAutocorrelation: ours, statsmodels, pandas")
    library = acf(rentals, nlags=28)
    for lag in (1, 2, 3, 7, 14, 28):
        overlap = pd.Series(rentals).autocorr(lag)
        print(f"lag {lag:2d}  {autocorrelation(rentals, lag):6.3f}  {library[lag]:6.3f}  {overlap:6.3f}")

    print("\nWeekly pattern, first seven positions: ours, STL (mean of its changing pattern)")
    _, ours, rest = decompose(rentals, 7)
    stl = STL(rentals, period=7, robust=True).fit()
    for pos in range(7):
        print(f"{dates[pos].day_name():<10} {ours[pos]:8.0f} {stl.seasonal[pos::7].mean():8.0f}")
    print(f"spread of the remainder: ours {np.nanstd(rest):.0f}, STL {np.std(stl.resid):.0f}")

    print(f"\nRandom days filled from their neighbours, MAE {fill_from_neighbours(rentals):.0f}")

    horizon = 28
    cuts = range(len(rentals) - 13 * horizon, len(rentals), horizon)
    print(f"\nReal forecasts, {horizon} days ahead, MAE for each start")
    print("last known day      naive  seasonal     drift")
    rows = []
    for cut in cuts:
        history, truth = rentals[:cut], rentals[cut:cut + horizon]
        forecasts = (naive(history, horizon), seasonal_naive(history, horizon, 7), drift(history, horizon))
        rows.append([np.abs(truth - f).mean() for f in forecasts])
        print(dates[cut - 1].date(), "".join(f"{mae:10.0f}" for mae in rows[-1]))
    print("mean      ", "".join(f"{mae:10.0f}" for mae in np.mean(rows, axis=0)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/day.csv")
