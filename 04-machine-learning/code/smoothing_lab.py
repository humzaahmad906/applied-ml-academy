"""Lesson 4.22: exponential smoothing, Holt and Holt-Winters. This script has not been run yet.

Usage, from the course folder:  python code/smoothing_lab.py data/day.csv
"""
import sys

import numpy as np
from scipy.optimize import minimize
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from backtest_lab import METHODS, SEASON, report
from time_series_lab import load_daily


# ---------- 1. Level only ----------
def smooth_level(series, alpha, level):
    """The level after each value. The forecast for every later day is the last level."""
    levels = []
    for value in series:
        level = level + alpha * (value - level)
        levels.append(level)
    return np.array(levels)


def unrolled_level(series, alpha, level):
    """The same last level, written as one weighted sum."""
    age = np.arange(len(series))[::-1]          # 0 for the newest value
    weights = alpha * (1 - alpha) ** age
    return float((weights * series).sum() + (1 - alpha) ** len(series) * level)


# ---------- 2. Level, trend and season ----------
def start_state(series, season):
    """Level, trend and pattern at the end of the first season, from the first two seasons."""
    first, second = series[:season].mean(), series[season:2 * season].mean()
    trend = (second - first) / season
    middle = (season - 1) / 2
    line = first + trend * (np.arange(season) - middle)
    return first + trend * middle, trend, list(series[:season] - line)


def holt_winters(series, season, alpha, beta, gamma, phi=1.0):
    """Run the recursion. Returns the final state and the one-step errors."""
    level, trend, pattern = start_state(series, season)
    errors = []
    for t in range(season, len(series)):
        base = level + phi * trend
        error = series[t] - (base + pattern[t % season])
        level = base + alpha * error
        trend = phi * trend + alpha * beta * error
        pattern[t % season] += gamma * error
        errors.append(error)
    return (level, trend, pattern), np.array(errors)


def forecast_from(state, n_seen, horizon, season, phi=1.0):
    level, trend, pattern = state
    steps = np.cumsum(phi ** np.arange(1, horizon + 1))      # 1, 2, 3, ... when phi is 1
    positions = (n_seen + np.arange(horizon)) % season
    return level + steps * trend + np.array(pattern)[positions]


# ---------- 3. Choose the settings on the past only ----------
def fit_settings(series, season, damped):
    """Smallest sum of squared one-step errors, from three starting points."""
    def unpack(x):
        alpha, beta, share = x[:3]
        return alpha, beta, share * (1 - alpha), (x[3] if damped else 1.0)

    def mean_square(x):
        _, errors = holt_winters(series, season, *unpack(x))
        return float((errors**2).mean() / series.var())

    bounds = [(0.001, 0.999), (0.0, 0.999), (0.0, 0.999)] + ([(0.8, 0.98)] if damped else [])
    starts = [[0.1, 0.05, 0.1], [0.3, 0.1, 0.3], [0.7, 0.2, 0.1]]
    tries = [minimize(mean_square, start + ([0.9] if damped else []), bounds=bounds, method="L-BFGS-B")
             for start in starts]
    return unpack(min(tries, key=lambda result: result.fun).x)


def holt_winters_forecast(history, horizon, season=SEASON, damped=False):
    settings = fit_settings(history, season, damped)
    state, _ = holt_winters(history, season, *settings)
    return forecast_from(state, len(history), horizon, season, settings[3])


# ---------- 4. Check against statsmodels ----------
def compare_with_statsmodels(series, alpha=0.3, beta=0.1, gamma=0.2):
    """Largest gap at fixed settings: in the one-step errors, then in each of the next 7 forecasts."""
    level, trend, pattern = start_state(series, SEASON)
    model = ExponentialSmoothing(series[SEASON:], trend="add", seasonal="add", seasonal_periods=SEASON,
                                 initialization_method="known", initial_level=level,
                                 initial_trend=trend, initial_seasonal=np.array(pattern))
    theirs = model.fit(smoothing_level=alpha, smoothing_trend=beta, smoothing_seasonal=gamma,
                       optimized=False)
    state, errors = holt_winters(series, SEASON, alpha, beta, gamma)
    ours = forecast_from(state, len(series), SEASON, SEASON)
    return np.abs(errors - theirs.resid).max(), np.abs(ours - theirs.forecast(SEASON))


def main(path):
    _, rentals = load_daily(path)
    error_gap, forecast_gaps = compare_with_statsmodels(rentals)
    print(f"largest gap to statsmodels in one-step errors: {error_gap:.6f}")
    print("gap in each of the next 7 forecasts:", np.round(forecast_gaps, 4))

    alpha, beta, gamma, phi = fit_settings(rentals[:-364], SEASON, damped=True)
    print(f"settings on the first year: alpha {alpha:.3f}, beta {beta:.3f}, gamma {gamma:.3f}, phi {phi:.3f}")

    methods = {
        "seasonal naive": METHODS["seasonal naive"],
        "weekday mean, 4 weeks": METHODS["weekday mean, 4 weeks"],
        "Holt-Winters": holt_winters_forecast,
        "Holt-Winters, damped": lambda history, horizon: holt_winters_forecast(history, horizon, damped=True),
    }
    for horizon in (7, 28):
        forecasts, truth = report(rentals, methods, horizon)
    print("\nHorizon 28: bias (forecast minus truth) for each origin")
    for name, forecast in forecasts.items():
        print(f"{name:<24}" + "".join(f"{value:7.0f}" for value in (forecast - truth).mean(axis=1)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/day.csv")
