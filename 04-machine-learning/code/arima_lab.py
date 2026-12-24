"""Lesson 4.23: AR, differencing, MA and seasonal ARIMA. This script has not been run yet.

Usage, from the course folder:
  python code/arima_lab.py --generated        (made-up series with a known answer, no file needed)
  python code/arima_lab.py data/day.csv       (Bike Sharing against lesson 4.22)
"""
import sys

import numpy as np
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA

from time_series_lab import autocorrelation, load_daily

SEED = 0


# ---------- 1. AR: a regression on the past ----------
def lagged_table(series, p):
    """X holds a column of ones, then the values 1, 2, ... p steps back. y is the value itself."""
    past = [series[p - lag:len(series) - lag] for lag in range(1, p + 1)]
    return np.column_stack([np.ones(len(series) - p), *past]), series[p:]


def fit_ar(series, p):
    """Least squares. Returns the constant, the p coefficients and the error variance."""
    X, y = lagged_table(series, p)
    solution = np.linalg.lstsq(X, y, rcond=None)[0]
    errors = y - X @ solution
    return float(solution[0]), solution[1:], float((errors**2).sum() / (len(y) - p - 1))


def forecast_ar(history, constant, coefs, steps):
    """Apply the equation again and again. Each forecast becomes the past of the next one."""
    values = list(history)
    for _ in range(steps):
        values.append(constant + sum(c * values[-lag] for lag, c in enumerate(coefs, start=1)))
    return np.array(values[-steps:])


# ---------- 2. I: model the changes, then add them up ----------
def forecast_differenced(history, constant, coefs, steps):
    """ARIMA(p,1,0): forecast the changes, then start from the last value and add them."""
    changes = forecast_ar(np.diff(history), constant, coefs, steps)
    return history[-1] + np.cumsum(changes)


# ---------- 3. How the range grows ----------
def step_variances(coefs, error_variance, steps, differenced=False):
    """Variance of the forecast error 1, 2, ... steps ahead, taking the coefficients as exact."""
    effect = [1.0]                      # what one shock still does j steps later
    for j in range(1, steps):
        effect.append(sum(c * effect[j - lag] for lag, c in enumerate(coefs, start=1) if lag <= j))
    effect = np.cumsum(effect) if differenced else np.array(effect)
    return error_variance * np.cumsum(effect**2)


# ---------- 4. Reading the past ----------
def partial_autocorrelation(series, max_lag):
    """For each lag k: the last coefficient of an AR(k) that matches the autocorrelations."""
    r = np.array([autocorrelation(series, lag) for lag in range(max_lag + 1)])
    result = []
    for k in range(1, max_lag + 1):
        distance = np.abs(np.subtract.outer(np.arange(k), np.arange(k)))
        result.append(np.linalg.solve(r[distance], r[1:k + 1])[-1])
    return np.array(result)


def aicc(log_likelihood, n_params, n_rows):
    """Smaller is better. n_params includes the error variance."""
    small_sample = 2 * n_params * (n_params + 1) / (n_rows - n_params - 1)
    return -2 * log_likelihood + 2 * n_params + small_sample


# ---------- 5. Lab one: a series whose answer we know ----------
def simulate_ar1(n_rows, constant, phi, rng, warm_up=200):
    """The first warm_up values are thrown away, so the start does not matter."""
    shocks = rng.normal(size=n_rows + warm_up)
    value, values = constant / (1 - phi), []
    for shock in shocks:
        value = constant + phi * value + shock
        values.append(value)
    return np.array(values[warm_up:])


def recovery(n_rows, constant=2.0, phi=0.6, repeats=1000):
    """Fit many separate series. Returns the mean estimate and the middle 95% of the estimates."""
    rng = np.random.default_rng(SEED)
    found = [fit_ar(simulate_ar1(n_rows, constant, phi, rng), 1)[1][0] for _ in range(repeats)]
    return np.mean(found), *np.percentile(found, [2.5, 97.5])


def range_check(n_rows, constant=2.0, phi=0.6, steps=5, repeats=4000):
    """Share of true values inside the 95% range: with the true numbers, and with fitted ones."""
    rng = np.random.default_rng(SEED + 1)
    hits = np.zeros((2, steps))
    for _ in range(repeats):
        series = simulate_ar1(n_rows + steps, constant, phi, rng)
        history, truth = series[:n_rows], series[n_rows:]
        for row, (c, coefs, variance) in enumerate([(constant, [phi], 1.0), fit_ar(history, 1)]):
            half = 1.96 * np.sqrt(step_variances(coefs, variance, steps))
            hits[row] += np.abs(truth - forecast_ar(history, c, coefs, steps)) <= half
    return hits / repeats


def compare_with_statsmodels(series, steps=5):
    constant, coefs, _ = fit_ar(series, 1)
    print("\nconstant and coefficient")
    print("  ours               ", constant, coefs[0])
    print("  AutoReg            ", *AutoReg(series, lags=1).fit().params)
    library = ARIMA(series, order=(1, 0, 0)).fit()
    mean, phi, _ = library.params       # the first number is the long-run MEAN, not the constant
    print("  ARIMA, converted   ", mean * (1 - phi), phi)
    print("forecasts, ours      ", forecast_ar(series, constant, coefs, steps))
    print("forecasts, ARIMA     ", library.forecast(steps))
    ours = aicc(library.llf, len(library.params), len(series))
    print("AICc, ours and theirs", ours, library.aicc)


def run_generated():
    print("true coefficient 0.6: mean estimate, middle 95% of 1000 series, rough half-width")
    for n_rows in (50, 200, 1000):
        mean, low, high = recovery(n_rows)
        print(f"{n_rows:5d} values  {mean:.3f}  {low:.3f} to {high:.3f}  {1.96 * np.sqrt(0.64 / n_rows):.3f}")
    series = simulate_ar1(400, 2.0, 0.6, np.random.default_rng(SEED))
    print("\nlag, autocorrelation, partial autocorrelation: level, then change")
    changes = np.diff(series)
    partial, partial_changes = partial_autocorrelation(series, 5), partial_autocorrelation(changes, 5)
    for lag in range(1, 6):
        print(f"{lag}  {autocorrelation(series, lag):6.3f} {partial[lag - 1]:6.3f}"
              f"   {autocorrelation(changes, lag):6.3f} {partial_changes[lag - 1]:6.3f}")
    compare_with_statsmodels(series)
    for n_rows in (25, 200):
        true_numbers, fitted_numbers = range_check(n_rows)
        print(f"\nshare inside the 95% range, history of {n_rows}, steps 1 to 5")
        print("  true numbers  ", np.round(true_numbers, 3))
        print("  fitted numbers", np.round(fitted_numbers, 3))


# ---------- 6. Lab two: Bike Sharing ----------
UNIT = 1000        # fit in thousands of rentals: with raw counts the optimiser can fail and return nonsense


def choose_order(history, d, season=7):
    """Lowest AICc over p and q, with d and the seasonal part fixed."""
    scores = {}
    for p in range(3):
        for q in range(3):
            model = ARIMA(history / UNIT, order=(p, d, q), seasonal_order=(0, 1, 1, season))
            scores[(p, d, q)] = model.fit().aicc
    for order, score in sorted(scores.items(), key=lambda item: item[1]):
        print(f"  {order}  {score:.1f}")
    return min(scores, key=scores.get)


def arima_forecaster(order, season=7):
    def forecast(history, horizon):
        model = ARIMA(history / UNIT, order=order, seasonal_order=(0, 1, 1, season))
        return model.fit().forecast(horizon) * UNIT
    return forecast


def run_bikes(path):
    from backtest_lab import METHODS, TEST_DAYS, report
    from smoothing_lab import fit_settings, holt_winters, holt_winters_forecast

    _, rentals = load_daily(path)
    first_year = rentals[:-TEST_DAYS]           # every choice below uses only these days

    settings = fit_settings(first_year, 7, damped=True)
    _, errors = holt_winters(first_year, 7, *settings)
    print(f"Holt-Winters errors, band {1.96 / np.sqrt(len(errors)):.3f}")
    print("  autocorrelation, lags 1 to 7:", [round(autocorrelation(errors, k), 3) for k in range(1, 8)])

    methods = {"seasonal naive": METHODS["seasonal naive"],
               "Holt-Winters, damped": lambda h, steps: holt_winters_forecast(h, steps, damped=True)}
    for d in (0, 1):
        print(f"\nAICc with d = {d}")
        order = choose_order(first_year, d)
        methods[f"ARIMA{order}".replace(" ", "")] = arima_forecaster(order)
        fitted = ARIMA(first_year / UNIT, order=order, seasonal_order=(0, 1, 1, 7)).fit()
        rest = fitted.resid[8:]                 # the first values only start the model
        print("  leftover autocorrelation, lags 1 to 7:",
              [round(autocorrelation(rest, k), 3) for k in range(1, 8)])
    for horizon in (7, 28):
        report(rentals, methods, horizon)


if __name__ == "__main__":
    if "--generated" in sys.argv:
        run_generated()
    else:
        run_bikes(sys.argv[1] if len(sys.argv) > 1 else "data/day.csv")
