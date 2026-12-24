"""Not run yet. Put a range around a forecast, then count how often the truth falls inside it.

python code/intervals_lab.py check               # the hand examples of lesson 4.25, no data needed
python code/intervals_lab.py data/day.csv        # five kinds of range on Bike Sharing, same origins
"""
import math
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_pinball_loss
from statsmodels.tsa.arima.model import ARIMA

from backtest_lab import rolling_origins
from cross_validation_lab import paired_range
from lag_model_lab import lag_table
from time_series_lab import seasonal_naive

COVERAGE = 0.8
HORIZON, SEASON = 28, 7
FIRST_TRAIN, STEP = 364, 7              # first forecast after 52 weeks, then one forecast a week
WARM_UP = 20                            # the first 20 origins only supply past errors, they are not scored
LAGS, WINDOWS = list(range(7)), [7, 28]


# ---------- 1. Small pieces ----------
def pinball(y, forecast, level):
    """Loss of a forecast for the quantile `level`, one value per row."""
    gap = np.asarray(y, float) - forecast
    return np.maximum(level * gap, (level - 1) * gap)


def order_cost(y, order, under, over):
    """Pay `under` for each missing unit and `over` for each unit left."""
    gap = np.asarray(y, float) - order
    return np.where(gap > 0, under * gap, -over * gap)


def conformal_width(errors, coverage=0.8):
    """The error at rank ceil((n + 1) * coverage). Infinity if there are too few errors.

    Absolute errors give the half-width of a two-sided range.
    Signed errors (truth minus forecast) give the amount to add for a one-sided limit.
    """
    errors = np.sort(np.asarray(errors, float))
    if np.isnan(errors).any():
        raise ValueError("an error is missing (NaN)")
    rank = math.ceil(round((len(errors) + 1) * coverage, 9))     # round first: 0.7 * 10 may give 7.000000000000001
    return float(errors[rank - 1]) if rank <= len(errors) else math.inf


def coverage(y, low, high):
    """Share of values inside the range, limits included."""
    y = np.asarray(y, float)
    return float(np.mean((y >= low) & (y <= high)))


def range_score(y, low, high, target=COVERAGE):
    """Width, plus a fine for each unit by which the truth lies outside. Lower is better."""
    y = np.asarray(y, float)
    outside = np.maximum(low - y, 0) + np.maximum(y - high, 0)
    return (high - low) + 2 / (1 - target) * outside


def known_widths(errors, cuts, k, target=COVERAGE, last_day=None):
    """One width per column, from errors that were already known at origin k.

    `errors` has one row per origin and one column per step. `last_day[s]` is how many days after
    the cut the truth of column s is complete: 0, 1, 2 ... for daily steps, which is the default.
    """
    cuts = np.asarray(cuts)
    last_day = np.arange(errors.shape[1]) if last_day is None else last_day
    return np.array([conformal_width(errors[cuts + d < cuts[k], s], target) for s, d in enumerate(last_day)])


# ---------- 2. Forecasts ----------
def arima_range(history):
    """Centre, low and high as ARIMA itself reports them."""
    model = ARIMA(history, order=(1, 1, 1), seasonal_order=(0, 1, 1, SEASON)).fit()
    forecast = model.get_forecast(HORIZON)
    limits = np.asarray(forecast.conf_int(alpha=1 - COVERAGE))
    return np.asarray(forecast.predicted_mean), limits[:, 0], limits[:, 1]


def add_columns(raw, step, weekday):
    """Lags and means as distances from the last 7-day mean, plus the step and the weekday."""
    level = raw[:, len(LAGS)]
    return np.column_stack([raw - level[:, None], np.full(len(raw), step), weekday]), level


def boosting_limits(history):
    """Two quantile models, for the low and the high limit. Each covers all steps at once."""
    parts, targets = [], []
    for step in range(1, HORIZON + 1):
        raw, y, rows = lag_table(history, LAGS, WINDOWS, step)
        X, level = add_columns(raw, step, rows % 7)
        parts.append(X)
        targets.append(y - level)                                 # predict the change: trees cannot grow
    X, y = np.vstack(parts), np.concatenate(targets)

    now = np.array([[history[-1 - lag] for lag in LAGS] + [history[-w:].mean() for w in WINDOWS]])
    future = [add_columns(now, step, [(len(history) - 1 + step) % 7]) for step in range(1, HORIZON + 1)]
    X_new, level = np.vstack([f[0] for f in future]), now[0, len(LAGS)]

    limits = []
    for q in ((1 - COVERAGE) / 2, (1 + COVERAGE) / 2):
        model = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=200, learning_rate=0.05,
                                              max_leaf_nodes=15, early_stopping=False,
                                              categorical_features=[X.shape[1] - 1], random_state=0)
        limits.append(level + model.fit(X, y).predict(X_new))
    return limits


# ---------- 3. The experiment ----------
def load_days(path):
    days = pd.read_csv(path, parse_dates=["dteday"])
    if not (days["dteday"].diff().dropna() == pd.Timedelta(days=1)).all():
        raise SystemExit("a day is missing or out of order: repair the dates first (lesson 4.20)")
    return days["dteday"], days["cnt"].to_numpy(float)


def all_ranges(series):
    """Forecast from every origin, then build each range from past errors only.

    Returns the truth and the row numbers of the scored origins, and method -> (low, high).
    """
    origins = rolling_origins(len(series), FIRST_TRAIN, HORIZON, STEP)
    cuts = np.array([cut for cut, _ in origins])
    if len(cuts) <= WARM_UP:
        raise SystemExit("not enough days for the warm-up origins")
    rows = cuts[:, None] + np.arange(HORIZON)
    truth = series[rows]
    naive = np.array([seasonal_naive(series[:cut], HORIZON, SEASON) for cut in cuts])
    centre, a_low, a_high = (np.array(x) for x in zip(*(arima_range(series[:cut]) for cut in cuts)))
    b_low, b_high = (np.array(x) for x in zip(*(boosting_limits(series[:cut]) for cut in cuts)))
    print(f"boosting limits that crossed: {np.mean(b_low > b_high):.1%}")
    b_low, b_high = np.minimum(b_low, b_high), np.maximum(b_low, b_high)

    scored = range(WARM_UP, len(cuts))

    def widen(low, high):
        """Move both limits by the conformal width of the distance outside them."""
        distance = np.maximum(low - truth, truth - high)          # equals the absolute error if low == high
        w = np.array([known_widths(distance, cuts, k) for k in scored])
        return low[WARM_UP:] - w, high[WARM_UP:] + w

    ranges = {"naive + past errors": widen(naive, naive),
              "ARIMA, own range": (a_low[WARM_UP:], a_high[WARM_UP:]),
              "ARIMA + past errors": widen(centre, centre),
              "quantile boosting": (b_low[WARM_UP:], b_high[WARM_UP:]),
              "boosting + past errors": widen(b_low, b_high)}
    return truth[WARM_UP:], rows[WARM_UP:], ranges


def report(dates, truth, rows, ranges):
    months = dates.dt.strftime("%Y-%m").to_numpy()[rows]
    blocks = np.repeat(np.arange(len(truth)) // (HORIZON // STEP), HORIZON)   # origins of the same 4 weeks stay together
    base = range_score(truth, *ranges["naive + past errors"]).ravel()
    for name, (low, high) in ranges.items():
        score = range_score(truth, low, high).ravel()
        print(f"\n{name}\n  coverage {coverage(truth, low, high):.2f}   "
              f"mean width {np.mean(high - low):,.0f}   range score {score.mean():,.0f}")
        weeks = [coverage(truth[:, s:s + 7], low[:, s:s + 7], high[:, s:s + 7]) for s in range(0, HORIZON, 7)]
        print("  coverage by week ahead: " + "  ".join(f"{c:.2f}" for c in weeks))
        by_month = [(m, coverage(truth[months == m], low[months == m], high[months == m])) for m in np.unique(months)]
        print("  coverage by month:      " + "  ".join(f"{m} {c:.2f}" for m, c in by_month))
        if name != "naive + past errors":
            mean, lo, hi = paired_range(base, score, groups=blocks)
            print(f"  score minus naive: {mean:,.0f} (95% range {lo:,.0f} to {hi:,.0f})")


def check():
    """The sums of the lesson. Stops with an error if one of them is wrong."""
    sales = np.array([31, 34, 36, 38, 40, 41, 43, 46, 50, 61])
    for order, cost in ((42, 16.0), (46, 13.5), (50, 13.5), (61, 19.0)):
        assert math.isclose(order_cost(sales, order, 4, 1).mean(), cost)
        assert math.isclose(5 * mean_pinball_loss(sales, np.full(10, order), alpha=0.8), cost)
        assert math.isclose(5 * pinball(sales, order, 0.8).mean(), cost)
    signed = np.array([-6, -4, -3, -2, 1, 2, 3, 5, 9])
    assert conformal_width(np.abs(signed)) == 6 and conformal_width(signed) == 5
    assert conformal_width([1, 2, 3]) == math.inf
    assert range_score(40, 34, 46) == 12 and math.isclose(range_score(49, 34, 46), 42)
    print("all hand examples agree")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == "check":
        check()
    else:
        warnings.filterwarnings("ignore", module="statsmodels")   # start-value notes, one per origin
        dates, series = load_days(sys.argv[1])
        report(dates, *all_ranges(series))
