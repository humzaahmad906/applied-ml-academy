"""Not run yet. Forecast 28 days of electricity use for 20 clients, with ranges and an amount to buy.

python code/project_load/project.py dev        # compare the methods on origins before October 2014, save the choice
python code/project_load/project.py locked     # once: score everything on October to December 2014
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backtest_lab import mase, rolling_origins  # noqa: E402
from cross_validation_lab import paired_range  # noqa: E402
from intervals_lab import coverage, known_widths, order_cost  # noqa: E402
from lag_model_lab import lag_table  # noqa: E402
from prepare import HERE, LOCK_DAY  # noqa: E402
from smoothing_lab import forecast_from  # noqa: E402
from time_series_lab import seasonal_naive  # noqa: E402

HORIZON, SEASON, STEP = 28, 7, 7
DEV_ORIGINS = 52                        # one year of weekly forecasts before the lock
WARM_UP = 12                            # origins that only supply past errors
METHODS = ["naive", "smoothing", "boosting"]                     # simplest first
SHORT, SURPLUS = 4, 1                   # price of one missing and one unused kWh (example values)
SETTINGS, DEV_FILE, LOCKED_FILE = HERE / "settings.json", HERE / "forecasts_dev.npz", HERE / "locked.json"

# Written before the first run
COVERAGE_BAND = (0.72, 0.88)            # for ranges that promise 0.80
WEEK_FLOOR = 0.70                       # no week ahead may fall below this


# ---------- 1. Three methods. Each takes the past (days, clients) and returns (28, clients) ----------
def naive(past):
    return np.column_stack([seasonal_naive(y, HORIZON, SEASON) for y in past.T])


def smoothing(past):
    """Holt-Winters with a damped trend, one model per client."""
    columns = []
    for y in past.T:
        scale = y.mean()                                          # the optimiser likes numbers near 1
        fit = ExponentialSmoothing(y / scale, trend="add", damped_trend=True, seasonal="add",
                                   seasonal_periods=SEASON, initialization_method="estimated").fit()
        # not fit.forecast(): in statsmodels 0.14.6 and 0.15.0 it is off at 7, 14, 21 and 28 days (lesson 4.22)
        state = (fit.level[-1], fit.trend[-1], fit.season[-SEASON:])
        columns.append(forecast_from(state, 0, HORIZON, SEASON, fit.params["damping_trend"]) * scale)
    return np.column_stack(columns)


def lags_for(step):
    """The last 7 days, the same weekday 2, 3 and 4 weeks back, and the target's own day 52 weeks ago."""
    return [0, 1, 2, 3, 4, 5, 6, 13, 20, 27, 364 - step]


def columns_for(raw, step, rows):
    """Everything as a ratio to the client's mean of the last 28 days, plus step, weekday and week of the year."""
    level = raw[:, -1]
    ratio = raw / level[:, None]
    return np.column_stack([ratio, np.full(len(raw), step), rows % 7, (rows % 365) // 7])


def boosting(past):
    """One model for all clients and all steps. It predicts the ratio to the client's level."""
    parts, targets = [], []
    for y in past.T:
        for step in range(1, HORIZON + 1):
            raw, target, rows = lag_table(y, lags_for(step), [7, 28], step)
            use = raw[:, -1] > 0
            parts.append(columns_for(raw[use], step, rows[use]))
            targets.append(target[use] / raw[use, -1])
    X, t = np.vstack(parts), np.concatenate(targets)
    model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=0.05,
                                          early_stopping=False, categorical_features=[X.shape[1] - 2],
                                          random_state=0).fit(X, t)
    result = np.zeros((HORIZON, past.shape[1]))
    for c, y in enumerate(past.T):
        level = y[-28:].mean()
        if level <= 0:
            continue                                              # the client has stopped: forecast zero
        now = [np.array([[y[-1 - lag] for lag in lags_for(step)] + [y[-7:].mean(), level]])
               for step in range(1, HORIZON + 1)]
        X_new = np.vstack([columns_for(raw, step, np.array([len(y) - 1 + step]))
                           for step, raw in enumerate(now, start=1)])
        result[:, c] = np.maximum(model.predict(X_new), 0) * level
    return result


FORECASTERS = {"naive": naive, "smoothing": smoothing, "boosting": boosting}


# ---------- 2. Backtest ----------
def forecast_all(load, cuts):
    """method -> array (origins, 28, clients). Every forecast uses only the days before its cut."""
    out = {name: [] for name in METHODS}
    for cut in cuts:
        print(f"origin at day {cut}", flush=True)
        for name in METHODS:
            forecast = FORECASTERS[name](load[:cut])
            if not np.isfinite(forecast).all():
                raise SystemExit(f"{name} gave a missing or infinite forecast at day {cut}")
            out[name].append(forecast)
    return {name: np.array(f) for name, f in out.items()}


def truth_at(load, cuts):
    return load[np.asarray(cuts)[:, None] + np.arange(HORIZON)]


def scaled_errors(load, cuts, forecasts):
    """MASE per origin and client, each over the 28 days."""
    truth = truth_at(load, cuts)
    return np.array([[mase(truth[k, :, c], forecasts[k, :, c], load[:cut, c], SEASON)
                      for c in range(load.shape[1])] for k, cut in enumerate(cuts)])


def compare(old, new):
    """New minus old with a 95% range. Clients of one origin stay together."""
    groups = np.repeat(np.arange(len(old)), old.shape[1])
    return paired_range(old.ravel(), new.ravel(), groups=groups)


def choose(scores):
    """Start with the simplest method. Move on only if a later one is better with a range below zero."""
    best = METHODS[0]
    for name in METHODS[1:]:
        if compare(scores[best], scores[name])[2] < 0:
            best = name
    return best


# ---------- 3. Ranges and the amount to buy ----------
def daily_ranges(truth, forecasts, cuts, first):
    """80% range per client and step, from that client's own past errors. Scores origins from `first` on."""
    errors = np.abs(truth - forecasts)
    half = np.array([[known_widths(errors[:, :, c], cuts, k) for c in range(truth.shape[2])]
                     for k in range(first, len(cuts))]).transpose(0, 2, 1)
    return np.maximum(forecasts[first:] - half, 0), forecasts[first:] + half


def weekly_totals(values):
    """(origins, 28, clients) -> (origins, 4): kWh of all clients together in each week ahead."""
    return values.reshape(len(values), HORIZON // 7, 7, -1).sum(axis=(2, 3))


def purchase(truth, forecasts, cuts, first):
    """Cost per origin and week: with the margin for a 4 to 1 price, and without any margin."""
    actual, planned = weekly_totals(truth), weekly_totals(forecasts)
    last_day = np.arange(1, HORIZON // 7 + 1) * 7 - 1             # a week's total is known after its last day
    margin = np.array([known_widths(actual - planned, cuts, k, SHORT / (SHORT + SURPLUS), last_day)
                       for k in range(first, len(cuts))])
    return (order_cost(actual[first:], planned[first:] + margin, SHORT, SURPLUS),
            order_cost(actual[first:], planned[first:], SHORT, SURPLUS))


# ---------- 4. Reports ----------
def summary(load, cuts, forecasts, first, clients):
    """Print and return all numbers for the origins from `first` on."""
    truth = truth_at(load, cuts)
    scores = {name: scaled_errors(load, cuts[first:], f[first:]) for name, f in forecasts.items()}
    out = {}
    for name in METHODS:
        error = np.abs(truth[first:] - forecasts[name][first:])
        low, high = daily_ranges(truth, forecasts[name], cuts, first)
        with_margin, without = purchase(truth, forecasts[name], cuts, first)
        out[name] = {
            "mase": scores[name].mean(),
            "bias, kWh per client and day": (forecasts[name][first:] - truth[first:]).mean(),
            "minus naive": compare(scores["naive"], scores[name]),
            "MAE by week ahead": error.reshape(len(error), 4, 7, -1).mean(axis=(0, 2, 3)),
            "coverage": coverage(truth[first:], low, high),
            "coverage by week ahead": [coverage(truth[first:, s:s + 7], low[:, s:s + 7], high[:, s:s + 7])
                                       for s in range(0, HORIZON, 7)],
            "mean width": (high - low).mean(),
            "cost with margin": with_margin.mean(),
            "cost without margin": without.mean(),
            "mase by client": dict(zip(clients, scores[name].mean(axis=0))),
            "mase by origin": scores[name].mean(axis=1)}
        print(f"\n{name}")
        for key, value in out[name].items():
            value = list(value.values()) if isinstance(value, dict) else value
            print(f"  {key}: {np.array2string(np.asarray(value, float), precision=3, max_line_width=100)}")
    return out, scores


def verdict(chosen, out):
    """The pass mark. Lines about beating naive are left out if naive itself was chosen."""
    mine, base = out[chosen], out["naive"]
    low, high = COVERAGE_BAND
    lines = {"coverage inside the band": low <= mine["coverage"] <= high,
             "no week ahead below the floor": min(mine["coverage by week ahead"]) >= WEEK_FLOOR}
    if chosen != "naive":
        apart = slice(0, None, HORIZON // STEP)                   # origins whose 28 days do not overlap
        lines |= {"error below naive, whole range below zero": mine["minus naive"][2] < 0,
                  "better in every separate 28-day window":
                      bool(np.all(mine["mase by origin"][apart] < base["mase by origin"][apart])),
                  "buying costs less than with naive": mine["cost with margin"] < base["cost with margin"]}
    return {name: bool(ok) for name, ok in lines.items()}


def main(part):
    if part == "locked" and LOCKED_FILE.exists():
        raise SystemExit("locked.json exists: these months have been used")
    if part == "locked" and not SETTINGS.exists():
        raise SystemExit("run dev first")
    table = pd.read_csv(HERE / "clients.csv", index_col=0, parse_dates=True)
    load, clients = table.to_numpy(float), list(table.columns)
    lock = int((table.index < LOCK_DAY).sum())
    dev_cuts = [c for c, _ in rolling_origins(lock, lock - HORIZON - STEP * (DEV_ORIGINS - 1), HORIZON, STEP)]

    if part == "dev":
        load = load[:lock]                                        # the locked days are not even in memory
        forecasts = forecast_all(load, dev_cuts)
        np.savez(DEV_FILE, **forecasts)
        _, scores = summary(load, dev_cuts, forecasts, WARM_UP, clients)
        chosen = choose(scores)
        SETTINGS.write_text(json.dumps({"chosen": chosen}), encoding="utf-8")
        print(f"\nchosen: {chosen}")
        return

    chosen = json.loads(SETTINGS.read_text(encoding="utf-8"))["chosen"]
    new_cuts = [c for c, _ in rolling_origins(len(load), lock, HORIZON, STEP)]
    saved, new = np.load(DEV_FILE), forecast_all(load, new_cuts)
    forecasts = {name: np.concatenate([saved[name], new[name]]) for name in METHODS}
    out, _ = summary(load, dev_cuts + new_cuts, forecasts, len(dev_cuts), clients)
    marks = verdict(chosen, out)
    print(f"\nchosen on the development origins: {chosen}")
    for name, ok in marks.items():
        print(f"  {'pass' if ok else 'FAIL'}  {name}")
    LOCKED_FILE.write_text(json.dumps({"chosen": chosen, "marks": marks, "scores": out}, indent=1,
                                      default=lambda x: np.asarray(x).tolist()), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("dev", "locked"):
        raise SystemExit(__doc__)
    warnings.filterwarnings("ignore", module="statsmodels")       # notes from the optimiser, one per fit
    main(sys.argv[1])
