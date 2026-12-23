"""Not run on the real shop data yet, only on a small invented shop. What the second model is about.

Everything special to "how much will this customer spend in the next 30 days?" is in this file.
For your own data, rewrite this file and keep the names. project.py uses nothing else about the task.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gate_lab import customer_range, verdict
from shop_lab import BUCKET_EDGES, FEATURES, snapshot

HORIZON = pd.Timedelta(days=30)
FIRST_MONDAY = pd.Timestamp("2010-03-01")
LIST_SIZE = 50                      # the customers with the highest estimate get a personal contact
MIN_POUNDS = 0.01                   # an estimate must be above zero for the score
TOTAL_BAND = (0.80, 1.25)           # sum of the estimates divided by the sum that was really spent
MARGIN = 0.02                       # share of the old model's score that we are willing to lose


# ---------- rows ----------

def label(orders, rows, monday):
    """Pounds spent on uncancelled orders in [monday, monday + 30 days). Later returns are not taken off."""
    end = monday + HORIZON
    if orders["time"].max() < end - pd.Timedelta(days=1):
        raise ValueError(f"the label of {monday.date()} is not closed")
    window = orders[(orders["time"] >= monday) & (orders["time"] < end) & ~orders["cancelled"] & orders["customer"].notna()]
    spent = (window["quantity"] * window["price"]).groupby(window["customer"].astype("int64")).sum()
    return rows["customer"].map(spent).fillna(0.0).clip(lower=0).to_numpy(dtype=float)


def make_rows(orders, mondays):
    parts = [snapshot(orders, monday) for monday in mondays]
    return pd.concat([part.assign(label=label(orders, part, monday)) for part, monday in zip(parts, mondays)],
                     ignore_index=True)


# ---------- models ----------

def signed_log(x):
    """Makes large sums smaller. spend_90d can be below zero, so the sign is kept."""
    return np.sign(x) * np.log1p(np.abs(x))


def train(rows, kind="boosting", seed=0, **params):
    """Both models learn the MEAN spend, because both minimise the Poisson deviance."""
    if kind == "linear":
        steps = [("log", FunctionTransformer(signed_log)), ("scale", StandardScaler()),
                 ("model", PoissonRegressor(**{"alpha": 0.01, "max_iter": 1000, **params}))]
    elif kind == "boosting":
        steps = [("model", HistGradientBoostingRegressor(
            loss="poisson", random_state=seed, **{"early_stopping": False, **params}))]
    else:
        raise ValueError(f"unknown kind: {kind}")
    return Pipeline(steps).fit(rows[FEATURES].astype(float), rows["label"])


def predict(model, rows):
    return model.predict(rows[FEATURES].astype(float))


def baseline(train_rows, rows):
    """Mean spend of the training rows in the same group: 4 recency buckets times 3 groups of past spend."""
    cuts = train_rows["spend_90d"].quantile([1 / 3, 2 / 3]).to_numpy()

    def group(r):
        return 3 * np.searchsorted(BUCKET_EDGES, r["days_since_order"], side="right") + np.searchsorted(cuts, r["spend_90d"])
    means = train_rows["label"].groupby(group(train_rows)).mean()
    return means.reindex(range(12)).fillna(train_rows["label"].mean()).to_numpy()[group(rows)]


# ---------- scores ----------

def deviance(y, estimate):
    """Poisson deviance of every row: 2 (y ln(y / m) - y + m), and 2 m when y is 0. Lower is better."""
    y, m = np.asarray(y, dtype=float), np.maximum(np.asarray(estimate, dtype=float), MIN_POUNDS)
    return 2 * (y * np.log(np.where(y > 0, y, 1.0) / m) * (y > 0) - y + m)


def top(rows, estimate):
    """The customers on the list. Ties go to the lowest customer number."""
    table = pd.DataFrame({"customer": rows["customer"].to_numpy(), "estimate": np.asarray(estimate)})
    return [int(c) for c in table.sort_values(["estimate", "customer"], ascending=[False, True])["customer"].head(LIST_SIZE)]


def captured(rows, estimate):
    """Money spent by our lists, divided by the money of the best possible lists."""
    ours = best = 0.0
    for _, week in rows.assign(estimate=np.asarray(estimate)).groupby("as_of"):
        ours += week.loc[week["customer"].isin(top(week, week["estimate"])), "label"].sum()
        best += week["label"].nlargest(LIST_SIZE).sum()
    return float(ours / best) if best > 0 else float("nan")


def invalid(estimate):
    """Rows whose answer nobody could use."""
    estimate = np.asarray(estimate, dtype=float)
    return ~np.isfinite(estimate) | (estimate < 0)


def gate(rows, new, old, first):
    """new, old: estimates for the rows. first: `old` is the baseline and must be beaten."""
    reasons, scores = [], {}
    if invalid(new).any():
        return {"passed": False, "reasons": [f"{int(invalid(new).sum())} estimates cannot be used"], "scores": {}}
    parts = {"all": np.ones(len(rows), dtype=bool), "UK": (rows["is_uk"] == 1).to_numpy(), "not UK": (rows["is_uk"] == 0).to_numpy()}
    for name, mask in parts.items():
        if not mask.any():
            continue
        loss_old, loss_new = deviance(rows["label"][mask], old[mask]), deviance(rows["label"][mask], new[mask])
        mean, low, high = customer_range(loss_new - loss_old, rows["customer"][mask])
        margin = 0.0 if first and name == "all" else MARGIN * loss_old.mean()
        word = verdict(mean, low, high, margin)
        scores[name] = {"old": loss_old.mean(), "new": loss_new.mean(), "change": mean, "low": low, "high": high, "verdict": word}
        if word == "worse" or (name == "all" and word != "fine"):
            reasons.append(f"{name}: deviance changes by {mean:+.1f} ({low:+.1f} to {high:+.1f}), allowed {margin:.1f}")
    ratio = float(np.sum(new) / rows["label"].sum())
    scores["total"], scores["captured"] = ratio, {
        "old": captured(rows, old), "new": captured(rows, new), "sorted by past spend": captured(rows, rows["spend_90d"])}
    if not TOTAL_BAND[0] <= ratio <= TOTAL_BAND[1]:
        reasons.append(f"the estimates add up to {ratio:.2f} times the real total, allowed {TOTAL_BAND}")
    return {"passed": not reasons, "reasons": reasons, "scores": scores}
